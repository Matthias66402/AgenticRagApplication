"""Wunsch nach einer Tagesdistanz aus den Nachrichten des Nutzers und passende Etappenenden entlang der Route.

Abenteuer 285 und 292 ("Täglich 65 - 75km" auf dem Neckartal-Radweg): gpt-4.1-mini bekam 29 Kilometermarken, suchte an
fast allen nach Unterkünften und teilte trotzdem in Etappen von 12 bis 102 km. `plan_route` rechnet die Aufteilung
daher selbst aus, der Planer sucht nur noch an diesen Punkten.
"""

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic_ai import ModelMessage, ModelRequest, UserPromptPart

from app.agent.tools.common import haversine_km

NUMBER_WORDS = {
    "ein": 1, "eine": 1, "einen": 1, "einem": 1, "einer": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6,
    "sieben": 7, "acht": 8, "neun": 9, "zehn": 10, "elf": 11, "zwölf": 12, "dreizehn": 13, "vierzehn": 14,
    "fünfzehn": 15, "sechzehn": 16, "siebzehn": 17, "achtzehn": 18, "neunzehn": 19,
}  # fmt: skip
FIXED_DURATION = re.compile(
    r"\b(?P<count>\d+|eine[nm]?|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|\w+zehn)\s*"
    r"(?P<unit>tage?n?|übernachtungen|nächte|wochen?)\b"
    # "10-tägige Tour", "dreitägig", "10-Tage-Tour", "3-Tagestour"
    r"|\b(?P<days>\d+|ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|\w+zehn)[\s-]*"
    r"(tägig(e[nmrs]?)?|tage|tages-?tour)\b",
    re.IGNORECASE,
)
ONE_NIGHT = re.compile(r"\beine[rn]?\s+übernachtung\b", re.IGNORECASE)
# "In acht Tagen": Startdatum, sofern kein Datum genannt ist ("ab dem 3.5. in acht Tagen nach Bremen" ist die Dauer)
RELATIVE_START = re.compile(
    r"\bin\s+(\d+|eine[mr]|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|\w+zehn)\s+(tag(en)?|wochen?)\b",
    re.IGNORECASE,
)
CALENDAR_DATE = re.compile(
    r"\b\d{1,2}\.\s?(\d{1,2}\b|jan|feb|mär|apr|mai|jun|jul|aug|sep|okt|nov|dez)|\b\d{4}-\d{2}-\d{2}\b", re.IGNORECASE
)

PER_DAY = re.compile(r"täglich|\btages|\b(pro|am|je)\s+tag\b|/\s?tag\b", re.IGNORECASE)
STAGES = re.compile(r"\betappen\b", re.IGNORECASE)
RANGE = re.compile(r"\b(\d{2,3})\s*(?:km)?\s*(?:-|–|bis|und)\s*(\d{2,3})\s*km", re.IGNORECASE)
AT_MOST = r"(?:maximal|max|höchstens|bis zu|nicht\s+(?:mehr|länger|weiter|über)(?:\s+als)?|unter|<=?)\s*"
LIMIT = re.compile(AT_MOST + r"(\d{2,3})\s*km", re.IGNORECASE)
LIMIT_BEFORE = re.compile(AT_MOST + r"$", re.IGNORECASE)
AT_LEAST = re.compile(r"(?:mindestens|nicht\s+(?:weniger|kürzer)(?:\s+als)?)\s*(\d{2,3})\s*km", re.IGNORECASE)
SINGLE = re.compile(r"\b(\d{2,3})\s*km", re.IGNORECASE)
SINGLE_TOLERANCE = 0.15  # "70 km pro Tag" → 60-80 km

# Abweichung einzelner Etappen vom Wunsch, die noch durchgeht: Unterkünfte liegen selten genau am Etappenende
SHORT_FACTOR = 0.75
LONG_FACTOR = 1.25
LIMIT_FACTOR = 1.05  # bei ausdrücklicher Obergrenze ("maximal 85 km")
# "Auf langen steilen Abschnitten etwas weniger", "bei Strecken mit langen, steilen Anstiegen weniger"
SHORTER_CLIMBS = re.compile(
    r"(steil|steigung|anstieg|bergig|bergauf|höhenmeter|\bpässe|\bpass\b)[^.!?]*\b(weniger|kürzer\w*|reduzier\w*)\b"
    r"|\b(kürzer\w*|weniger\s+(km|kilometer|strecke))\b[^.!?]*(steil|steigung|anstieg|bergig|bergauf|höhenmeter)",
    re.IGNORECASE,
)
# So viele Höhenmeter bergauf zählen dann wie ein zusätzlicher km: 500 Hm kürzen eine Etappe um 20 km
CLIMB_M_PER_KM = 25.0
# Es zählen nur lange Anstiege ab dieser Höhe. Die Summe aller Höhenmeter taugt nicht: Auf der Via Claudia Augusta
# ergeben ORS und BRouter 6950 bzw. 3250 Hm (Rauschen der Höhendaten), bei langen Anstiegen beide etwa 1950 Hm.
LONG_CLIMB_M = 100.0
STEEP_STAGE_M = 500.0  # ab so viel langem Anstieg soll eine Etappe nicht über der gewünschten Spanne liegen
ALTERNATIVE_KM = 8.0  # Ausweichpunkte vor und nach jedem Etappenende


@dataclass(frozen=True)
class DailyDistance:
    """Gewünschte km pro Tag; `low` fehlt bei reinen Obergrenzen, `limit` ist eine zusätzlich genannte Obergrenze."""

    low: float | None
    high: float
    limit: float | None = None

    def __str__(self) -> str:
        text = f"{self.low:g}-{self.high:g} km" if self.low else f"höchstens {self.high:g} km"
        return text + (f" (maximal {self.limit:g} km)" if self.limit else "")

    @property
    def shortest(self) -> float:
        return SHORT_FACTOR * (self.low or 0)

    @property
    def longest(self) -> float:
        return LIMIT_FACTOR * self.limit if self.limit else LONG_FACTOR * self.high


def user_texts(messages: Sequence[ModelMessage] | None) -> list[str]:
    """Nachrichten des Nutzers, älteste zuerst."""
    return [
        part.content
        for message in messages or []
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]


def parse_daily_distance(text: str) -> DailyDistance | None:
    """Tagesdistanz aus einer Nachricht ("täglich 65 - 75km", "nicht mehr als 70 km am Tag"); None ohne Angabe."""
    text = re.sub(r"\b(max|ca|ggf|bzw|jew)\.", r"\1", text, flags=re.IGNORECASE)
    for sentence in re.split(r"[.!?](?=\s|$)|\n", text):
        per_day = PER_DAY.search(sentence)
        if not per_day and not STAGES.search(sentence):
            continue
        found: DailyDistance | None = None
        if (match := RANGE.search(sentence)) and float(match[1]) < float(match[2]):
            # "nicht mehr als 25-27km" ist nur eine Obergrenze
            low = None if LIMIT_BEFORE.search(sentence[: match.start()]) else float(match[1])
            found = DailyDistance(low, float(match[2]))
        elif match := LIMIT.search(sentence):
            least = AT_LEAST.search(sentence)
            found = DailyDistance(float(least[1]) if least else None, float(match[1]))
        elif per_day and (match := SINGLE.search(sentence)):
            km = float(match[1])
            found = DailyDistance(round(km * (1 - SINGLE_TOLERANCE)), round(km * (1 + SINGLE_TOLERANCE)))
        if found:
            # "täglich 50 bis 75 km, in Ausnahmen bis zu 85 km": die Obergrenze kann auch im nächsten Satz stehen
            limits = [km for m in LIMIT.finditer(text) if found.high < (km := float(m[1])) <= 2 * found.high]
            return DailyDistance(found.low, found.high, limits[0]) if limits else found
    return None


def daily_distance(messages: Sequence[ModelMessage] | None) -> DailyDistance | None:
    """Zuletzt genannte Tagesdistanz."""
    return next((found for text in reversed(user_texts(messages)) if (found := parse_daily_distance(text))), None)


def parse_days(text: str) -> int | None:
    """Feste Dauer in Tagen aus einer Nachricht; "in acht Tagen" ohne Datum zählt als Startdatum, nicht als Dauer."""
    if not CALENDAR_DATE.search(text):
        text = RELATIVE_START.sub("", text)
    if (match := FIXED_DURATION.search(text)) is None:
        return None
    word = (match["count"] or match["days"]).lower()
    count = int(word) if word.isdigit() else NUMBER_WORDS.get(word)
    unit = (match["unit"] or "").lower()
    if count is None:
        return None
    if unit.startswith("woche"):
        return 7 * count
    return count + 1 if unit in ("übernachtungen", "nächte") else count


def fixed_days(messages: Sequence[ModelMessage] | None) -> int | None:
    """Zuletzt genannte feste Dauer in Tagen."""
    return next((days for text in reversed(user_texts(messages)) if (days := parse_days(text))), None)


def tour_days(messages: Sequence[ModelMessage] | None) -> int | None:
    """Wie fixed_days, erkennt aber auch "mit einer Übernachtung" (2 Tage)."""
    for text in reversed(user_texts(messages)):
        if days := parse_days(text):
            return days
        if ONE_NIGHT.search(text):
            return 2
    return None


def shorter_climbs(messages: Sequence[ModelMessage] | None) -> bool:
    """Wünscht der Nutzer an Tagen mit viel Anstieg kürzere Etappen?"""
    return any(SHORTER_CLIMBS.search(text) for text in user_texts(messages))


def effort(distance_km: float, climb_m: float) -> float:
    """Strecke in km samt Zuschlag für lange Anstiege."""
    return distance_km + climb_m / CLIMB_M_PER_KM


def long_climbs(geometry: list[list[float]]) -> list[float]:
    """Bis zu jedem Punkt in langen Anstiegen gewonnene Höhenmeter.

    Ein Anstieg reicht vom tiefsten zum höchsten Punkt und endet erst, wenn es danach um LONG_CLIMB_M bergab geht.
    """
    heights = [point[2] if len(point) > 2 else None for point in geometry]
    gained = [0.0] * len(geometry)
    low: float | None = None  # tiefster Punkt vor einem möglichen Anstieg
    low_at = 0
    top = climbed = 0.0  # höchster Punkt des laufenden Anstiegs, bisher gezählte Höhenmeter
    climbing = False
    for i, height in enumerate(heights):
        if height is not None:
            if climbing:
                if height > top:
                    climbed += height - top
                    top = height
                elif top - height >= LONG_CLIMB_M:
                    climbing, low, low_at = False, height, i
            elif low is None or height <= low:
                low, low_at = height, i
            elif height - low >= LONG_CLIMB_M:
                # Der Anstieg begann schon am tiefsten Punkt: Höhenmeter dort nachtragen
                best = low
                for j in range(low_at, i):
                    if (earlier := heights[j]) is not None:
                        best = max(best, earlier)
                    gained[j] = climbed + best - low
                climbed += height - low
                top, climbing = height, True
        gained[i] = climbed
    return gained


def effort_profile(geometry: list[list[float]], climbs: bool) -> list[tuple[float, float]]:
    """Kilometerstand und bis dahin geleisteter Aufwand je Punkt; ohne `climbs` ist beides gleich."""
    profile = [(0.0, 0.0)]
    gained = long_climbs(geometry) if climbs else [0.0] * len(geometry)
    km = 0.0
    for (a, b), climb in zip(itertools.pairwise(geometry), gained[1:], strict=True):
        km += haversine_km(a[0], a[1], b[0], b[1])
        profile.append((km, effort(km, climb)))
    return profile


def points_at(geometry: list[list[float]], marks: list[float]) -> list[dict[str, float]]:
    """Punkte der Route bei den (aufsteigenden) Kilometerständen."""
    result = []
    travelled = 0.0
    remaining = list(marks)
    for a, b in itertools.pairwise(geometry):
        travelled += haversine_km(a[0], a[1], b[0], b[1])
        while remaining and travelled >= remaining[0]:
            remaining.pop(0)
            result.append({"km": round(travelled), "lat": round(b[0], 5), "lon": round(b[1], 5)})
    return result


def suggested_stops(
    geometry: list[list[float]], wish: DailyDistance, days: int | None, climbs: bool = False
) -> list[dict[str, Any]]:
    """Gleichmäßige Etappenenden (ohne das Ziel) für die Tagesdistanz, je mit einem Punkt davor und danach.

    Reicht eine feste Dauer nicht für die ganze Route (Tour "Richtung Osten, 10 Tage"), liegt auch das Ende des
    letzten Tages auf der Strecke. Mit `climbs` sind Etappen mit viel Anstieg kürzer: Abenteuer 334 hatte auf der
    Via Claudia Augusta gerade an den drei Tagen mit über 1000 Hm die längsten Etappen (78-83 km).
    """
    profile = effort_profile(geometry, climbs)
    total_km, total = profile[-1]
    if days and total > days * wish.longest:
        step, count = ((wish.low or 0.8 * wish.high) + wish.high) / 2, days
    else:
        # Knapp darüber (75,5 statt 75 km) lohnt keinen weiteren Tag
        day_count = days or math.ceil(total / wish.high - 0.05)
        if day_count < 2:
            return []
        step, count = total / day_count, day_count - 1
    stops = []
    for day in range(1, count + 1):
        mark = next((km for km, done in profile if done >= day * step), total_km)
        marks = [mark - ALTERNATIVE_KM, mark, min(mark + ALTERNATIVE_KM, total_km - 0.1)]
        points = points_at(geometry, marks)
        if len(points) == len(marks):
            stops.append({"day": day, **points[1], "earlier": points[0], "later": points[2]})
    return stops
