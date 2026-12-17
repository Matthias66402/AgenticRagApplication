"""Routing über OpenRouteService (mit API-Key) und BRouter (ohne Key) mit gegenseitigem Fallback."""

import asyncio
import itertools
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel
from pydantic_ai import ModelRequest, RunContext, UserPromptPart

from app.agent.deps import AgentDeps
from app.agent.plan_schema import TransportMode
from app.agent.tools import quiet_roads
from app.agent.tools.around import MAX_STOP_KM, find_outline, merge_segments, plan_around
from app.agent.tools.common import haversine_km, http_error_message, tool_error
from app.agent.tools.named_route import (
    MAX_SNAP_KM,
    ROUTE_TYPES,
    Guide,
    RouteGraph,
    ends_advice,
    guide,
    load_route_graph,
    merge_graphs,
    missing_route_names,
    named_way,
    normalize,
    off_route_message,
    route_ends,
    split_route_names,
)
from app.agent.tools.stages import daily_distance, fixed_days, long_climbs, shorter_climbs, suggested_stops, user_texts

ORS_URL = "https://api.heigit.org/openrouteservice/v2/directions/{profile}/geojson"
BROUTER_URL = "https://brouter.de/brouter"

# (Anbieter, Profil) in Reihenfolge der Präferenz. ORS hängt zeitweise (cycling-regular teils stundenlang),
# BRouter ist schnell und braucht keinen Key; cycling-electric/-road routen ähnlich wie cycling-regular.
ROUTING_CHAIN: dict[TransportMode, list[tuple[str, str]]] = {
    TransportMode.hiking: [("ors", "foot-hiking"), ("brouter", "hiking-mountain")],
    TransportMode.cycling: [
        ("ors", "cycling-regular"), ("brouter", "trekking"), ("ors", "cycling-electric"), ("ors", "cycling-road"),
    ],
    TransportMode.mtb: [("ors", "cycling-mountain"), ("brouter", "mtb")],
    TransportMode.car: [("ors", "driving-car"), ("brouter", "car-fast")],
}  # fmt: skip
PROVIDER_NAMES = {"ors": "OpenRouteService", "brouter": "BRouter"}

# ORS hängt sporadisch bei einzelnen Anfragen; eine Wiederholung antwortet meist sofort
ORS_TIMEOUT_SECONDS = 8
ORS_ATTEMPTS_PER_PROFILE = 2
BROUTER_TIMEOUT_SECONDS = 20
SLOW_PROFILE_COOLDOWN_SECONDS = 600
# Entlang eines Fernwegs: dichte Stützpunkte in Teilanfragen (ORS erlaubt max. 50 Wegpunkte), wenige gleichzeitig
GUIDED_CHUNK_WAYPOINTS = 40
GUIDED_CONCURRENCY = 3
# Hauptstraßen meiden: Ausweichrunden, Gewicht eines Umweg-Meters gegenüber einem Meter an der Hauptstraße,
# höchstens zulässiger Umweg gegenüber der normalen Route
QUIET_ROUNDS = 3
QUIET_DETOUR_COST = 0.5
QUIET_MAX_DETOUR = 0.4
# Anfang des Hinweises, wenn avoid_main_roads per AVOID_MAIN_ROADS_ENABLED abgeschaltet ist; solche Routen zählen im
# Planer nicht als ruhig berechnet (Abenteuer 225)
MAIN_ROADS_DISABLED = "Hauptstraßen meiden ist derzeit abgeschaltet"
# Rundtour: Start und Ziel höchstens LOOP_END_KM auseinander. Doppelt gefahren ist ein Punkt der Route, wenn ein
# mindestens DOUBLED_MIN_GAP_M weiter entlang der Route liegender Punkt höchstens DOUBLED_NEAR_M neben ihm liegt
# (Abtastung alle DOUBLED_STEP_M). Ab LOOP_MAX_DOUBLED_SHARE doppelt gefahren gilt sie als Hin- und Rückweg.
LOOP_END_KM = 2.0
DOUBLED_STEP_M = 25.0
DOUBLED_NEAR_M = 40.0
DOUBLED_MIN_GAP_M = 1500.0
LOOP_MAX_DOUBLED_SHARE = 0.2
# Höhen-Hysterese für selbst berechnete Höhenmeter (filtert Messrauschen der Höhendaten)
ELEVATION_HYSTERESIS_M = 10.0

# "anbieter:profil" -> Zeitpunkt, bis zu dem es nach wiederholtem Timeout übersprungen wird
_slow_until: dict[str, float] = {}

# Für die Luftlinien-Schätzung: Umwegfaktor und Durchschnittsgeschwindigkeit (km/h)
ESTIMATE_FACTORS: dict[TransportMode, tuple[float, float]] = {
    TransportMode.hiking: (1.3, 4.0),
    TransportMode.cycling: (1.25, 18.0),
    TransportMode.mtb: (1.35, 12.0),
    TransportMode.car: (1.3, 70.0),
    TransportMode.canoe: (1.4, 5.0),
    TransportMode.public_transport: (1.3, 50.0),
}

BLOCKED_VIA_STEP = 3  # jeder wievielte Stützpunkt eines umfahrenen Abschnitts in blocked_sections.via steht
# checkpoints nur, wenn mindestens dieser Anteil der Route dem Fernweg folgt
CHECKPOINT_MIN_ON_ROUTE_SHARE = 0.5

ESTIMATE_ADVICE = (
    "Ohne Geometrie: Verteile Etappenorte nicht auf der Luftlinie, sie lägen abseits des Wegs. Wähle bekannte Orte "
    "entlang der Strecke (`geocode`) und rufe `plan_route` mit ihnen als Wegpunkten erneut auf; kürzere Teilstücke "
    "lassen sich meist berechnen."
)

# Kilometer-Marken entlang eines Fernwegs zur Wahl der Etappenorte; bei langen Routen größere Abstände
CHECKPOINT_SPACING_KM: dict[TransportMode, float] = {
    TransportMode.cycling: 10.0,
    TransportMode.mtb: 10.0,
    TransportMode.hiking: 4.0,
}
MAX_CHECKPOINTS = 30

# Vereinfachung der Geometrie: genau genug für GPX-Navigation, klein genug für die Karte
SIMPLIFY_TOLERANCE_M = 3.0
MAX_GEOMETRY_POINTS = 4000
METERS_PER_DEGREE = 111_320.0


class Coordinate(BaseModel):
    lat: float
    lon: float


@dataclass
class RouteData:
    """Einheitliches Ergebnis beider Anbieter. Geometrie als [lat, lon, ele]."""

    geometry: list[list[float]]
    distance_m: float
    duration_s: float
    ascent_m: float
    descent_m: float
    segments: list[dict[str, float]] = field(default_factory=list)


def simplify_track(points: list[list[float]], tolerance_m: float = SIMPLIFY_TOLERANCE_M) -> list[list[float]]:
    """Douglas-Peucker auf [lat, lon, (ele)]-Punkten; behält Kurven, entfernt Punkte auf Geraden.

    Wird die Obergrenze überschritten, wird die Toleranz schrittweise verdoppelt.
    """
    if len(points) <= 2:
        return points
    cos_lat = math.cos(math.radians(points[0][0]))

    def xy(p: list[float]) -> tuple[float, float]:
        return p[1] * cos_lat * METERS_PER_DEGREE, p[0] * METERS_PER_DEGREE

    coords = [xy(p) for p in points]
    while True:
        keep = [False] * len(points)
        keep[0] = keep[-1] = True
        stack = [(0, len(points) - 1)]
        while stack:
            start, end = stack.pop()
            (x1, y1), (x2, y2) = coords[start], coords[end]
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            max_dist, index = 0.0, -1
            for i in range(start + 1, end):
                px, py = coords[i]
                if length == 0:
                    dist = math.hypot(px - x1, py - y1)
                else:
                    dist = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / length
                if dist > max_dist:
                    max_dist, index = dist, i
            if max_dist > tolerance_m:
                keep[index] = True
                stack.extend([(start, index), (index, end)])
        result = [p for p, k in zip(points, keep, strict=True) if k]
        if len(result) <= MAX_GEOMETRY_POINTS:
            return result
        tolerance_m *= 2


def elevation_gain(points: list[list[float]], hysteresis_m: float = ELEVATION_HYSTERESIS_M) -> tuple[float, float]:
    """Auf- und Abstieg mit Hysterese.

    Ein Richtungswechsel zählt erst ab `hysteresis_m`; in der bestätigten Richtung zählt jeder weitere Meter.
    """
    elevations = [p[2] for p in points if len(p) > 2]
    if len(elevations) < 2:
        return 0.0, 0.0
    ascent = descent = 0.0
    reference, direction = elevations[0], 0
    for ele in elevations[1:]:
        diff = ele - reference
        if diff >= hysteresis_m or (direction > 0 and diff > 0):
            ascent += diff
            reference, direction = ele, 1
        elif diff <= -hysteresis_m or (direction < 0 and diff < 0):
            descent -= diff
            reference, direction = ele, -1
    return ascent, descent


def cut_indices(geometry: list[list[float]], waypoints: list[Coordinate]) -> list[int]:
    """Indizes der Geometriepunkte, die Start, Zwischen-Wegpunkten und Ziel am nächsten liegen (in Reihenfolge)."""
    cuts = [0]
    for waypoint in waypoints[1:-1]:
        start = cuts[-1]
        nearest = min(
            range(start, len(geometry)),
            key=lambda i: haversine_km(waypoint.lat, waypoint.lon, geometry[i][0], geometry[i][1]),
        )
        cuts.append(nearest)
    cuts.append(len(geometry) - 1)
    return cuts


def lowest_points(geometry: list[list[float]], waypoints: list[Coordinate]) -> list[float | None]:
    """Tiefster Punkt (m) je Teilstück; zeigt, ob eine Etappe zwischen zwei Hütten durchs Tal führt."""
    cuts = cut_indices(geometry, waypoints)
    lowest: list[float | None] = []
    for start, end in itertools.pairwise(cuts):
        elevations = [p[2] for p in geometry[start : end + 1] if len(p) > 2]
        lowest.append(min(elevations) if elevations else None)
    return lowest


def split_segments(
    geometry: list[list[float]], waypoints: list[Coordinate], duration_s: float
) -> list[dict[str, float]]:
    """Teilt eine Gesamtroute an den Zwischen-Wegpunkten und berechnet Werte je Teilstück."""
    cumulative = [0.0]
    for a, b in itertools.pairwise(geometry):
        cumulative.append(cumulative[-1] + haversine_km(a[0], a[1], b[0], b[1]) * 1000)
    total = cumulative[-1] or 1.0

    cuts = cut_indices(geometry, waypoints)
    segments = []
    for start, end in itertools.pairwise(cuts):
        distance = cumulative[end] - cumulative[start]
        ascent, descent = elevation_gain(geometry[start : end + 1])
        segments.append({
            "distance": distance, "duration": duration_s * distance / total, "ascent": ascent, "descent": descent,
        })  # fmt: skip
    return segments


def checkpoints(geometry: list[list[float]], transport: TransportMode) -> list[dict[str, float]]:
    """Punkte in festen Abständen entlang der Route mit Kilometerstand.

    Der Agent kennt den Verlauf eines Fernwegs nicht und wählt Etappenorte sonst nach Gefühl (oft abseits oder
    mit viel zu langen Etappen); aus diesen Punkten wählt er den bei der gewünschten Tagesdistanz.
    """
    spacing = CHECKPOINT_SPACING_KM.get(transport, 10.0)
    total = sum(haversine_km(a[0], a[1], b[0], b[1]) for a, b in itertools.pairwise(geometry))
    spacing = max(spacing, total / MAX_CHECKPOINTS)
    result = []
    travelled = 0.0
    next_mark = spacing
    for a, b in itertools.pairwise(geometry):
        travelled += haversine_km(a[0], a[1], b[0], b[1])
        if travelled >= next_mark and total - travelled >= spacing / 2:
            result.append({"km": round(travelled), "lat": round(b[0], 5), "lon": round(b[1], 5)})
            next_mark += spacing
    return result


def is_loop(geometry: list[list[float]]) -> bool:
    """Start und Ziel (fast) gleich: Rundtour."""
    return len(geometry) > 1 and haversine_km(*geometry[0][:2], *geometry[-1][:2]) <= LOOP_END_KM


def doubled_km(geometry: list[list[float]]) -> tuple[float, float]:
    """(doppelt gefahrene km, Gesamt-km): Teile der Route, die sie an anderer Stelle noch einmal befährt.

    Abenteuer 210: Rundtour Oldenburg → Bad Zwischenahn → Apen → Oldenburg; Apen liegt hinter Bad Zwischenahn, der
    Rückweg führte über dieselbe Strecke zurück (47 von 54 km doppelt). Hin und zurück zählen beide Richtungen.
    """
    if len(geometry) < 2:
        return 0.0, 0.0
    lat0 = math.radians(geometry[0][0])
    xy = [(p[1] * 111320.0 * math.cos(lat0), p[0] * 110540.0) for p in geometry]
    samples = [xy[0]]
    carry = 0.0  # Strecke seit der letzten Abtastung
    for a, b in itertools.pairwise(xy):
        length = math.dist(a, b)
        position = DOUBLED_STEP_M - carry
        while position <= length:
            t = position / length
            samples.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            position += DOUBLED_STEP_M
        carry = length - (position - DOUBLED_STEP_M)
    cell = DOUBLED_NEAR_M
    grid: dict[tuple[int, int], list[int]] = {}
    for index, (x, y) in enumerate(samples):
        grid.setdefault((int(x // cell), int(y // cell)), []).append(index)
    gap = DOUBLED_MIN_GAP_M / DOUBLED_STEP_M
    doubled = 0
    for index, (x, y) in enumerate(samples):
        cx, cy = int(x // cell), int(y // cell)
        if any(
            abs(other - index) >= gap and math.dist(samples[other], (x, y)) <= DOUBLED_NEAR_M
            for dx in (-1, 0, 1) for dy in (-1, 0, 1) for other in grid.get((cx + dx, cy + dy), ())
        ):  # fmt: skip
            doubled += 1
    return doubled * DOUBLED_STEP_M / 1000, len(samples) * DOUBLED_STEP_M / 1000


def loop_note(doubled: float, total: float, route_name: str | None = None) -> str | None:
    """Hinweis für den Agenten, wenn eine Rundtour zu großen Teilen auf demselben Weg zurückführt."""
    if not total or doubled / total < LOOP_MAX_DOUBLED_SHARE:
        return None
    note = (
        f"Rundtour: {doubled:.0f} von {total:.0f} km ({100 * doubled / total:.0f} %) führen hin und zurück über "
        "dieselbe Strecke. Wünscht der Nutzer einen Rundkurs bzw. anderen Rückweg, wähle Zwischenorte, die eine "
        "Schleife bilden (seitlich versetzt statt hintereinander auf einer Linie; nicht über einen Ort hinaus und "
        "denselben Weg zurück), und rufe `plan_route` erneut auf."
    )
    if route_name:
        # Abenteuer 227: route_name gilt für alle Teilstücke, also auch für den Rückweg
        note += (
            f" route_name „{route_name}“ gilt für alle Teilstücke, auch den Rückweg. Soll nur der Hinweg dem "
            "Fernweg folgen, route Hin- und Rückweg mit zwei Aufrufen (route_name nur beim Hinweg) und übernimm "
            "beide route_ids in dieser Reihenfolge."
        )
    return note


def _estimate(waypoints: list[Coordinate], transport: TransportMode, reason: str) -> dict[str, Any]:
    factor, speed = ESTIMATE_FACTORS[transport]
    segments = []
    for a, b in itertools.pairwise(waypoints):
        km = haversine_km(a.lat, a.lon, b.lat, b.lon) * factor
        segments.append({"distance_km": round(km, 1), "duration_hours": round(km / speed, 1)})
    return {
        "estimated": True,
        "note": f"{reason} Werte sind eine Luftlinien-Schätzung (Faktor {factor}) ohne Höhenmeter.",
        "distance_km": round(sum(s["distance_km"] for s in segments), 1),
        "duration_hours": round(sum(s["duration_hours"] for s in segments), 1),
        "segments": segments,
    }


async def _route_ors(ctx: RunContext[AgentDeps], profile: str, waypoints: list[Coordinate]) -> RouteData:
    body = {
        "coordinates": [[w.lon, w.lat] for w in waypoints],
        "elevation": True,
        "instructions": True,  # nötig, damit ORS `segments` (Werte je Teilstück = je Etappe) mitliefert
    }
    if wants_circumnavigation(ctx):
        body["options"] = {"avoid_features": ["ferries"]}
        # Punkte am Umriss liegen neben dem Ufer, nicht unbedingt auf einem Weg (ORS fängt sonst nur 350 m)
        body["radiuses"] = [-1] * len(waypoints)
    for attempt in range(1, ORS_ATTEMPTS_PER_PROFILE + 1):
        try:
            response = await ctx.deps.http.post(
                ORS_URL.format(profile=profile),
                json=body,
                headers={"Authorization": ctx.deps.settings.ors_api_key},
                timeout=ORS_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            break
        except httpx.TimeoutException:
            if attempt == ORS_ATTEMPTS_PER_PROFILE:
                raise

    feature = response.json()["features"][0]
    props = feature["properties"]
    summary = props.get("summary", {})
    return RouteData(
        # GeoJSON liefert [lon, lat, ele]; gespeichert wird [lat, lon, ele] (Leaflet- und GPX-Reihenfolge)
        geometry=[[c[1], c[0], *c[2:3]] for c in feature["geometry"]["coordinates"]],
        distance_m=summary.get("distance", 0),
        duration_s=summary.get("duration", 0),
        ascent_m=props.get("ascent", 0),
        descent_m=props.get("descent", 0),
        segments=props.get("segments", []),
    )


async def _route_brouter(
    ctx: RunContext[AgentDeps], profile: str, waypoints: list[Coordinate], polygons: str | None = None
) -> RouteData:
    params: dict[str, Any] = {
        "lonlats": "|".join(f"{w.lon:.6f},{w.lat:.6f}" for w in waypoints),
        "profile": profile,
        "alternativeidx": 0,
        "format": "geojson",
    }
    if polygons:
        params["polygons"] = polygons  # gewichtete Sperrflächen (Kosten je Meter darin)
    if wants_circumnavigation(ctx):
        params["profile:allow_ferries"] = "0"  # Profile ohne diese Variable (trekking, car-fast) ignorieren sie
    response = await ctx.deps.http.get(
        BROUTER_URL,
        params=params,
        headers={"User-Agent": ctx.deps.settings.nominatim_user_agent},
        timeout=BROUTER_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    feature = response.json()["features"][0]
    props = feature["properties"]
    geometry = [[c[1], c[0], *c[2:3]] for c in feature["geometry"]["coordinates"]]
    duration = float(props.get("total-time", 0))
    ascent, descent = elevation_gain(geometry)
    return RouteData(
        geometry=geometry,
        distance_m=float(props.get("track-length", 0)),
        duration_s=duration,
        ascent_m=ascent,
        descent_m=descent,
        segments=split_segments(geometry, waypoints, duration),
    )


ROUTERS = {"ors": _route_ors, "brouter": _route_brouter}


# Nennt der Nutzer einen Fernweg ("auf dem Nordseeradweg", "Elberadweg", "EV12"), will er dessen Verlauf auch dort,
# wo er ein Umweg ist. Ohne solche Nennung ("entlang des Jadebusens") ist der Fernweg nur Mittel zum Zweck.
ROUTE_NAMED = re.compile(
    r"(rad|fern|wander|höhen|küsten)weg|rad(fern)?route|\bsteig\b|\b(EV|D|GR|E)\s?\d+\b|(?-i:\bVia[ -][A-ZÄÖÜ])",
    re.IGNORECASE,
)


# "Rund um den Tegernsee", "rund ums Steinhuder Meer", "den Chiemsee umrunden", "Umrundung", "um den See herum",
# "einmal um die Insel": Die Tour soll das Ziel umrunden. Nicht "rund um 9 Uhr" (= ungefähr).
CIRCUMNAVIGATION = re.compile(
    r"\brund\s+um(s\b|\s+(?!\d))|\bumrund|\bum\s+(den|die|das)\s+[^.!?,]{1,40}?\s+herum\b"
    r"|\beinmal\s+um(s\b|\s+(den|die|das)\b)",
    re.IGNORECASE,
)


# Wunsch nach ruhigen Wegen → plan_route mit avoid_main_roads (planner.check_quiet_wish). Ohne ihn ignoriert
# plan_route den Parameter (Abenteuer 237).
QUIET_WORDS = re.compile(
    r"(haupt|bundes|land|kreis)stra(ß|ss)e|nebenstra(ß|ss)e|verkehrsarm|wenig(er)? verkehr|ohne verkehr|befahrene"
    r"|ruhige(n|re|ren)? (wege|straßen|strecke|route|nebenwege)",
    re.IGNORECASE,
)


def _user_says(ctx: RunContext[AgentDeps], pattern: re.Pattern[str]) -> bool:
    return any(
        pattern.search(part.content)
        for message in getattr(ctx, "messages", None) or []
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    )


def user_named_route(ctx: RunContext[AgentDeps]) -> bool:
    """Hat der Nutzer in einer seiner Nachrichten ausdrücklich einen Fernweg genannt?"""
    return _user_says(ctx, ROUTE_NAMED)


# "Von der Quelle bis zur Mündung", "der gesamte Neckarradweg", "von Anfang bis Ende": der ganze Fernweg
WHOLE_ROUTE = re.compile(
    r"\b\w*quelle\b[^.!?]*\b\w*mündung\b|\b\w*mündung\b[^.!?]*\b\w*quelle\b|\bvon anfang bis ende\b"
    r"|\b(ganze|gesamte|komplette|vollständige)[nr]?\s+([\w-]+\s+)?[\w-]*(radweg|fernweg|wanderweg|rennsteig)\b",
    re.IGNORECASE,
)

# So viele `plan_route`-Aufrufe je Lauf, danach nur noch ein Fehler. 99 % der gespeicherten Läufe brauchten höchstens
# 5; Abenteuer 284 suchte nach sieben Routen quer durch den Schwarzwald weiter, bis das Anfragelimit griff.
MAX_ROUTE_CALLS = 8
# So nah an einem Wegpunkt einer berechneten Route gilt ein angefragter als derselbe, z. B. Hotel statt Ortsmitte (km)
REUSE_KM = 1.0
# Bahnhof bzw. Ortsmitte statt Tourziel: so nah gelten Orte von Bahnfahrt und Route als gleich (km)
TRAIN_END_KM = 5.0


def computed_route(
    ctx: RunContext[AgentDeps],
    waypoints: list[Coordinate],
    transport: TransportMode,
    route_name: str | None,
    avoid_main_roads: bool,
) -> dict[str, Any] | None:
    """Schon berechnete Route dieses Laufs, die diese Wegpunkte als aufeinanderfolgende Wegpunkte enthält.

    Abenteuer 326: Nach der richtigen Route über Hunte- und Weserradweg (79 + 54 km) fragte gpt-4.1-mini dieselben
    Etappen noch siebenmal einzeln ab; im Plan landete für Tag 1 die direkte Strecke abseits der Radwege (61 km).
    """
    wanted = {normalize(name) for name in split_route_names(route_name or "")}
    for entry in reversed(ctx.deps.computed_routes):
        if (entry["transport"], entry["avoid_main_roads"]) != (transport, avoid_main_roads):
            continue
        if not wanted <= entry["names"]:
            continue
        known = entry["waypoints"]
        for first in range(len(known) - len(waypoints) + 1):
            part = known[first : first + len(waypoints)]
            if all(haversine_km(a.lat, a.lon, b.lat, b.lon) <= REUSE_KM for a, b in zip(part, waypoints, strict=True)):
                last = first + len(waypoints) - 1
                where = f"Teilstück {first + 1}" if last == first + 1 else f"die Teilstücke {first + 1} bis {last}"
                return entry["result"] | {
                    "hint": f"Schon berechnet, nichts Neues: Diese Strecke ist {where} (`segments`) der Route "
                    f"{entry['result']['route_id']}. Die Route enthält alle Etappen; berechne sie nicht einzeln. "
                    "Übernimm diese route_id und die Werte aus `segments` und plane weiter, ohne `plan_route`."
                }
    return None


def way_to_add(ctx: RunContext[AgentDeps], waypoints: list[Coordinate]) -> str | None:
    """Vom Nutzer genannter Fernweg, den das Modell in `plan_route` weggelassen hat.

    Abenteuer 333: "die Via-Claudia-Augusta fahren" wurde ohne route_name geroutet, also über Mittenwald und den
    Brenner statt über Fernpass und Reschen. Gibt es schon eine Route am Fernweg, dann nur für dieselbe Tour mit
    Etappenorten: Ein Rückweg darf ihn auslassen.
    """
    start, end = waypoints[0], waypoints[-1]
    if haversine_km(start.lat, start.lon, end.lat, end.lon) <= LOOP_END_KM:
        return None
    if ctx.deps.named_route and not any(
        entry["names"]
        and haversine_km(start.lat, start.lon, entry["waypoints"][0].lat, entry["waypoints"][0].lon) <= REUSE_KM
        and haversine_km(end.lat, end.lon, entry["waypoints"][-1].lat, entry["waypoints"][-1].lon) <= REUSE_KM
        for entry in ctx.deps.computed_routes
    ):
        return None
    return named_way(user_texts(getattr(ctx, "messages", None)))


def rides_home_by_train(ctx: RunContext[AgentDeps], waypoints: list[Coordinate]) -> bool:
    """Route für eine Strecke, die der Nutzer nach der berechneten Tour mit der Bahn zurückfährt (Abenteuer 326)?"""
    start, end = waypoints[0], waypoints[-1]
    reverse = any(
        haversine_km(start.lat, start.lon, entry["waypoints"][-1].lat, entry["waypoints"][-1].lon) <= TRAIN_END_KM
        and haversine_km(end.lat, end.lon, entry["waypoints"][0].lat, entry["waypoints"][0].lon) <= TRAIN_END_KM
        for entry in ctx.deps.computed_routes
    )
    return reverse and any(
        query["result"].get("connections")
        and haversine_km(start.lat, start.lon, *key[0:2]) <= TRAIN_END_KM
        and haversine_km(end.lat, end.lon, *key[2:4]) <= TRAIN_END_KM
        for key, query in ctx.deps.train_queries.items()
    )


def wants_whole_route(ctx: RunContext[AgentDeps]) -> bool:
    """Wünscht die aktuelle Nachricht den ganzen Fernweg? Frühere zählen nicht ("jetzt doch nur bis Heilbronn")."""
    prompts = [
        part.content
        for message in getattr(ctx, "messages", None) or []
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    ]
    return bool(prompts) and WHOLE_ROUTE.search(prompts[-1]) is not None


def misses_route_ends(graph: RouteGraph, waypoints: list[Coordinate]) -> bool:
    """Beginnt bzw. endet die Route nicht an den Endpunkten des Fernwegs (Richtung egal)? Ohne Angabe im Katalog False."""
    ends = route_ends(graph.names[0]) if len(graph.names) == 1 and graph.source == "catalog" else None
    if ends is None:
        return False

    def close(waypoint: Coordinate, index: int) -> bool:
        return haversine_km(waypoint.lat, waypoint.lon, ends[index].lat, ends[index].lon) <= MAX_SNAP_KM

    first, last = waypoints[0], waypoints[-1]
    return not ((close(first, 0) and close(last, 1)) or (close(first, 1) and close(last, 0)))


def wants_circumnavigation(ctx: RunContext[AgentDeps]) -> bool:
    """Soll die Tour etwas umrunden ("rund um den Tegernsee")? Dann ohne Fähren routen.

    Abenteuer 234: "Tageswanderung rund um den Tegernsee" über Bad Wiessee und Rottach-Egern führte ORS foot-hiking
    über drei Linien der Tegernsee-Schifffahrt quer über den See (10,4 statt 18,4 km). Fähren sind sonst erlaubt.
    """
    return _user_says(ctx, CIRCUMNAVIGATION)


# Name des umrundeten Ziels, falls das Modell `around` nicht angibt: großgeschriebene Wörter nach "rund um (den)",
# vor "umrunden" bzw. "herum", nach "Umrundung des"
_NAME = r"([A-ZÄÖÜ][\w-]*(?:\s+[A-ZÄÖÜ][\w-]*)*)"
CIRCUMNAVIGATION_TARGET = re.compile(
    rf"\b[Rr]und\s+ums?\s+(?:(?:den|die|das)\s+)?{_NAME}"
    rf"|\b(?:den|die|das)\s+{_NAME}\s+(?:zu\s+)?umrund"
    rf"|\bum\s+(?:den|die|das)\s+{_NAME}\s+herum"
    rf"|\bUmrundung\s+(?:des|der|vom)\s+{_NAME}"
)


def circumnavigation_target(ctx: RunContext[AgentDeps]) -> str | None:
    """Zuletzt genanntes Ziel einer Umrundung ("rund um den Tegernsee" → "Tegernsee") oder None."""
    found = None
    for message in getattr(ctx, "messages", None) or []:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    for match in CIRCUMNAVIGATION_TARGET.finditer(part.content):
                        found = next(group for group in match.groups() if group)
    return found


def order_around(waypoints: list[Coordinate]) -> list[int] | None:
    """Reihenfolge der Zwischenorte einer Rundtour im Kreis um ihren Schwerpunkt (Indizes in waypoints[1:-1]).

    Abenteuer 237: "rund um den Tegernsee" ab Tegernsee über Gmund (Nord), Rottach-Egern (Süd), Bad Wiessee (West)
    lief im Zickzack am Ostufer hin und zurück (28,7 km, 60 % doppelt). Die Richtung folgt dem ersten Zwischenort
    des Modells. None, wenn es keine Rundtour mit mindestens zwei Zwischenorten ist.
    """
    start, end, inner = waypoints[0], waypoints[-1], waypoints[1:-1]
    if len(inner) < 2 or haversine_km(start.lat, start.lon, end.lat, end.lon) > LOOP_END_KM:
        return None
    ring = waypoints[:-1]
    lat0 = sum(w.lat for w in ring) / len(ring)
    lon0 = sum(w.lon for w in ring) / len(ring)
    scale = math.cos(math.radians(lat0))

    def angle(w: Coordinate) -> float:
        return math.atan2(w.lat - lat0, (w.lon - lon0) * scale)

    orders = []
    for sign in (1, -1):  # gegen bzw. im Uhrzeigersinn ab dem Start
        orders.append(sorted(range(len(inner)), key=lambda i: (sign * (angle(inner[i]) - angle(start))) % math.tau))
    return min(orders, key=lambda order: order.index(0))


async def _route_chain(
    ctx: RunContext[AgentDeps], chain: list[tuple[str, str]], waypoints: list[Coordinate]
) -> tuple[RouteData | None, str, list[str]]:
    """Probiert die Anbieter der Reihe nach; (Route oder None, Anbieter und Profil, Fehlermeldungen)."""
    now = time.monotonic()
    available = [entry for entry in chain if _slow_until.get(":".join(entry), 0) < now] or chain
    problems: list[str] = []
    for provider, profile in available:
        label = f"{PROVIDER_NAMES[provider]} {profile}"
        try:
            return await ROUTERS[provider](ctx, profile, waypoints), label, problems
        except httpx.HTTPError as exc:
            # Jeder Fehler (Überlast, ungültiger Key, Distanzlimit, nicht routbarer Punkt) → nächster Eintrag
            problems.append(f"{label}: {http_error_message(PROVIDER_NAMES[provider], exc)}")
            if isinstance(exc, httpx.TimeoutException):
                # Hing bei jedem Versuch → eine Weile überspringen
                _slow_until[f"{provider}:{profile}"] = time.monotonic() + SLOW_PROFILE_COOLDOWN_SECONDS
        except (KeyError, IndexError, ValueError) as exc:  # unerwartetes Antwortformat
            problems.append(f"{label}: unerwartete Antwort ({exc})")
    return None, "", problems


async def _route_guided(
    ctx: RunContext[AgentDeps],
    chain: list[tuple[str, str]],
    route_guide: Guide,
    waypoints: list[Coordinate],
    notes: list[str],
) -> tuple[RouteData | None, str, list[str], list[dict[str, Any]]]:
    """Route über die dichten Stützpunkte eines Fernwegs in Teilanfragen; Werte je Etappe aus der Gesamtgeometrie.

    Erreicht kein Router alle Stützpunkte einer Teilanfrage, wird dieser Abschnitt nur zwischen seinem Anfang und Ende
    geroutet (Hinweis in `notes`), statt die ganze Route zu verwerfen: Den Radweg über den Abschlussdeich
    (Nordseeküsten-Radweg in den Niederlanden) erfasst OpenStreetMap als Baustelle, BRouter trekking und ORS fahren
    um das IJsselmeer herum. Zurück kommen Route, Anbieter, Fehlermeldungen und die frei gerouteten Abschnitte
    (`blocked_sections`: Anfang, Ende, km abseits und km auf dem Fernweg).
    """
    dense = [Coordinate(lat=lat, lon=lon) for lat, lon in route_guide.waypoints]
    step = GUIDED_CHUNK_WAYPOINTS - 1  # aufeinanderfolgende Teilanfragen teilen sich einen Anschlusspunkt
    chunks = [dense[i : i + GUIDED_CHUNK_WAYPOINTS] for i in range(0, len(dense) - 1, step)]
    semaphore = asyncio.Semaphore(GUIDED_CONCURRENCY)
    freed: list[tuple[int, float]] = []  # (Index der Teilanfrage, gefahrene km ohne Fernweg)

    async def route_chunk(index: int, chunk: list[Coordinate]) -> tuple[RouteData | None, str, list[str]]:
        async with semaphore:
            route, label, problems = await _route_chain(ctx, chain, chunk)
            if route is None and len(chunk) > 2:
                route, label, more = await _route_chain(ctx, chain, [chunk[0], chunk[-1]])
                problems += more
                if route is not None:
                    freed.append((index, route.distance_m / 1000))
            return route, label, problems

    results = await asyncio.gather(*(route_chunk(index, chunk) for index, chunk in enumerate(chunks)))
    problems = [problem for _, _, chunk_problems in results for problem in chunk_problems]
    routes = [route for route, _, _ in results if route is not None]
    if len(routes) < len(results):
        return None, "", problems, []
    blocked = []
    for index, routed_km in sorted(freed):
        chunk = chunks[index]
        along_km = sum(haversine_km(a.lat, a.lon, b.lat, b.lon) for a, b in itertools.pairwise(chunk))
        blocked.append({
            "from": {"lat": round(chunk[0].lat, 5), "lon": round(chunk[0].lon, 5)},
            "to": {"lat": round(chunk[-1].lat, 5), "lon": round(chunk[-1].lon, 5)},
            "off_route_km": round(routed_km, 1),
            "named_route_km": round(along_km, 1),
            # Verlauf des umfahrenen Fernwegs (jeder 3. Stützpunkt, ~6 km): Die Plan-Prüfung erkennt daran Orte, über
            # die die Route nicht führt (z. B. Kornwerderzand auf dem Abschlussdeich)
            "via": [[round(c.lat, 4), round(c.lon, 4)] for c in chunk[1:-1:BLOCKED_VIA_STEP]],
        })  # fmt: skip
    if blocked:
        notes.append(
            "In blocked_sections ist der Fernweg für den Router nicht befahrbar (in den Kartendaten z. B. als "
            "Baustelle oder gesperrt erfasst), die Route weicht dort ab. Behaupte nicht, sie führe dort über den "
            "Fernweg oder einen gewünschten Abschnitt (z. B. einen Damm), sondern sag dem Nutzer, dass dieser "
            "Abschnitt laut Kartendaten nicht befahrbar ist und die Route ihn umfährt."
        )
    geometry: list[list[float]] = []
    for route in routes:
        geometry += route.geometry[1:] if geometry else route.geometry
    duration = sum(route.duration_s for route in routes)
    ascent, descent = elevation_gain(geometry)
    combined = RouteData(
        geometry=geometry,
        distance_m=sum(route.distance_m for route in routes),
        duration_s=duration,
        ascent_m=ascent,
        descent_m=descent,
        segments=split_segments(geometry, waypoints, duration),
    )
    return combined, " / ".join(dict.fromkeys(label for _, label, _ in results)), problems, blocked


async def _route_quiet(
    ctx: RunContext[AgentDeps], chain: list[tuple[str, str]], waypoints: list[Coordinate], notes: list[str]
) -> tuple[RouteData | None, str, list[str], dict[str, Any] | None]:
    """Route mit möglichst wenig Kilometern auf oder neben Hauptstraßen (siehe app.agent.tools.quiet_roads).

    BRouter routet normal, dann bis zu QUIET_ROUNDS-mal mit den bisher gefundenen Abschnitten an Hauptstraßen als
    Sperrflächen. Jede Runde weicht weiter aus, wird aber länger (Testrunde Oldenburg: 62 km/32 km an Hauptstraßen →
    67/18 → 81/8); gewählt wird die Variante mit dem kleinsten Wert aus km an Hauptstraßen + QUIET_DETOUR_COST × Umweg.
    """
    brouter = next((profile for provider, profile in chain if provider == "brouter"), None)
    if brouter is None:
        return None, "", [], None
    label = f"{PROVIDER_NAMES['brouter']} {brouter}"
    problems: list[str] = []
    try:
        base = await _route_brouter(ctx, brouter, waypoints)
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        problems.append(f"{label}: {http_error_message(PROVIDER_NAMES['brouter'], exc)}")
        notes.append("Hauptstraßen meiden ging nicht (BRouter nicht erreichbar), normal geroutet.")
        return None, "", problems, None

    roads = quiet_roads.MainRoads(waypoints[0].lat)
    try:
        await roads.cover(ctx, base.geometry, ring=True)
    except quiet_roads.TooLong:
        notes.append(
            "Hauptstraßen meiden geht nur für Strecken bis etwa 150 km; für längere Touren je Etappe aufrufen. "
            "Diese Route ist normal geroutet (bevorzugt Radwege, prüft aber nicht, ob sie neben Hauptstraßen liegen)."
        )
        return base, label, problems, None
    except httpx.HTTPError as exc:
        notes.append(
            f"Hauptstraßen nicht prüfbar ({http_error_message('Overpass API', exc)}): Route normal berechnet, "
            "Abschnitte neben Hauptstraßen sind möglich. Sag das dem Nutzer, statt eine ruhige Route zu versprechen."
        )
        return base, label, problems, None

    measured = roads.measure(base.geometry)
    variants = [(base, measured)]
    polygons: list[list[tuple[float, float]]] = []
    current = measured
    for _ in range(QUIET_ROUNDS):
        if not current.runs:
            break
        polygons += [roads.corridor(run) for run in current.runs]
        param = quiet_roads.polygons_param(polygons)
        if len(param) > quiet_roads.MAX_POLYGON_CHARS:
            break
        try:
            candidate = await _route_brouter(ctx, brouter, waypoints, param)
            await roads.cover(ctx, candidate.geometry)
        except (httpx.HTTPError, quiet_roads.TooLong, KeyError, IndexError, ValueError):
            break
        current = roads.measure(candidate.geometry)
        variants.append((candidate, current))

    base_m = measured.distance_m or 1.0

    def score(variant: tuple[RouteData, quiet_roads.Measurement]) -> float:
        detour = max(variant[1].distance_m - base_m, 0.0)
        return variant[1].along_m + QUIET_DETOUR_COST * detour

    allowed = [v for v in variants if v[1].distance_m <= base_m * (1 + QUIET_MAX_DETOUR)]
    route, chosen = min(allowed, key=score)
    info: dict[str, Any] = {
        "along_main_roads_km": round(chosen.along_m / 1000, 1),
        "share_pct": round(100 * chosen.along_m / (chosen.distance_m or 1.0)),
        "before_km": round(measured.along_m / 1000, 1),
        "detour_km": round((chosen.distance_m - measured.distance_m) / 1000, 1),
        "sections": chosen.sections(),
        "variants": [
            {"distance_km": round(m.distance_m / 1000, 1), "along_main_roads_km": round(m.along_m / 1000, 1)}
            for _, m in variants
        ],
    }
    label += " abseits von Hauptstraßen (Straßennetz: © OpenStreetMap-Mitwirkende)"
    notes.append(
        "main_roads: km der Route auf oder direkt neben Bundes-, Landes- und Kreisstraßen (auch straßenbegleitende "
        "Radwege), vorher = ohne Ausweichen. Die Route ist schon die beste der berechneten Varianten; ein erneuter "
        "Aufruf mit denselben Wegpunkten ändert nichts. Nenne dem Nutzer along_main_roads_km und die größten "
        "Abschnitte (sections), behaupte nicht, die Route sei frei von Hauptstraßen. Noch ruhiger geht es nur über "
        "andere Zwischenorte; variants zeigt, wie viel Umweg das Ausweichen kostete."
    )
    return route, label, problems, info


async def plan_route(
    ctx: RunContext[AgentDeps],
    waypoints: list[Coordinate],
    transport: TransportMode,
    route_name: str | None = None,
    avoid_main_roads: bool = False,
    around: str | None = None,
) -> dict[str, Any]:
    """Berechnet eine Route über die angegebenen Wegpunkte (OpenRouteService, Ersatz: BRouter).

    Für mehrtägige Touren die Etappenorte bzw. Unterkünfte als Zwischenpunkte übergeben:
    `segments` enthält dann Distanz, Dauer und Höhenmeter je Teilstück (= je Etappe).

    Args:
        waypoints: Mindestens 2 Koordinaten in Reihenfolge: Start, optionale Zwischenpunkte, Ziel.
        transport: Fortbewegungsart.
        route_name: Ausgeschilderter Fernweg, dem die Route folgen soll (Rad, MTB, Wandern), z. B.
            "Ostseeküsten-Radweg", "Elberadweg", "Rennsteig". Mehrere Fernwege nacheinander mit Komma getrennt in
            Reihenfolge der Tour, z. B. "Hunteradweg, Weserradweg": Die Route wechselt dort, wo sie sich treffen.
            Verlauf aus OpenStreetMap (Katalog bzw. Waymarked Trails, meist wenige Sekunden). Passt kein Name,
            nennt der Fehler die Routen in der Nähe.
        avoid_main_roads: True, wenn der Nutzer ruhige Wege bzw. möglichst wenig Hauptstraßen oder Verkehr wünscht
            (Rad, MTB, Wandern): meidet auch Radwege direkt neben Bundes-, Landes- und Kreisstraßen, auch mit Umweg
            (bis ~40 %). Bei jedem `plan_route` dieser Tour mitgeben. Nicht zusammen mit route_name.
        around: Was die Rundtour umrundet ("rund um den Tegernsee" → "Tegernsee", auch Inseln, Orte, Wälder).
            Start = Ziel übergeben, Zwischenorte nur, wenn der Nutzer sie nennt bzw. als Etappenorte: Das Tool legt
            die Punkte selbst gleichmäßig an den Umriss aus OpenStreetMap (ufernah, alle Seiten, richtige
            Reihenfolge), Zwischenorte weit abseits fallen weg. Nicht zusammen mit route_name.

    Returns:
        route_id (für AdventurePlan.route_ids), distance_km, duration_hours (beim Wandern Gehzeit nach DAV-Formel),
        ascent_m, descent_m, segments (beim Wandern und MTB mit lowest_m, dem tiefsten Punkt der Etappe);
        mit route_name zusätzlich named_route (gefundene Routen, km auf dem Fernweg, Teilstücke abseits davon,
        checkpoints: Punkte entlang der Route mit Kilometerstand für die Wahl der Etappenorte, blocked_sections:
        Abschnitte, auf denen der Fernweg laut Kartendaten nicht befahrbar ist und die Route ihn umfährt);
        mit avoid_main_roads zusätzlich main_roads (km auf bzw. neben Hauptstraßen vorher/nachher, größte Abschnitte);
        hat der Nutzer eine Tagesdistanz genannt, statt checkpoints suggested_stops: ein Etappenende je Tag (ohne Ziel)
        mit Ausweichpunkten earlier und later;
        bei Rundtouren (Start = Ziel, mit Zwischenorten) round_trip (km bzw. % hin und zurück auf derselben Strecke);
        mit around (bzw. erkannter Umrundung) around (Umriss, Länge, Zahl der Punkte, weggelassene Zwischenorte).
    """
    if len(waypoints) < 2:
        return tool_error("Mindestens Start und Ziel als Wegpunkte angeben.")
    if len(waypoints) > 25:
        return tool_error("Maximal 25 Wegpunkte pro Anfrage.")
    ctx.deps.route_calls += 1
    if ctx.deps.route_calls > MAX_ROUTE_CALLS:
        return tool_error(
            f"Schon {MAX_ROUTE_CALLS} Routen in diesem Lauf angefragt, es wird keine weitere berechnet. Gib den Plan "
            "jetzt mit der am besten passenden berechneten Route aus (deren route_id und segments) und nenne "
            "Abweichungen vom Wunsch in den Notizen. Passt keine, frage den Nutzer mit `ask_user`."
        )
    way_note = ""
    added_names: list[str] = []
    if route_name and transport in ROUTE_TYPES:
        added_names = missing_route_names(route_name, user_texts(getattr(ctx, "messages", None)))
        route_name = ", ".join([*added_names, route_name])
    if not around:
        if known := computed_route(ctx, waypoints, transport, route_name, avoid_main_roads):
            return known
        if rides_home_by_train(ctx, waypoints):
            return tool_error(
                "Diese Strecke fährt der Nutzer mit der Bahn zurück, dafür braucht es keine Route. Die Verbindung ist "
                "schon gesucht; nimm sie in `return_journey` auf und plane mit der berechneten Route der Tour weiter."
            )
        if not route_name and transport in ROUTE_TYPES and (way := way_to_add(ctx, waypoints)):
            hinted = ctx.deps.route_ends_hinted
            found = await plan_route(ctx, waypoints, transport, way, avoid_main_roads)
            ctx.deps.route_calls -= 1  # zählt wie ein Aufruf
            if "named_route" in found:
                added = f"route_name „{way}“ ergänzt, weil der Nutzer diesen Fernweg nennt; gib ihn künftig mit an."
                return found | {"note": f"{added} {found.get('note', '')}".strip()}
            if ctx.deps.route_ends_hinted != hinted:
                return found  # Start bzw. Ziel nicht an den Enden des gewünschten Fernwegs
            way_note = (
                f"Diese Route folgt „{way}“ nicht, den der Nutzer nennt: kein Verlauf gefunden oder zu weit entfernt. "
                "Beschreibe sie im Plan nicht als dessen Verlauf und sag dem Nutzer, dass sie davon abweicht."
            )
    requested = waypoints
    chain = ROUTING_CHAIN.get(transport)
    if chain is None:
        return _estimate(waypoints, transport, f"Für '{transport.value}' gibt es kein Straßen-/Wegerouting.")
    if not ctx.deps.settings.ors_api_key:
        chain = [(provider, profile) for provider, profile in chain if provider != "ors"]

    wish = daily_distance(getattr(ctx, "messages", None)) if transport in ROUTE_TYPES else None
    route: RouteData | None = None
    label = ""
    problems: list[str] = []
    notes: list[str] = [way_note] if way_note else []
    named_route: dict[str, Any] | None = None
    direct: tuple[RouteData | None, str, list[str]] | None = None
    main_roads: dict[str, Any] | None = None
    stops = waypoints  # Wegpunkte des Modells; segments und lowest_m beziehen sich darauf
    circumnavigation = wants_circumnavigation(ctx)
    around_info: dict[str, Any] | None = None
    stop_indices: list[int] | None = None
    target = around or (circumnavigation_target(ctx) if circumnavigation else None)
    is_round = haversine_km(waypoints[0].lat, waypoints[0].lon, waypoints[-1].lat, waypoints[-1].lon) <= LOOP_END_KM
    if target and is_round and not route_name:
        circumnavigation = True
        try:
            outline = await find_outline(ctx, target, (waypoints[0].lat, waypoints[0].lon))
        except httpx.HTTPError as exc:
            outline = None
            notes.append(f"Umriss von „{target}“ nicht abrufbar ({http_error_message('Nominatim', exc)}).")
        if outline is None:
            notes.append(f"Kein Umriss für „{target}“ nahe dem Start gefunden; Zwischenorte des Modells verwendet.")
        else:
            planned = plan_around(
                outline, (waypoints[0].lat, waypoints[0].lon), (waypoints[-1].lat, waypoints[-1].lon),
                [(w.lat, w.lon) for w in waypoints[1:-1]], 23,  # mit Start und Ziel höchstens 25 Wegpunkte
            )  # fmt: skip
            waypoints = [Coordinate(lat=round(p[0], 6), lon=round(p[1], 6)) for p in planned.waypoints]
            stops = [waypoints[i] for i in planned.stops]
            stop_indices = planned.stops
            around_info = {
                "outline": outline.name, "kind": outline.kind, "outline_km": round(planned.outline_km, 1),
                "points": len(waypoints) - len(stops),
            }  # fmt: skip
            notes.append(
                f"Umrundung entlang des Umrisses von „{outline.name}“ ({around_info['points']} Punkte am Rand, "
                "gleichmäßig verteilt). segments gelten zwischen Deinen Wegpunkten."
            )
            if planned.dropped:
                around_info["dropped_waypoints"] = planned.dropped
                notes.append(
                    f"Zwischenort(e) {', '.join(map(str, planned.dropped))} liegen über {MAX_STOP_KM:g} km vom Umriss "
                    "entfernt und wurden weggelassen; nenne sie nicht im Plan, außer der Nutzer wünscht den Abstecher "
                    "ausdrücklich (dann ohne around routen)."
                )
    waypoint_order = order_around(waypoints) if circumnavigation and not route_name and not around_info else None
    if waypoint_order == sorted(waypoint_order or []):
        waypoint_order = None
    if waypoint_order:
        inner = waypoints[1:-1]
        waypoints = [waypoints[0], *(inner[i] for i in waypoint_order), waypoints[-1]]
        stops = waypoints
    if avoid_main_roads and not ctx.deps.settings.avoid_main_roads_enabled:
        notes.append(
            f"{MAIN_ROADS_DISABLED} (Kartendienst unzuverlässig): normal geroutet, Abschnitte "
            "an bzw. neben Hauptstraßen sind möglich. Sag dem Nutzer klar, dass die Funktion abgeschaltet ist; schreib "
            "nicht, Du hättest verkehrsarme Wege versucht oder bevorzugt, und nenne keine Parameternamen. Ein "
            "erneuter Aufruf ändert daran nichts."
        )
    elif avoid_main_roads and not _user_says(ctx, QUIET_WORDS):
        # Abenteuer 237: gpt-5-mini setzte es bei "rund um den Tegernsee" ungefragt; die Ausweichroute mied die
        # B 307 am Ufer und ging 38 km mit 1100 Hm über die Berge
        notes.append(
            "avoid_main_roads ignoriert, weil der Nutzer keine ruhigen Wege bzw. wenig Hauptstraßen gewünscht hat: "
            "normal geroutet. Setze es nur auf ausdrücklichen Wunsch und erwähne es nicht im Plan."
        )
    elif avoid_main_roads and transport not in ROUTE_TYPES:
        notes.append("avoid_main_roads gilt nur für Rad, MTB und Wandern; normal geroutet.")
    elif avoid_main_roads and route_name:
        # Der Fernweg legt den Verlauf fest; Ausweichen würde ihn verlassen
        notes.append("avoid_main_roads gilt nicht zusammen mit route_name: Die Route folgt dem Fernweg.")
    elif avoid_main_roads:
        route, label, problems, main_roads = await _route_quiet(ctx, chain, waypoints, notes)
    if route_name and transport not in ROUTE_TYPES:
        notes.append("route_name gilt nur für Rad, MTB und Wandern; normal geroutet.")
    elif route_name:
        points = [(w.lat, w.lon) for w in waypoints]
        graphs: list[RouteGraph] = []
        for name in split_route_names(route_name):
            try:
                loaded = await load_route_graph(ctx, name, transport, points)
            except httpx.HTTPError as exc:
                notes.append(
                    f"Verlauf von „{name}“ nicht abrufbar ({http_error_message('Overpass API', exc)}) – "
                    "die Strecke kann dort vom Fernweg abweichen."
                )
                continue
            if isinstance(loaded, str):
                if name in added_names:  # vom Modell nicht angefragt, also auch kein Fehler
                    continue
                return tool_error(loaded)
            graphs.append(loaded)
        graph = merge_graphs(graphs) if graphs else None
        if graph is None:
            notes.append("Normal geroutet.")
        else:
            if (
                not ctx.deps.route_ends_hinted and ctx.deps.named_route is None and not is_round
                and wants_whole_route(ctx) and misses_route_ends(graph, waypoints)
            ):  # fmt: skip
                ctx.deps.route_ends_hinted = True
                return tool_error(
                    "Keine Route berechnet: Der Nutzer möchte den ganzen Fernweg, Start bzw. Ziel liegen aber nicht "
                    f"an dessen Enden.{ends_advice(graph.names[0])}"
                )
            # BRouter zuerst: viele Teilanfragen, ORS hat ein knappes Tageskontingent
            guided_chain = sorted(chain, key=lambda entry: entry[0] != "brouter")
            direct_km = None
            if len(waypoints) > 2 and not user_named_route(ctx):
                # Direkte Route je Teilstück, um Umwege über den Fernweg zwischen Zwischenorten zu erkennen. Nicht,
                # wenn der Nutzer den Fernweg nennt: Emden → Wilhelmshaven "auf dem Nordseeradweg" mit Etappenorten
                # aus den checkpoints wurde sonst um die Küstenbögen bei Greetsiel und Norden gekürzt.
                direct = await _route_chain(ctx, guided_chain, waypoints)
                if direct[0] is not None and len(direct[0].segments) == len(waypoints) - 1:
                    direct_km = [segment.get("distance", 0) / 1000 for segment in direct[0].segments]
            route_guide = guide(graph, points, direct_km)
            if route_guide.far_waypoints and len(route_guide.off_route_legs) == len(points) - 1:
                # Früher nur ein Hinweis an der frei gerouteten Strecke: gpt-4.1-mini plante trotzdem damit (Abenteuer
                # 283) oder riet immer neue Wegpunkte (284)
                return tool_error(off_route_message(graph, points, route_guide.far_waypoints))
            route, label, problems, blocked = await _route_guided(ctx, guided_chain, route_guide, waypoints, notes)
            if route is None:
                notes.append(f"Routing entlang „{route_name}“ fehlgeschlagen – normal geroutet.")
            else:
                label += f" entlang {', '.join(graph.names)} (Verlauf: © OpenStreetMap-Mitwirkende)"
                # Frei geroutete Abschnitte zählen nicht als Fernweg
                on_route_km = max(route_guide.on_route_km - sum(s["named_route_km"] for s in blocked), 0.0)
                named_route = {
                    "routes": graph.names,
                    "source": graph.source,
                    "on_route_km": round(on_route_km, 1),
                    "off_route_legs": route_guide.off_route_legs,
                }
                if blocked:
                    named_route["blocked_sections"] = blocked
                if route_guide.long_connections:
                    notes.append(
                        f"Abseits des Fernwegs normal angebunden: {', '.join(route_guide.long_connections)} bis zum "
                        "nächsten Punkt des Fernwegs (z. B. weil er vor dem Ziel endet)."
                    )
                if route_guide.gap_legs:
                    named_route["gap_legs"] = route_guide.gap_legs
                    notes.append(
                        "Der Verlauf des Fernwegs ist in OpenStreetMap unterbrochen; die Lücken sind normal geroutet "
                        f"({'; '.join(route_guide.gap_legs)}). Die Route folgt sonst dem Fernweg; erwähne die "
                        "Lücken kurz in den Notizen, ohne den Fernweg deshalb in Frage zu stellen."
                    )
                if route_guide.detour_legs:
                    named_route["detour_legs"] = route_guide.detour_legs
                    notes.append(
                        "Direkt geroutet, weil der Fernweg dort ein Umweg wäre "
                        f"({'; '.join(route_guide.detour_legs)}). "
                        "Beschreibe diese Teilstücke nicht als Fernweg. Will der Nutzer ausdrücklich dem Fernweg "
                        "folgen, lass die Zwischenorte dort weg."
                    )
                if route_guide.partial_legs:
                    notes.append(
                        f"Nur teilweise auf dem Fernweg ({'; '.join(route_guide.partial_legs)}), der Rest normal "
                        "geroutet. Endet der Fernweg dort, geht es eventuell unter anderem Namen weiter: dann beide "
                        "Namen mit Komma in route_name angeben."
                    )
                if route_guide.off_route_legs and on_route_km == 0:  # z. B. keine Verbindung auf dem Fernweg
                    notes.append(
                        "Die Route folgt dem Fernweg an keiner Stelle; beschreibe sie im Plan nicht als dessen Verlauf."
                    )
                # Kilometer-Marken liegen auf der berechneten Route, also nur dort am Fernweg, wo sie ihm folgt. Bei
                # Hamburg–Calais (Fernweg im Katalog endete an der niederländischen Grenze) wählte das Modell die
                # Marken der direkten Route durchs Binnenland als Etappenorte "am Fernweg".
                mostly_on_route = on_route_km >= CHECKPOINT_MIN_ON_ROUTE_SHARE * route.distance_m / 1000
                if route_guide.off_route_legs:
                    notes.append(
                        f"Teilstück(e) {', '.join(map(str, route_guide.off_route_legs))} folgen nicht dem Fernweg "
                        f"({'; '.join(route_guide.off_route_reasons)}). Etappenorte bzw. Unterkünfte näher am "
                        + ("Fernweg wählen, z. B. aus checkpoints." if mostly_on_route else
                           "Fernweg wählen. Die Route liegt überwiegend abseits, daher keine checkpoints.")
                    )  # fmt: skip
                if mostly_on_route:
                    ctx.deps.named_route = ", ".join(graph.names)
                    if wish is None:  # sonst suggested_stops: 29 Marken verleiteten zu 26 Suchen (Abenteuer 292)
                        named_route["checkpoints"] = checkpoints(route.geometry, transport)
    if not route_name and ctx.deps.named_route and len(waypoints) > 2 and user_named_route(ctx):
        # Abenteuer 282: nach der passenden Route (357 km) eine zweite mit Etappenorten ohne route_name (295 km)
        notes.append(
            f"Ohne route_name gerechnet: Diese Route folgt „{ctx.deps.named_route}“ nicht, den der Nutzer wünscht. "
            f'Rufe `plan_route` mit denselben Wegpunkten und route_name "{ctx.deps.named_route}" erneut auf.'
        )
    if route is None and direct is not None and direct[0] is not None:
        route, label = direct[0], direct[1]
    if route is None:
        route, label, chain_problems = await _route_chain(ctx, chain, waypoints)
        problems += chain_problems
    if route is None:
        # Schätzung statt Abbruch, damit der Agent weiterplanen kann. Ohne den Hinweis verteilte gpt-5-mini die
        # Etappen eines Donau-Radwegs gleichmäßig auf der Luftlinie (München, Chiemsee) statt an der Donau.
        estimate = _estimate(waypoints, transport, " ".join(dict.fromkeys(notes + problems)))
        estimate["note"] += " " + ESTIMATE_ADVICE
        return estimate

    if stop_indices and len(route.segments) == len(waypoints) - 1:
        route.segments = merge_segments(route.segments, stop_indices)
    route_id = f"r-{uuid.uuid4().hex[:8]}"
    ctx.deps.routes[route_id] = simplify_track(
        [[round(p[0], 6), round(p[1], 6), *[round(e, 1) for e in p[2:3]]] for p in route.geometry]
    )
    result: dict[str, Any] = {
        "route_id": route_id,
        "estimated": False,
        "source": label,
        "distance_km": round(route.distance_m / 1000, 1),
        "duration_hours": round(route.duration_s / 3600, 1),
        "ascent_m": round(route.ascent_m),
        "descent_m": round(route.descent_m),
        "segments": [
            {
                "distance_km": round(s.get("distance", 0) / 1000, 1),
                "duration_hours": round(s.get("duration", 0) / 3600, 1),
                "ascent_m": round(s.get("ascent", 0)),
                "descent_m": round(s.get("descent", 0)),
            }
            for s in route.segments
        ],
    }
    if around_info:
        result["around"] = around_info
    if circumnavigation:
        notes.append(
            "Umrundung gewünscht: ohne Fähren geroutet."
            + ("" if around_info else " Wähle Zwischenorte rundherum (bei einem See an allen Ufern), damit die Route "
               "das Ziel umschließt, bzw. gib around an.")
        )  # fmt: skip
    if waypoint_order:
        # 1-basiert wie die Zählung der Zwischenorte im Hinweis; segments folgen der neuen Reihenfolge
        result["waypoint_order"] = [i + 1 for i in waypoint_order]
        notes.append(
            "Zwischenorte für die Umrundung im Kreis sortiert (waypoint_order: übergebene Zwischenorte in "
            "gefahrener Reihenfolge); segments und Etappen folgen dieser Reihenfolge."
        )
    if transport == TransportMode.hiking:
        # Gehzeit nach DAV-Formel statt der Router-Dauer (die Höhenmeter kaum berücksichtigt); so braucht der Agent
        # kein estimate_hiking_time je Etappe
        for part in (result, *result["segments"]):
            part["duration_hours"] = walking_hours(part["distance_km"], part["ascent_m"], part["descent_m"])
        notes.append("duration_hours: reine Gehzeit nach DAV-Formel ohne Pausen (mit Pausen etwa 20-30 % mehr).")
    if transport in (TransportMode.hiking, TransportMode.mtb) and len(result["segments"]) == len(stops) - 1:
        for segment, lowest in zip(result["segments"], lowest_points(ctx.deps.routes[route_id], stops), strict=False):
            if lowest is not None:
                segment["lowest_m"] = round(lowest)
    if named_route:
        result["named_route"] = named_route
    climbs = shorter_climbs(getattr(ctx, "messages", None))
    if climbs and len(result["segments"]) == len(stops) - 1:
        # Für check_daily_distance und zur Erklärung der kürzeren Etappen
        gained = long_climbs(route.geometry)
        cuts = [*cut_indices(route.geometry, stops), len(gained) - 1][: len(stops)]
        for segment, (a, b) in zip(result["segments"], itertools.pairwise(cuts), strict=True):
            segment["long_climbs_m"] = round(gained[b] - gained[a])
    if (
        wish
        and not ctx.deps.stops_suggested  # sonst käme nach einem Abstecher zur Unterkunft eine andere Aufteilung
        and any(segment["distance_km"] > wish.longest for segment in result["segments"])
        and (stops_per_day := suggested_stops(route.geometry, wish, fixed_days(ctx.messages), climbs))
    ):
        ctx.deps.stops_suggested = True
        result["suggested_stops"] = stops_per_day
        notes.append(
            f"suggested_stops: Etappenenden für {wish} pro Tag. Suche Unterkünfte nur an diesen "
            f"{len(stops_per_day)} Punkten (alle `find_accommodation` im selben Schritt; nur ohne Treffer bei "
            "earlier bzw. later), wähle je Punkt genau eine und rufe `plan_route` dann mit Start, diesen "
            "Unterkünften und Ziel auf."
            + (
                " Etappen mit viel Anstieg sind dabei schon kürzer, wie vom Nutzer gewünscht: Übernimm das so, gleiche "
                "die Längen nicht an und such dort eher bei earlier als bei later."
                if climbs else ""
            )
        )  # fmt: skip
    if main_roads:
        result["main_roads"] = main_roads
    track = ctx.deps.routes[route_id]
    if len(waypoints) > 2 and is_loop(track):
        doubled, total = doubled_km(track)
        result["round_trip"] = {"doubled_km": round(doubled, 1), "doubled_pct": round(100 * doubled / (total or 1))}
        if note := loop_note(doubled, total, route_name):
            notes.append(note)
    if notes:
        result["note"] = " ".join(notes)
    # Nicht wiederverwenden: Umrundungen (Wegpunkte geändert) und Routen, die den gewünschten Fernweg verfehlen
    missed = bool(route_name) and (named_route is None or bool(named_route["off_route_legs"]))
    if not around_info and not circumnavigation and not missed and len(route.segments) == len(requested) - 1:
        ctx.deps.computed_routes.append({
            "waypoints": requested, "transport": transport, "avoid_main_roads": avoid_main_roads,
            "names": {normalize(name) for name in split_route_names(route_name or "")}, "result": result,
        })  # fmt: skip
    return result


def walking_hours(distance_km: float, ascent_m: float = 0, descent_m: float = 0) -> float:
    """Gehzeit nach der DAV-/SAC-Faustformel: 4 km/h, 300 Hm/h Aufstieg, 500 Hm/h Abstieg; die kleinere zählt halb."""
    horizontal = distance_km / 4
    vertical = ascent_m / 300 + descent_m / 500
    return round(max(horizontal, vertical) + min(horizontal, vertical) / 2, 1)


def estimate_hiking_time(distance_km: float, ascent_m: float = 0, descent_m: float = 0) -> dict[str, Any]:
    """Berechnet die Gehzeit einer Wanderetappe nach der DAV-/SAC-Faustformel.

    Horizontal 4 km/h, Aufstieg 300 Hm/h, Abstieg 500 Hm/h; die kleinere Zeit zählt zur Hälfte.

    Args:
        distance_km: Strecke in km.
        ascent_m: Aufstieg in Höhenmetern.
        descent_m: Abstieg in Höhenmetern.
    """
    return {
        "walking_hours": walking_hours(distance_km, ascent_m, descent_m),
        "hint": "Reine Gehzeit ohne Pausen; mit Pausen etwa 20-30 % aufschlagen.",
    }
