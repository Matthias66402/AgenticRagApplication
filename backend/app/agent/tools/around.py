"""Umrundungen ("rund um den Tegernsee"): Wegpunkte am Umriss statt geratener Zwischenorte.

Das Modell riet die Zwischenorte einer Umrundung und lag dabei immer wieder daneben: im Zickzack (Abenteuer 237),
eine Seite fehlte (Abenteuer 239, erster Versuch), oder ein Ort abseits kam dazu (Kreuth, 5 km südlich des Sees).
Auch richtige Orte liegen nicht am Ufer, `foot-hiking` ging dazwischen über die Hänge (568 Hm für eine Seerunde).
Hier kommt der Umriss aus OpenStreetMap (Nominatim mit Polygon), und die Punkte liegen gleichmäßig knapp an Land
daneben: bei Gewässern außerhalb, bei Inseln innerhalb, sonst (Orte, Wälder) auf der Grenze.
"""

import itertools
import math
from dataclasses import dataclass
from typing import Any

from pydantic_ai import RunContext

from app.agent.deps import AgentDeps
from app.agent.tools.common import haversine_km
from app.agent.tools.geocode import nominatim_search

# Abstand der Punkte vom Umriss zur Land-Seite (m) und ihr Abstand entlang des Umrisses (km). Knapp neben dem Ufer
# rastet der Router auf dem Uferweg ein; mit 120 m am steilen Westufer des Schliersees auf Hangwegen (10,2 km,
# 326 Hm statt 8,8 km, 195 Hm)
LAND_OFFSET_M = 20.0
POINT_SPACING_KM = 1.5
MIN_POINTS = 6
# Treffer nur, wenn der Umriss so nah am Start liegt (km) bzw. Zwischenorte so nah am Umriss
MAX_START_KM = 15.0
MAX_STOP_KM = 1.5
# Ohne Abstand zu Zwischenorten des Modells entstünden kurze Stichwege
MIN_GAP_KM = 0.8
# Vereinfachung des Polygons durch Nominatim (Grad, ~30 m); hält die Antwort klein
POLYGON_THRESHOLD = 0.0003

# Kategorien bzw. Typen aus Nominatim: Land liegt außerhalb (Gewässer) bzw. innerhalb (Inseln) des Umrisses
WATER = {"water", "lake", "reservoir", "pond", "bay", "lagoon", "basin"}
ISLAND = {"island", "islet"}
# Bevorzugt vor Verwaltungsgrenzen gleichen Namens ("Tegernsee": See vor der Stadt)
NATURAL = {"natural", "water", "waterway", "landuse", "leisure", "place"}

Point = tuple[float, float]  # (lat, lon)


@dataclass
class Outline:
    name: str
    kind: str  # z. B. "natural/water"
    ring: list[Point]
    land_side: int  # +1 außen (Gewässer), -1 innen (Insel), 0 auf der Linie


def _rings(geojson: dict[str, Any]) -> list[list[Point]]:
    """Äußere Ringe eines (Multi-)Polygons als (lat, lon)."""
    if geojson.get("type") == "Polygon":
        polygons = [geojson["coordinates"]]
    elif geojson.get("type") == "MultiPolygon":
        polygons = geojson["coordinates"]
    else:
        return []
    return [[(c[1], c[0]) for c in polygon[0]] for polygon in polygons if polygon and len(polygon[0]) >= 4]


def _land_side(category: str, kind: str) -> int:
    if kind in ISLAND:
        return -1
    if kind in WATER or category == "water":
        return 1
    return 0


async def find_outline(ctx: RunContext[AgentDeps], name: str, start: Point) -> Outline | None:
    """Umriss des Ziels einer Umrundung nahe dem Start; natürliche Objekte vor Verwaltungsgrenzen."""
    items = await nominatim_search(
        ctx, {"q": name, "polygon_geojson": 1, "polygon_threshold": POLYGON_THRESHOLD, "limit": 5}
    )
    candidates = []
    for item in items:
        rings = _rings(item.get("geojson") or {})
        if not rings:
            continue
        ring = max(rings, key=len)
        if min(haversine_km(*start, *p) for p in ring) > MAX_START_KM:
            continue
        category, kind = item.get("category", ""), item.get("type", "")
        candidates.append((category not in NATURAL, Outline(
            name=item.get("display_name", name), kind=f"{category}/{kind}", ring=ring,
            land_side=_land_side(category, kind),
        )))  # fmt: skip
    candidates.sort(key=lambda c: c[0])
    return candidates[0][1] if candidates else None


def _xy(p: Point, lat0: float) -> tuple[float, float]:
    """Lokale Ebene in km (für Richtungen und Flächen genügt die Näherung)."""
    return p[1] * 111.32 * math.cos(math.radians(lat0)), p[0] * 110.57


def _cumulative(ring: list[Point]) -> list[float]:
    lengths = [0.0]
    for a, b in itertools.pairwise(ring):
        lengths.append(lengths[-1] + haversine_km(*a, *b))
    return lengths


def _at(ring: list[Point], lengths: list[float], position: float) -> tuple[Point, int]:
    """Punkt bei `position` km entlang des Rings und Index des Abschnitts."""
    position %= lengths[-1]
    for i in range(len(ring) - 1):
        if lengths[i + 1] >= position:
            span = lengths[i + 1] - lengths[i] or 1.0
            t = (position - lengths[i]) / span
            a, b = ring[i], ring[i + 1]
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])), i
    return ring[-1], len(ring) - 2


def _position(ring: list[Point], lengths: list[float], p: Point) -> tuple[float, float]:
    """(km entlang des Rings am Lotfußpunkt, Abstand in km) für den nächsten Abschnitt."""
    px, py = _xy(p, p[0])
    best = (math.inf, 0.0)
    for i in range(len(ring) - 1):
        ax, ay = _xy(ring[i], p[0])
        bx, by = _xy(ring[i + 1], p[0])
        dx, dy = bx - ax, by - ay
        span = dx * dx + dy * dy
        t = min(max(((px - ax) * dx + (py - ay) * dy) / span, 0.0), 1.0) if span else 0.0
        distance = math.hypot(px - ax - t * dx, py - ay - t * dy)
        if distance < best[0]:
            best = (distance, lengths[i] + t * (lengths[i + 1] - lengths[i]))
    return best[1], best[0]


def _offset(ring: list[Point], segment: int, p: Point, meters: float, orientation: int) -> Point:
    """`p` um `meters` senkrecht zum Abschnitt verschoben, positiv nach außen."""
    lat0 = p[0]
    ax, ay = _xy(ring[segment], lat0)
    bx, by = _xy(ring[segment + 1], lat0)
    tx, ty = bx - ax, by - ay
    norm = math.hypot(tx, ty) or 1.0
    # Gegen den Uhrzeigersinn liegt das Innere links; außen ist rechts vom Abschnitt
    nx, ny = orientation * ty / norm, -orientation * tx / norm
    km = meters / 1000
    return p[0] + ny * km / 110.57, p[1] + nx * km / (111.32 * math.cos(math.radians(lat0)))


def _orientation(ring: list[Point]) -> int:
    lat0 = ring[0][0]
    points = [_xy(p, lat0) for p in ring]
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in itertools.pairwise(points))
    return 1 if area > 0 else -1


@dataclass
class AroundPlan:
    waypoints: list[Point]  # Start, Punkte und Zwischenorte in Reihenfolge, Ziel
    stops: list[int]  # Indizes in waypoints, die das Modell übergeben hat (Start, Zwischenorte, Ziel)
    dropped: list[int]  # Zwischenorte des Modells (1-basiert) zu weit vom Umriss
    outline_km: float


def plan_around(outline: Outline, start: Point, end: Point, stops: list[Point], max_points: int) -> AroundPlan:
    """Wegpunkte rund um den Umriss ab dem Start. Zwischenorte des Modells nahe dem Umriss bleiben (an ihrer Stelle
    entlang des Umrisses), weiter entfernte fallen weg. Die Richtung folgt dem ersten verbliebenen Zwischenort."""
    ring = outline.ring if outline.ring[0] == outline.ring[-1] else [*outline.ring, outline.ring[0]]
    lengths = _cumulative(ring)
    total = lengths[-1]
    origin, _ = _position(ring, lengths, start)
    kept: list[tuple[float, Point]] = []
    dropped: list[int] = []
    for number, stop in enumerate(stops, 1):
        position, distance = _position(ring, lengths, stop)
        if distance > MAX_STOP_KM:
            dropped.append(number)
        else:
            kept.append((position, stop))

    direction = 1
    if kept:
        first = (kept[0][0] - origin) % total
        direction = 1 if first <= total / 2 else -1

    def along(position: float) -> float:
        return (direction * (position - origin)) % total

    count = max(MIN_POINTS, round(total / POINT_SPACING_KM))
    count = max(min(count, max_points - len(kept)), 0)
    side = outline.land_side * _orientation(ring)
    marks: list[tuple[float, Point, bool]] = [(along(position), stop, True) for position, stop in kept]
    for k in range(1, count + 1):
        rel = total * k / (count + 1)
        if any(abs(rel - mark[0]) < MIN_GAP_KM for mark in marks if mark[2]):
            continue
        point, segment = _at(ring, lengths, origin + direction * rel)
        if side:
            point = _offset(ring, segment, point, LAND_OFFSET_M, side)
        marks.append((rel, point, False))
    marks.sort(key=lambda mark: mark[0])
    waypoints = [start, *(mark[1] for mark in marks), end]
    indices = [0, *(i + 1 for i, mark in enumerate(marks) if mark[2]), len(waypoints) - 1]
    return AroundPlan(waypoints=waypoints, stops=indices, dropped=dropped, outline_km=total)


def merge_segments(segments: list[dict[str, float]], stops: list[int]) -> list[dict[str, float]]:
    """Teilstücke zwischen allen Wegpunkten zu Teilstücken zwischen den Wegpunkten des Modells zusammenfassen."""
    merged = []
    for a, b in itertools.pairwise(stops):
        parts = segments[a:b]
        merged.append(
            {key: sum(part.get(key, 0) for part in parts) for key in ("distance", "duration", "ascent", "descent")}
        )
    return merged
