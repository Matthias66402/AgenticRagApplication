"""Verlauf ausgeschilderter Fernwege (OSM-Routenrelationen, z. B. Ostseeküsten-Radweg) als Leitlinie fürs Routing.

Quelle ist zuerst der vorab importierte Katalog (Tabelle long_distance_routes, app.seed.long_distance_routes): sofort
verfügbar und mit weiteren Namen wie "Ostseeradweg". Fehlt der Fernweg dort, liefert Waymarked Trails die Routen nahe
den Wegpunkten und den Verlauf der passenden (meist in unter einer Sekunde, aufbereitete OSM-Daten). Ist Waymarked
Trails nicht erreichbar, sucht Overpass live die passenden Relationen, die übrigen Abschnitte derselben Superroute
und deren Wege (oft ein bis zwei Minuten, die öffentlichen Server sind häufig überlastet).
Aus den Wegen entsteht ein Graph; zwischen den Wegpunkten wird der kürzeste Pfad innerhalb des Fernwegs gesucht.
`plan_route` gibt diesen Pfad als dichte Stützpunkte an den Router, der Höhen und Fahrzeiten liefert. Die Wege einer
Relation sind in OSM ungeordnet und enthalten Varianten; der Graph braucht keine Reihenfolge.
"""

import functools
import heapq
import itertools
import json
import math
import re
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from pydantic_ai import RunContext
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.agent.deps import AgentDeps
from app.agent.plan_schema import TransportMode
from app.agent.tools.accommodation import query_overpass
from app.agent.tools.common import haversine_km, response_json
from app.models import LongDistanceRoute

Point = tuple[float, float]  # (lat, lon)
Way = tuple[list[int], list[Point]]  # Knoten-IDs und Koordinaten

ROUTE_TYPES: dict[TransportMode, str] = {
    TransportMode.cycling: "bicycle|mtb",
    TransportMode.mtb: "bicycle|mtb",
    TransportMode.hiking: "hiking|foot",
}
NAME_KEYS = ("name", "name:de", "official_name", "alt_name", "short_name")
NETWORK_RANK = {"icn": 0, "iwn": 0, "ncn": 1, "nwn": 1, "rcn": 2, "rwn": 2}

# Relationen werden über Wege im Umkreis der Wegpunkte gefunden (schnell, liefert passende Namensvorschläge);
# weitere Abschnitte desselben Fernwegs kommen über die übergeordnete Superroute dazu.
SEARCH_RADIUS_M = 3000
# Wege nur im Bereich der Wegpunkte plus Rand, auf ein Raster gerundet (gleiche Abfrage bei neuen Unterkünften)
BBOX_MARGIN_DEG = 0.3
BBOX_GRID_DEG = 0.5
OVERPASS_TIMEOUT_SECONDS = 90

# Waymarked Trails (https://waymarkedtrails.org): je Fortbewegungsart eine Instanz, MTB-Touren auch auf Radrouten
WAYMARKED_URLS: dict[TransportMode, list[str]] = {
    TransportMode.cycling: ["https://cycling.waymarkedtrails.org/api/v1"],
    TransportMode.mtb: ["https://mtb.waymarkedtrails.org/api/v1", "https://cycling.waymarkedtrails.org/api/v1"],
    TransportMode.hiking: ["https://hiking.waymarkedtrails.org/api/v1"],
}
WAYMARKED_GROUP_RANK = {"INT": 0, "NAT": 1, "REG": 2, "LOC": 3}
WAYMARKED_TIMEOUT_SECONDS = 60  # Verlauf sehr langer Routen (EuroVelo 12: 12 MB) braucht einige Sekunden
MAX_AREA_QUERIES = 6  # Gebietssuchen je Fernweg: Start, Ziel und gleichmäßig verteilte Zwischenpunkte
EARTH_RADIUS_M = 6378137.0  # Web-Mercator (EPSG:3857), Koordinatensystem der Waymarked-Trails-API

GRID_DEG = 0.01  # Zellgröße des Suchrasters (~1 km)
# Wegpunkte bis zu dieser Entfernung werden normal zum Fernweg hin angebunden, das Teilstück folgt dann dem Fernweg
# (Tønder und Hurup liegen 8-9 km von der Vestkystruten); weiter entfernte Teilstücke werden direkt geroutet
MAX_SNAP_KM = 15.0
# Lange Teilstücke dürfen weiter entfernt anbinden: bis zu diesem Anteil der Luftlinie, höchstens LONG_LEG_SNAP_KM.
# Der Camino del Norte endet in OSM hinter Arzúa, 21 km vor Santiago; Irun–Santiago (~550 km Luftlinie) soll ihm
# trotzdem folgen statt komplett direkt (durchs Landesinnere) geroutet zu werden.
LONG_LEG_SNAP_SHARE = 0.1
LONG_LEG_SNAP_KM = 50.0
# Liegt ein Wegpunkt auch dann zu weit weg, folgt das Teilstück dem Fernweg bis zu dessen nächstem Punkt und wird
# erst von dort normal geroutet, sofern dieser Abschnitt mindestens diesen Anteil der Luftlinie abdeckt (Fernweg im
# Katalog endet in Passau, Ziel ist Wien: ~370 von 580 km auf dem Fernweg statt komplett direkt)
PARTIAL_MIN_SHARE = 0.5
# … und die direkten Anbindungen zusammen höchstens diesen Anteil ausmachen. Sonst wurde eine 55-km-Etappe, deren
# Endpunkte 43 und 67 km landeinwärts lagen, über 226 km am Fernweg entlang geführt.
PARTIAL_MAX_DETACHED_SHARE = 0.5
GAP_KM = 0.1  # Lücken zwischen Wegen der Relation bis zu dieser Länge werden überbrückt
# Größere Lücken im Verlauf (in OSM unterbrochene Relation, z. B. EuroVelo 10 zwischen Karlshamn und Ronneby) bis zu
# dieser Länge frei geroutet überbrücken, höchstens MAX_BRIDGES je Teilstück
BRIDGE_KM = 40.0
MAX_BRIDGES = 5
# Pfad länger als 6 × Luftlinie (+2 km) → Fernweg verbindet die Punkte nicht sinnvoll (z. B. nur über das andere
# Flussufer weit entfernt). Küstenwege um Halbinseln und Buchten sind oft 3-4 × so lang wie die Luftlinie
# (Nordseeküsten-Radweg Emden–Wilhelmshaven: 201 km bei 62 km Luftlinie); genau diesen Verlauf will der Nutzer.
DETOUR_LIMIT = 6.0
# Zwischen genannten Zwischenorten: Fernweg länger als 1,6 × die direkte Route (+3 km) → Teilstück frei routen.
# Vareler Hafen → Dangast → Wilhelmshaven Südstrand "entlang des Jadebusens": Der Nordseeküsten-Radweg führt hinter
# Dangast landeinwärts über Neustadtgödens (33,6 km statt 16,8 km am Deich). Ohne Zwischenorte (nur Start und Ziel,
# Emden → Wilhelmshaven um die Halbinsel) ist der lange Fernweg genau der Wunsch und bleibt.
DIRECT_DETOUR_FACTOR = 1.6
DIRECT_DETOUR_SLACK_KM = 3.0
SAMPLE_SPACING_KM = 2.0  # Abstand der Stützpunkte für den Router
SNAP_POINT_MIN_KM = 0.2  # Einstiegspunkt auf dem Fernweg nur bei spürbarem Abstand als eigener Stützpunkt

MAX_CANDIDATES = 15
CACHE_SECONDS = 6 * 3600
MAX_CACHED_GRAPHS = 8


CATALOG_FILE = Path(__file__).parents[2] / "seed" / "long_distance_routes.json"


@dataclass(frozen=True)
class RouteEnd:
    name: str
    lat: float
    lon: float

    def __str__(self) -> str:
        return f"{self.name} (lat {self.lat}, lon {self.lon})"


@functools.cache
def route_ends(name: str) -> tuple[RouteEnd, RouteEnd] | None:
    """(Anfang, Ende) eines Fernwegs laut Katalogdatei, bei Flüssen von der Quelle zur Mündung; None ohne Angabe.

    Von Hand gepflegt und nur bei Fernwegen, deren Verlauf im Katalog vollständig ist (nicht Elbe und Donau: Quelle
    bzw. Mündung fehlen dort). Abenteuer 283/284: Geocoding fand für "Quelle Neckar" einen Ort im Bauland bzw. für
    eine erfundene "Neckarquelle, Fischingen" nichts; das Modell riet dann Koordinaten im Odenwald.
    """
    for entry in json.loads(CATALOG_FILE.read_text(encoding="utf-8")):
        if entry["name"] == name and "ends" in entry:
            start, end = (RouteEnd(**e) for e in entry["ends"])
            return start, end
    return None


def ends_advice(name: str) -> str:
    """Endpunkte als Hinweis für den Agenten, z. B. in Tool-Fehlern; leer ohne Angabe im Katalog."""
    if (ends := route_ends(name)) is None:
        return ""
    return (
        f" „{name}“ verläuft von {ends[0]} bis {ends[1]}. Für die ganze Strecke rufe `plan_route` mit genau diesen "
        "beiden Wegpunkten auf (Reihenfolge = Fahrtrichtung)."
    )


def normalize(text: str) -> str:
    """Kleinbuchstaben ohne Akzente, Leer- und Sonderzeichen: "Ostseeküsten-Radweg" → "ostseekuestenradweg"."""
    text = text.lower()
    for umlaut, replacement in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        text = text.replace(umlaut, replacement)
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if c.isalnum() and not unicodedata.combining(c))


# Grundwort eines Wegnamens, bei "Hunte- und Weserradweg" für beide gemeint
WAY_WORD = re.compile(
    r"-?(radfernweg|fernradweg|radwanderweg|radweg|radroute|wanderweg|höhenweg|fernweg)e?$", re.IGNORECASE
)


def split_route_names(text: str) -> list[str]:
    """Einzelne Fernwege aus `route_name`: durch Komma getrennt oder "Hunte- und Weserradweg".

    Abenteuer 305: Der zusammengezogene Name wurde als ein Fernweg gesucht und nicht gefunden, die Tour lief dann
    abseits beider Wege. Ein "und" in echten Namen ("Radtour durch Geest und Moor") trennt nicht.
    """
    parts: list[str] = []
    for part in (p.strip() for p in text.split(",")):
        pieces = [p.strip() for p in re.split(r"\s+(?:und|&)\s+", part)]
        parts += pieces if all(p.endswith("-") or WAY_WORD.search(p) for p in pieces) else [part]
    names: list[str] = []
    way_word = ""
    for part in reversed(parts):  # das Grundwort steht erst beim letzten Namen
        if match := WAY_WORD.search(part):
            way_word = match[1].lower()
        elif part.endswith("-"):
            part = part.rstrip("-") + way_word
        names.insert(0, part)
    return [name for name in dict.fromkeys(names) if name]


# "entlang des Hunte- und Weserradwegs", "Hunte-, Weser- und Elberadweg", "Hunteradweg und Weserradweg"
JOINED_WAYS = re.compile(
    r"(?:[\w-]+-\s*,\s*)*[\w-]+(?:-|radweg|wanderweg|fernweg)\s+(?:und|&)\s+"
    r"[\w-]*(?:radfernweg|fernradweg|radwanderweg|radweg|radroute|wanderweg|höhenweg|fernweg)",
    re.IGNORECASE,
)


def missing_route_names(route_name: str, texts: list[str]) -> list[str]:
    """Fernwege, die der Nutzer zusammen mit denen aus `route_name` genannt hat, die dort aber fehlen.

    Bei "entlang des Hunte- und Weserradwegs" gab gpt-4.1-mini in 2 von 3 Läufen nur "Weserradweg" an. Es zählt die
    letzte Nachricht, die einen der Wege nennt ("jetzt doch nur auf dem Weserradweg").
    """
    named = split_route_names(route_name)
    given = {normalize(name) for name in named}
    for text in reversed(texts):
        if not any(normalize(WAY_WORD.sub("", name)) in normalize(text) for name in named):
            continue
        for match in JOINED_WAYS.finditer(text):
            names = split_route_names(match[0])
            if given < {normalize(name) for name in names}:
                return [name for name in names if normalize(name) not in given]
        return []
    return []


# Eigenname eines Fernwegs in einer Nachricht. "Via" nur groß und mit großem Folgewort (nicht "via Bremen")
WAY_NAME = re.compile(
    r"\bVia[ -][A-ZÄÖÜ]\w+(?:[ -][A-ZÄÖÜ]\w+)?"
    r"|\b[A-ZÄÖÜ][\w-]{2,}?-?(?:[Rr]adfernweg|[Ff]ernradweg|[Rr]adwanderweg|[Rr]adweg|[Rr]adroute|[Ww]anderweg|[Hh]öhenweg"
    r"|[Ff]ernweg)(?=e?s?\b)"
    r"|\b(?!Bahnsteig|Bürgersteig)[A-ZÄÖÜ]\w{2,}steig(?=s?\b)|\b(?:EV|EuroVelo) ?\d+\b"
)
# "Radfernweg", "Fahrradroute": irgendein Weg, kein Name
GENERIC_WAY = re.compile(r"(?:fahr|rad|fern|wander|haupt|rund)+(?:weg|route)", re.IGNORECASE)
WAY_REJECTED = re.compile(r"\b(nicht|kein\w*|ohne|statt|anstatt|abseits|\w*meiden|verlassen)\b", re.IGNORECASE)


def named_way(texts: list[str]) -> str | None:
    """Fernweg(e), denen die Tour laut Nutzer folgen soll, als `route_name`; None, wenn keiner eindeutig genannt ist.

    Es zählt die letzte Nachricht dazu. Mehrere Wege nur, wenn sie zusammen genannt sind ("Hunte- und Weserradweg"),
    sonst bliebe offen, welcher für welche Strecke gilt ("hin auf dem Hunteradweg, zurück auf dem Weserradweg").
    """
    for text in reversed(texts):
        for sentence in re.split(r"[.!?]\s+|\n", text):
            if WAY_REJECTED.search(sentence) and re.search(r"weg\b|wegs\b|route\b|steig\b|\bVia\b", sentence):
                return None
        joined = [split_route_names(match[0]) for match in JOINED_WAYS.finditer(text)]
        rest = JOINED_WAYS.sub(" ", text)
        single = {
            normalize(match[0]): match[0] for match in WAY_NAME.finditer(rest) if not GENERIC_WAY.fullmatch(match[0])
        }
        if len(joined) + len(single) > 1:
            return None
        if joined:
            return ", ".join(joined[0])
        if single:
            return next(iter(single.values()))
    return None


def short_name(tags: dict[str, str]) -> str:
    """Name ohne Abschnittsangabe: "D2 Ostseeküsten-Radweg - Abschnitt SH-Ost" → "D2 Ostseeküsten-Radweg"."""
    name = tags.get("name") or tags.get("ref") or ""
    return re.split(r"\s+[-–:]\s+", name)[0]


def without_ref(text: str) -> str:
    """Name ohne vorangestelltes Kürzel: "EV10 Ostseeküsten-Radweg" → "Ostseeküsten-Radweg"."""
    return re.sub(r"^(\S*\d\S*\s+)+", "", text)


def catalog_matches(query: str, names: list[str]) -> bool:
    """Katalogeintrag passt: gleicher Name bzw. weiterer Name (auch ohne Kürzel davor) oder längerer Namensanfang.

    Kürzel wie "D1" müssen exakt passen, sonst träfe "D1" auch "D10".
    """
    wanted = {normalize(query), normalize(without_ref(query))} - {""}
    known = [normalize(n) for n in names]
    return any(w == n or (len(w) >= 6 and n.startswith(w)) for w in wanted for n in known)


def matches(query: str, tags: dict[str, str]) -> bool:
    """Name beginnt mit der Suche (ein Kürzel wie "D2" oder "EV10" davor darf fehlen) oder `ref` ist gleich.

    Bewusst kein beliebiger Teilstring: "Ostseeradweg" soll nicht den "Nord-Ostsee-Radweg" treffen.
    """
    wanted = normalize(query)
    if len(wanted) < 2:
        return False
    if normalize(tags.get("ref", "")) == wanted:
        return True
    for key in NAME_KEYS:
        text = tags.get(key, "")
        if text and (normalize(text).startswith(wanted) or normalize(without_ref(text)).startswith(wanted)):
            return True
    return False


def search_bbox(points: list[Point]) -> tuple[float, float, float, float]:
    """(Süd, West, Nord, Ost) um alle Punkte, nach außen auf das Raster gerundet."""
    grid = BBOX_GRID_DEG
    return (
        round(math.floor((min(p[0] for p in points) - BBOX_MARGIN_DEG) / grid) * grid, 2),
        round(math.floor((min(p[1] for p in points) - BBOX_MARGIN_DEG) / grid) * grid, 2),
        round(math.ceil((max(p[0] for p in points) + BBOX_MARGIN_DEG) / grid) * grid, 2),
        round(math.ceil((max(p[1] for p in points) + BBOX_MARGIN_DEG) / grid) * grid, 2),
    )


def relation_query(transport: TransportMode, points: list[Point]) -> str:
    around = "".join(f"way(around:{SEARCH_RADIUS_M},{lat:.4f},{lon:.4f});" for lat, lon in points)
    return f'[out:json][timeout:60];\n({around});\nrel(bw)["route"~"^({ROUTE_TYPES[transport]})$"];\nout tags;'


def way_query(relation_ids: list[int], bbox: tuple[float, float, float, float]) -> str:
    # Lokale statt globaler Bounding Box: schneidet die Geometrie der Wege nicht ab
    s, w, n, e = bbox
    ids = ",".join(str(i) for i in relation_ids)
    return (
        f"[out:json][timeout:{OVERPASS_TIMEOUT_SECONDS}];\n"
        f"rel(id:{ids})->.found;\n"
        f'rel(br.found)["type"="superroute"]->.parents;\n'
        f"(.found; rel(r.parents););\n"  # gefundene Abschnitte und ihre Geschwister
        f"way(r)({s},{w},{n},{e});\n"
        f"out skel geom;"
    )


def _cell(lat: float, lon: float) -> tuple[int, int]:
    return math.floor(lat / GRID_DEG), math.floor(lon / GRID_DEG)


@dataclass
class RouteGraph:
    names: list[str]
    # Woher der Verlauf stammt (Schlüssel in app.agent.data_sources.PROVIDERS): catalog, waymarked oder overpass
    source: str = ""
    coords: dict[int, Point] = field(default_factory=dict, repr=False)
    edges: dict[int, dict[int, float]] = field(default_factory=dict, repr=False)
    grid: dict[tuple[int, int], list[int]] = field(default_factory=dict, repr=False)
    _components: dict[int, int] = field(default_factory=dict, repr=False)

    def _connect(self, a: int, b: int) -> None:
        km = haversine_km(*self.coords[a], *self.coords[b])
        self.edges.setdefault(a, {})[b] = km
        self.edges.setdefault(b, {})[a] = km

    def nearby(self, lat: float, lon: float, radius_km: float) -> list[tuple[float, int]]:
        """(Entfernung, Knoten) aller Knoten im Umkreis."""
        dlat = math.ceil(radius_km / 111.0 / GRID_DEG)
        dlon = math.ceil(radius_km / (111.0 * max(math.cos(math.radians(lat)), 0.1)) / GRID_DEG)
        row, col = _cell(lat, lon)
        found = []
        for r in range(row - dlat, row + dlat + 1):
            for c in range(col - dlon, col + dlon + 1):
                for node in self.grid.get((r, c), []):
                    km = haversine_km(lat, lon, *self.coords[node])
                    if km <= radius_km:
                        found.append((km, node))
        return found

    def snap(self, point: Point, radius_km: float = MAX_SNAP_KM) -> tuple[int, float] | None:
        """Nächster Knoten des Fernwegs (Knoten, Entfernung in km) oder None, wenn weiter als `radius_km`."""
        found = self.nearby(*point, radius_km)
        if not found:
            return None
        km, node = min(found)
        return node, km

    def nearest(self, point: Point) -> tuple[int, float] | None:
        """Nächster Knoten des Fernwegs in beliebiger Entfernung (Knoten, Entfernung in km); None ohne Knoten."""
        if not self.coords:
            return None
        lat, lon = point
        scale = math.cos(math.radians(lat))
        node = min(self.coords, key=lambda n: (self.coords[n][0] - lat) ** 2 + ((self.coords[n][1] - lon) * scale) ** 2)
        return node, haversine_km(lat, lon, *self.coords[node])

    def component(self, node: int) -> int:
        """Nummer des zusammenhängenden Teils des Netzes, zu dem der Knoten gehört (beim ersten Aufruf berechnet)."""
        if not self._components:
            for first in self.coords:
                if first in self._components:
                    continue
                number = len(self._components)
                self._components[first] = number
                stack = [first]
                while stack:
                    for neighbour in self.edges.get(stack.pop(), {}):
                        if neighbour not in self._components:
                            self._components[neighbour] = number
                            stack.append(neighbour)
        return self._components[node]

    def bridged_path(self, start: int, goal: int) -> tuple[list[Point], float, float] | None:
        """Pfad über Lücken im Verlauf: im Teil des Starts bis zum Knoten, der dem Ziel am nächsten liegt, von dort
        zum nächsten Knoten eines anderen Teils (höchstens BRIDGE_KM, näher am Ziel) usw.; (Punkte, km auf dem
        Fernweg, km in Lücken) oder None."""
        target = self.coords[goal]
        points: list[Point] = []
        on_route = gaps = 0.0
        current = start
        for _ in range(MAX_BRIDGES):
            part = self.component(current)
            if part == self.component(goal):
                break
            members = [n for n, c in self._components.items() if c == part]
            exit_ = min(members, key=lambda n: haversine_km(*self.coords[n], *target))
            remaining = haversine_km(*self.coords[exit_], *target)
            candidates = [
                (km, node) for km, node in self.nearby(*self.coords[exit_], BRIDGE_KM)
                if self.component(node) != part and haversine_km(*self.coords[node], *target) < remaining
            ]  # fmt: skip
            path = self.shortest_path(current, exit_)
            if not candidates or path is None:
                return None
            km, current = min(candidates)
            points += path[0]
            on_route += path[1]
            gaps += km
        else:
            return None
        path = self.shortest_path(current, goal)
        if path is None:
            return None
        return points + path[0], on_route + path[1], gaps

    def shortest_path(self, start: int, goal: int) -> tuple[list[Point], float] | None:
        """Dijkstra innerhalb des Fernwegs; (Punkte, Länge in km) oder None ohne Verbindung."""
        dist = {start: 0.0}
        previous: dict[int, int] = {}
        queue = [(0.0, start)]
        while queue:
            km, node = heapq.heappop(queue)
            if node == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                return [self.coords[n] for n in reversed(path)], km
            if km > dist[node]:
                continue
            for neighbour, length in self.edges.get(node, {}).items():
                candidate = km + length
                if candidate < dist.get(neighbour, math.inf):
                    dist[neighbour] = candidate
                    previous[neighbour] = node
                    heapq.heappush(queue, (candidate, neighbour))
        return None


def overpass_ways(data: dict[str, Any]) -> list[Way]:
    ways = []
    for element in data.get("elements", []):
        if element.get("type") == "way":
            # Overpass liefert für fehlende Knoten null
            nodes = zip(element.get("nodes", []), element.get("geometry", []), strict=False)
            pairs = [(n, (p["lat"], p["lon"])) for n, p in nodes if p]
            ways.append(([n for n, _ in pairs], [p for _, p in pairs]))
    return ways


def to_mercator(lat: float, lon: float) -> tuple[float, float]:
    return math.radians(lon) * EARTH_RADIUS_M, math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * EARTH_RADIUS_M


def from_mercator(x: float, y: float) -> Point:
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_RADIUS_M)) - math.pi / 2)
    return round(lat, 6), round(math.degrees(x / EARTH_RADIUS_M), 6)


def area_bbox(point: Point, radius_km: float) -> str:
    """Quadrat um den Punkt in Web-Mercator (West, Süd, Ost, Nord) für `list/by_area`."""
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * max(math.cos(math.radians(point[0])), 0.1))
    west, south = to_mercator(point[0] - dlat, point[1] - dlon)
    east, north = to_mercator(point[0] + dlat, point[1] + dlon)
    return f"{west:.0f},{south:.0f},{east:.0f},{north:.0f}"


def spread(points: list[Point], count: int) -> list[Point]:
    """Start, Ziel und gleichmäßig verteilte Zwischenpunkte, höchstens `count`."""
    if len(points) <= count:
        return points
    return list(dict.fromkeys(points[round(i * (len(points) - 1) / (count - 1))] for i in range(count)))


def waymarked_ways(details: dict[str, Any], ways: dict[int, Way]) -> None:
    """Wege aus `details/relation/{id}` in `ways` (nach Weg-ID, Abschnitte mehrerer Relationen nur einmal).

    Die API liefert keine Knoten-IDs; gemeinsame Knoten benachbarter Wege haben aber dieselben Koordinaten.
    """

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            geometry = node.get("geometry")
            if isinstance(geometry, dict) and geometry.get("type") == "LineString" and "id" in node:
                coords = [from_mercator(x, y) for x, y in geometry["coordinates"]]
                ways.setdefault(node["id"], ([hash(p) for p in coords], coords))
                return
            for key, value in node.items():
                if key != "tags":
                    walk(value)

    walk(details.get("route"))


async def waymarked_get(
    http: httpx.AsyncClient, user_agent: str, url: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    response = await http.get(url, params=params, headers={"User-Agent": user_agent}, timeout=WAYMARKED_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response_json(response)


async def waymarked_relation_ways(
    http: httpx.AsyncClient, user_agent: str, base: str, relation_ids: list[int]
) -> list[Way]:
    """Wege der Relationen (samt Abschnitten) aus Waymarked Trails; auch für den Import des Katalogs.

    Raises:
        httpx.HTTPError: Waymarked Trails nicht erreichbar.
    """
    ways: dict[int, Way] = {}
    for relation_id in relation_ids:
        waymarked_ways(await waymarked_get(http, user_agent, f"{base}/details/relation/{relation_id}"), ways)
    return list(ways.values())


def not_found_message(name: str, ranked: list[tuple[int, str]]) -> str:
    """Hinweis mit den Routen nahe den Wegpunkten, Fernwege zuerst (international, national, regional, lokal).

    Abenteuer 338: Statt des nicht gefundenen Heinewegs nahm gpt-4.1-mini den "Fernwanderweg Harz" aus der Liste, die
    Etappe über den Brocken wurde damit 37 statt 20 km lang.
    """
    candidates = list(dict.fromkeys(n for _, n in sorted(ranked) if n))[:MAX_CANDIDATES]
    names = ", ".join(f"„{n}“" for n in candidates)
    return (
        f"Keine ausgeschilderte Route „{name}“ nahe den Wegpunkten gefunden (OpenStreetMap). "
        + (
            f"Routen dort: {names}. Meint einer dieser Namen denselben Weg (andere Schreibweise), erneut mit ihm bzw. "
            "einem Teil davon aufrufen. Sonst keinen anderen Weg nehmen, sondern "
            if names
            else "Dann "
        )
        + f"mit denselben Wegpunkten ohne route_name routen und im Plan sagen, dass der Verlauf von „{name}“ nicht "
        "gefunden wurde."
    )


async def waymarked_graph(
    ctx: RunContext[AgentDeps], name: str, transport: TransportMode, waypoints: list[Point],
    other_names: Sequence[str] = (),
) -> RouteGraph | str:  # fmt: skip
    """Graph aus Waymarked Trails: Routen im Umkreis der Wegpunkte, davon die passenden mit ihrem Verlauf.

    `list/by_area` liefert nur die obersten Relationen (Superrouten mit allen Abschnitten).

    Raises:
        httpx.HTTPError: Waymarked Trails nicht erreichbar.
    """
    http, user_agent = ctx.deps.http, ctx.deps.settings.nominatim_user_agent
    near: dict[tuple[str, int], dict[str, Any]] = {}
    for base in WAYMARKED_URLS[transport]:
        for point in spread(waypoints, MAX_AREA_QUERIES):
            params = {"bbox": area_bbox(point, MAX_SNAP_KM), "limit": 100}
            for result in (await waymarked_get(http, user_agent, f"{base}/list/by_area", params)).get("results", []):
                near.setdefault((base, result["id"]), result)
    wanted = [name, *other_names]
    found = {
        key: r for key, r in near.items()
        if any(matches(n, {"name": r.get("name", ""), "ref": r.get("ref", "")}) for n in wanted)
    }  # fmt: skip
    if not found:
        return not_found_message(
            name, [(WAYMARKED_GROUP_RANK.get(r.get("group"), 4), short_name(r)) for r in near.values()]
        )

    ways: list[Way] = []
    for base in dict.fromkeys(base for base, _ in found):
        ways += await waymarked_relation_ways(http, user_agent, base, [rid for b, rid in found if b == base])
    return build_graph(sorted({short_name(r) for r in found.values()} - {""}), ways, "waymarked")


def build_graph(names: list[str], ways: list[Way], source: str = "") -> RouteGraph:
    graph = RouteGraph(names=names, source=source)
    node_way: dict[int, int] = {}
    ends: list[int] = []
    for index, (way_nodes, way_coords) in enumerate(ways):
        nodes = [(node, (point[0], point[1])) for node, point in zip(way_nodes, way_coords, strict=False)]
        for node, point in nodes:
            if node not in graph.coords:
                graph.coords[node] = point
                graph.grid.setdefault(_cell(*point), []).append(node)
                node_way[node] = index
        for (a, _), (b, _) in itertools.pairwise(nodes):
            graph._connect(a, b)
        if nodes:
            ends += [nodes[0][0], nodes[-1][0]]

    # Lücken schließen: Sackgassen-Enden mit dem nächsten Knoten eines anderen Wegs verbinden
    for end in ends:
        if len(graph.edges.get(end, {})) != 1:
            continue
        nearby = graph.nearby(*graph.coords[end], GAP_KM)
        others = [(km, node) for km, node in nearby if node_way[node] != node_way[end]]
        if others:
            graph._connect(end, min(others)[1])
    return graph


def merge_graphs(graphs: list[RouteGraph]) -> RouteGraph:
    """Mehrere Fernwege als ein Netz, z. B. erst Hunteradweg, dann Weserradweg: Der kürzeste Pfad wechselt dort, wo
    sie sich berühren. Gemeinsame Knoten verbinden sie schon (gleiche OSM-ID bzw. gleiche Koordinaten); zusätzlich
    wird jeder Knoten mit dem nächsten Knoten der übrigen Fernwege im Umkreis von GAP_KM verbunden."""
    if len(graphs) == 1:
        return graphs[0]
    merged = RouteGraph(
        names=list(dict.fromkeys(name for graph in graphs for name in graph.names)),
        source=",".join(dict.fromkeys(graph.source for graph in graphs if graph.source)),
    )
    for graph in graphs:
        joins: list[tuple[int, int]] = []
        for node, point in graph.coords.items():
            if node in merged.coords:
                continue
            if merged.coords and (nearby := merged.nearby(*point, GAP_KM)):
                joins.append((node, min(nearby)[1]))
        for node, point in graph.coords.items():
            if node not in merged.coords:
                merged.coords[node] = point
                merged.grid.setdefault(_cell(*point), []).append(node)
        for node, neighbours in graph.edges.items():
            merged.edges.setdefault(node, {}).update(neighbours)
        for a, b in joins:
            merged._connect(a, b)
    return merged


def sample(points: list[Point], spacing_km: float) -> list[Point]:
    """Punkte im Abstand `spacing_km` entlang des Pfads, ohne Anfang und Ende."""
    samples = []
    travelled = 0.0
    for a, b in itertools.pairwise(points):
        travelled += haversine_km(*a, *b)
        if travelled >= spacing_km:
            samples.append(b)
            travelled = 0.0
    if samples and samples[-1] == points[-1]:
        samples.pop()
    return samples


@dataclass
class Guide:
    """Dichte Wegpunktliste für den Router und wie viel davon auf dem Fernweg liegt."""

    waypoints: list[Point]
    on_route_km: float
    off_route_legs: list[int]  # 1-basierte Nummern der Teilstücke, die nicht dem Fernweg folgen
    off_route_reasons: list[str] = field(default_factory=list)  # je Teilstück abseits ein Grund, für den Agenten
    # Wegpunkte, die bei langen Teilstücken weiter als MAX_SNAP_KM vom Fernweg normal angebunden werden
    long_connections: list[str] = field(default_factory=list)
    # Teilstücke, die dem Fernweg nur zum Teil folgen (Wegpunkt zu weit weg), je ein Text für den Agenten
    partial_legs: list[str] = field(default_factory=list)
    # Teilstücke, auf denen der Fernweg ein Umweg gegenüber der direkten Route wäre (frei geroutet), je ein Text
    detour_legs: list[str] = field(default_factory=list)
    # Teilstücke mit Lücken im Verlauf des Fernwegs, die frei geroutet überbrückt wurden, je ein Text
    gap_legs: list[str] = field(default_factory=list)
    # 1-basierte Nummern der Wegpunkte, die für ihr Teilstück zu weit vom Fernweg liegen
    far_waypoints: list[int] = field(default_factory=list)


def partial_path(
    graph: RouteGraph, a: Point, b: Point, start: tuple[int, float] | None, goal: tuple[int, float] | None
) -> tuple[tuple[int, float], tuple[int, float], tuple[list[Point], float], float] | None:
    """Teilstück mit zu weit entferntem Wegpunkt: dem Fernweg zwischen den Punkten folgen, die Start und Ziel am
    nächsten liegen, wenn das mindestens PARTIAL_MIN_SHARE der Luftlinie abdeckt; (Einstieg, Ausstieg, Pfad, km in
    überbrückten Lücken des Verlaufs)."""
    entry, exit_ = start or graph.nearest(a), goal or graph.nearest(b)
    if entry is None or exit_ is None or entry[0] == exit_[0]:
        return None
    straight = haversine_km(*a, *b)
    along = haversine_km(*graph.coords[entry[0]], *graph.coords[exit_[0]])
    if along < PARTIAL_MIN_SHARE * straight or entry[1] + exit_[1] > PARTIAL_MAX_DETACHED_SHARE * straight:
        return None
    path = graph.shortest_path(entry[0], exit_[0])
    gaps = 0.0
    if path is None and (bridged := graph.bridged_path(entry[0], exit_[0])):
        # Abenteuer 255: Die D-Route 8 (Rhein-Route) hat kleine Lücken in OpenStreetMap; ohne Überbrückung galt
        # Basel → Hoek van Holland (endet ~130 km hinter dem Fernweg) als komplett abseits
        path, gaps = (bridged[0], bridged[1]), bridged[2]
    if path is None or path[1] > DETOUR_LIMIT * along + 2:
        return None
    return entry, exit_, path, gaps


def leg_snap_km(straight_km: float) -> float:
    return min(LONG_LEG_SNAP_KM, max(MAX_SNAP_KM, LONG_LEG_SNAP_SHARE * straight_km))


def guide(graph: RouteGraph, waypoints: list[Point], direct_km: list[float] | None = None) -> Guide:
    """Dichte Wegpunkte entlang des Fernwegs. `direct_km`: Länge der direkten Route je Teilstück; nur bei
    Zwischenorten wird damit ein Umweg über den Fernweg erkannt und das Teilstück frei geroutet."""
    snaps = [graph.snap(p) for p in waypoints]
    compare = direct_km is not None and len(direct_km) == len(waypoints) - 1 and len(waypoints) > 2
    dense = [waypoints[0]]
    on_route_km = 0.0
    off_route_legs = []
    reasons = []
    long_connections = []
    partial_legs = []
    detour_legs = []
    gap_legs: list[str] = []
    far_waypoints: list[int] = []
    for leg, (a, b) in enumerate(itertools.pairwise(waypoints)):
        path = None
        straight = haversine_km(*a, *b)
        radius = leg_snap_km(straight)
        wider = radius > MAX_SNAP_KM
        start = snaps[leg] or (graph.snap(a, radius) if wider else None)
        goal = snaps[leg + 1] or (graph.snap(b, radius) if wider else None)
        far = [str(i + 1) for i, snap in ((leg, start), (leg + 1, goal)) if snap is None]
        if far and (partial := partial_path(graph, a, b, start, goal)):
            start, goal, path, gaps = partial
            if gaps:
                gap_legs.append(f"Teilstück {leg + 1}: {gaps:.0f} km")
            detached = ", ".join(
                f"Wegpunkt {i + 1} {snap[1]:.0f} km" for i, snap in ((leg, start), (leg + 1, goal)) if snap[1] > radius
            )
            partial_legs.append(
                f"Teilstück {leg + 1}: {path[1]:.0f} km auf dem Fernweg, dann direkt angebunden ({detached} entfernt)"
            )
        elif far:
            far_waypoints += [int(number) for number in far]
            reasons.append(f"Teilstück {leg + 1}: Wegpunkt {' und '.join(far)} weiter als {radius:.0f} km vom Fernweg")
        else:
            long_connections += [
                f"Wegpunkt {i + 1} ({snap[1]:.0f} km)"
                for i, snap in ((leg, start), (leg + 1, goal))
                if snap[1] > MAX_SNAP_KM
            ]
            path = graph.shortest_path(start[0], goal[0])
            if path is None and (bridged := graph.bridged_path(start[0], goal[0])):
                path = bridged[0], bridged[1]
                gap_legs.append(f"Teilstück {leg + 1}: {bridged[2]:.0f} km")
            if path is None:
                reasons.append(f"Teilstück {leg + 1}: keine Verbindung auf dem Fernweg")
            elif path[1] > DETOUR_LIMIT * straight + 2:
                reasons.append(
                    f"Teilstück {leg + 1}: auf dem Fernweg {path[1]:.0f} km bei {straight:.0f} km Luftlinie (Umweg)"
                )
                path = None
        if path and compare:
            via_route = path[1] + start[1] + goal[1]
            if via_route > DIRECT_DETOUR_FACTOR * direct_km[leg] + DIRECT_DETOUR_SLACK_KM:
                detour_legs.append(
                    f"Teilstück {leg + 1}: {via_route:.0f} km über den Fernweg, {direct_km[leg]:.0f} km direkt"
                )
                partial_legs = [text for text in partial_legs if not text.startswith(f"Teilstück {leg + 1}:")]
                dense.append(b)
                continue
        if path:
            points, km = path
            if start[1] > SNAP_POINT_MIN_KM:
                dense.append(points[0])
            dense += sample(points, SAMPLE_SPACING_KM)
            if goal[1] > SNAP_POINT_MIN_KM:
                dense.append(points[-1])
            on_route_km += km
        else:
            off_route_legs.append(leg + 1)
        dense.append(b)
    return Guide(
        dense,
        on_route_km,
        off_route_legs,
        reasons,
        list(dict.fromkeys(long_connections)),
        partial_legs,
        detour_legs,
        gap_legs,
        list(dict.fromkeys(far_waypoints)),
    )


def off_route_message(graph: RouteGraph, waypoints: list[Point], far: list[int]) -> str:
    """Fehlertext, wenn die Route dem Fernweg nirgends folgen kann: Entfernung der Wegpunkte und wo er verläuft."""
    name = ", ".join(graph.names)
    distances = []
    for number in far[:4]:
        if nearest := graph.nearest(waypoints[number - 1]):
            lat, lon = graph.coords[nearest[0]]
            distances.append(
                f"Wegpunkt {number} liegt {nearest[1]:.0f} km entfernt (nächster Punkt: lat {lat:.4f}, lon {lon:.4f})"
            )
    return (
        f"Keine Route berechnet: Mit diesen Wegpunkten folgt sie „{name}“ an keiner Stelle. {'; '.join(distances)}."
        + ends_advice(graph.names[0] if len(graph.names) == 1 else "")
        + " Rate keine Koordinaten, sondern nimm genannte Orte per `geocode`. Nur wenn der Nutzer diesem Fernweg gar "
        "nicht folgen will, route ohne route_name."
    )


async def catalog_overview(deps: AgentDeps) -> str:
    """Importierte Fernwege mit weiteren Namen für die Instructions; leer ohne Katalog.

    Ohne diese Liste rät das Modell Namen wie "North Sea Cycle Route", die erst eine langsame Live-Suche auslösen.
    """
    columns = (
        LongDistanceRoute.name,
        LongDistanceRoute.aliases,
        LongDistanceRoute.route_type,
        LongDistanceRoute.course,
    )
    try:
        async with deps.session_factory() as session:
            rows = (await session.execute(select(*columns).order_by(LongDistanceRoute.name))).all()
    except SQLAlchemyError:
        return ""
    return "\n".join(
        f"- {r.name} ({r.route_type})"
        + (f", auch: {', '.join(r.aliases)}" if r.aliases else "")
        + (f"; Verlauf: {r.course}" if r.course else "")
        + (f"; Endpunkte: {ends[0]} → {ends[1]}" if (ends := route_ends(r.name)) else "")
        for r in rows
    )


# Katalog-ID -> (Importzeitpunkt, Graph); ein neuer Import ersetzt den Graphen
_catalog_graphs: dict[int, tuple[Any, RouteGraph]] = {}


async def catalog_graph(
    ctx: RunContext[AgentDeps], name: str, transport: TransportMode
) -> tuple[RouteGraph, list[str]] | None:
    """(Graph, Name und weitere Namen) eines importierten Fernwegs oder None, wenn der Katalog keinen passenden enthält."""
    route_types = ROUTE_TYPES[transport].split("|")
    columns = (LongDistanceRoute.id, LongDistanceRoute.name, LongDistanceRoute.aliases, LongDistanceRoute.imported_at)
    try:
        async with ctx.deps.session_factory() as session:
            rows = (await session.execute(select(*columns).where(LongDistanceRoute.route_type.in_(route_types)))).all()
            match = next((r for r in rows if catalog_matches(name, [r.name, *r.aliases])), None)
            if match is None:
                return None
            names = [match.name, *match.aliases]
            cached = _catalog_graphs.get(match.id)
            if cached and cached[0] == match.imported_at:
                return cached[1], names
            ways = await session.scalar(select(LongDistanceRoute.ways).where(LongDistanceRoute.id == match.id))
    except SQLAlchemyError:
        return None  # z. B. Tabelle fehlt (Migration nicht ausgeführt) → live über Waymarked Trails bzw. Overpass
    graph = build_graph(
        [match.name], [(nodes, [(lat, lon) for lat, lon in coords]) for nodes, coords in ways or []], "catalog"
    )
    _catalog_graphs[match.id] = (match.imported_at, graph)
    return graph, names


async def overpass_graph(
    ctx: RunContext[AgentDeps], name: str, transport: TransportMode, waypoints: list[Point],
    bbox: tuple[float, float, float, float], other_names: Sequence[str] = (),
) -> RouteGraph | str:  # fmt: skip
    """Graph aus Overpass (Ersatz für Waymarked Trails): Relationen nahe den Wegpunkten, Wege in der Bounding Box.

    Raises:
        httpx.HTTPError: Overpass nicht erreichbar.
    """
    data = await query_overpass(ctx, relation_query(transport, waypoints), timeout=OVERPASS_TIMEOUT_SECONDS)
    relations = [r for r in data.get("elements", []) if r.get("type") == "relation"]
    found = [r for r in relations if any(matches(n, r.get("tags", {})) for n in (name, *other_names))]
    if not found:
        tags = [r.get("tags", {}) for r in relations]
        return not_found_message(name, [(NETWORK_RANK.get(t.get("network", ""), 3), short_name(t)) for t in tags])

    query = way_query(sorted(r["id"] for r in found), bbox)
    ways = await query_overpass(ctx, query, timeout=OVERPASS_TIMEOUT_SECONDS + 10, cache=False)
    names = sorted({short_name(r.get("tags", {})) for r in found} - {""})
    return build_graph(names, overpass_ways(ways), "overpass")


# (Name normalisiert, Fortbewegungsart, Bounding Box) -> (Ablaufzeitpunkt, Graph). Spätere Aufrufe derselben Tour
# (z. B. mit den gewählten Unterkünften als Wegpunkte) brauchen so keine erneute Abfrage mehr.
_graphs: dict[tuple[str, TransportMode, tuple[float, ...]], tuple[float, RouteGraph]] = {}


async def load_route_graph(
    ctx: RunContext[AgentDeps], name: str, transport: TransportMode, waypoints: list[Point]
) -> RouteGraph | str:
    """Graph des Fernwegs aus dem Katalog, sonst live aus Waymarked Trails bzw. Overpass im Bereich der Wegpunkte;
    Text mit Namensvorschlägen, wenn keine Relation passt.

    Raises:
        httpx.HTTPError: Weder Waymarked Trails noch Overpass erreichbar.
    """
    other_names: list[str] = []
    catalog_name = ""
    if catalog := await catalog_graph(ctx, name, transport):
        graph, names = catalog
        if any(graph.snap(point) for point in waypoints):
            return graph
        # Abenteuer 216/217: "Ostsee-Radweg" von Malmö nach Kalmar traf den Katalogeintrag (Deutschland, Polen),
        # 500 km entfernt; die Route folgte ihm "an keiner Stelle". Dort gilt derselbe Fernweg unter anderem Namen
        # (EuroVelo 10), daher live mit allen Namen des Eintrags suchen.
        other_names = [n for n in names if normalize(n) != normalize(name)]
        catalog_name = names[0]

    bbox = search_bbox(waypoints)
    key = (normalize(name), transport, bbox)
    cached = _graphs.get(key)
    if cached and cached[0] > time.monotonic():
        return cached[1]

    try:
        graph = await waymarked_graph(ctx, name, transport, waypoints, other_names)
    except (httpx.HTTPError, ValueError, KeyError):  # nicht erreichbar oder unerwartete Antwort
        graph = await overpass_graph(ctx, name, transport, waypoints, bbox, other_names)
    if isinstance(graph, str):
        return graph + ends_advice(catalog_name)
    if len(_graphs) >= MAX_CACHED_GRAPHS:
        _graphs.pop(next(iter(_graphs)))
    _graphs[key] = (time.monotonic() + CACHE_SECONDS, graph)
    return graph
