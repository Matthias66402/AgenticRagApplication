import asyncio
import re
import time
from typing import Any

import httpx
from pydantic_ai import RunContext

from app.agent.deps import AgentDeps
from app.agent.tools.common import haversine_km, http_error_message, response_json, tool_error

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

# Nominatim-Nutzungsrichtlinie: max. 1 Anfrage pro Sekunde
_rate_lock = asyncio.Lock()
_last_request = 0.0
_cache: dict[tuple[str, str | None], list[dict[str, Any]]] = {}

# Nicht jeder Bahnhof heißt "Hbf": Leer ist in OpenStreetMap "Leer (Ostfriesland)", die Suche nach "Leer Hbf" findet
# nichts. Ohne Treffer wird dann "Bahnhof <Ort>" gesucht und nur ein Bahnhof bzw. Haltepunkt übernommen (bei Orten
# ohne Bahnhof liefert die Suche sonst Bushaltestellen und Bahnhofstraßen).
MAIN_STATION_RE = re.compile(r"\b(hbf|hauptbahnhof)\b\.?", re.IGNORECASE)
STATION_TYPES = {"railway/station", "railway/halt", "building/train_station", "public_transport/station"}


async def _throttle() -> None:
    global _last_request
    async with _rate_lock:
        wait = 1.0 - (time.monotonic() - _last_request)
        if wait > 0:
            await asyncio.sleep(wait)
        _last_request = time.monotonic()


async def nominatim_search(ctx: RunContext[AgentDeps], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Gedrosselte Nominatim-Suche (gemeinsam für Geocoding und Unterkunftssuche)."""
    await _throttle()
    response = await ctx.deps.http.get(
        NOMINATIM_URL,
        params={"format": "jsonv2", "accept-language": "de"} | params,
        headers={"User-Agent": ctx.deps.settings.nominatim_user_agent},
    )
    response.raise_for_status()
    return response_json(response)


def station_fallback(place_name: str) -> str | None:
    """Suchbegriff "Bahnhof <Ort>" für "<Ort> Hbf" bzw. "<Ort> Hauptbahnhof", sonst None."""
    if not MAIN_STATION_RE.search(place_name):
        return None
    town = MAIN_STATION_RE.sub("", place_name).split(",")[0].strip()
    return f"Bahnhof {town}" if town else None


def _inside(item: dict[str, Any], area: dict[str, Any]) -> bool:
    south, north, west, east = (float(v) for v in area.get("boundingbox", ()) or (0, 0, 0, 0))
    return south <= float(item["lat"]) <= north and west <= float(item["lon"]) <= east


def _type(item: dict[str, Any]) -> str:
    return f"{item.get('category', '')}/{item.get('type', '')}"


def _distance_km(a: dict[str, Any], b: dict[str, Any]) -> float:
    return haversine_km(float(a["lat"]), float(a["lon"]), float(b["lat"]), float(b["lon"]))


def _prefer_main_locality(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gleichnamigen Ort vor die Gemeinde ziehen, in der er liegt.

    Ohne verknüpften Ortspunkt liefert Nominatim für eine Gemeinde den Mittelpunkt ihrer Fläche, bei großen
    Einheitsgemeinden oft kilometerweit vom Ort entfernt (Gemeinde Worpswede: mitten im Teufelsmoor). Die
    gleichnamige Ortschaft bzw. der Ortspunkt innerhalb der Gemeinde (höherer place_rank) liegt dagegen am Ortskern.

    Bei Ilsenburg ist es umgekehrt: Die Gemeinde liegt am Ortskern, die Fläche des Ortsteils hat ihren Mittelpunkt 5 km
    entfernt im Wald (Abenteuer 338: keine Bahnverbindung dorthin). Liegt ein gleichnamiger Bahnhof unter den
    Treffern, rückt die Ortschaft deshalb nur vor, wenn sie nicht weiter von ihm entfernt ist als die Gemeinde.
    """
    ordered = list(items)
    for i, area in enumerate(ordered):
        if area.get("category") != "boundary":
            continue
        stations = [
            s for s in items if _type(s) in STATION_TYPES and s.get("name") == area.get("name") and _inside(s, area)
        ]
        for j in range(i + 1, len(ordered)):
            locality = ordered[j]
            if (
                locality.get("category") in ("boundary", "place")
                and locality.get("name") == area.get("name")
                and locality.get("place_rank", 0) > area.get("place_rank", 0)
                and _inside(locality, area)
                and all(_distance_km(locality, s) <= _distance_km(area, s) for s in stations)
            ):
                ordered.insert(i, ordered.pop(j))
                return ordered
    return ordered


async def geocode(
    ctx: RunContext[AgentDeps], place_name: str, country_codes: str | None = None
) -> list[dict[str, Any]] | dict[str, Any]:
    """Ermittelt Koordinaten für einen Ort, Berg, eine Hütte oder Adresse (OpenStreetMap/Nominatim).

    Args:
        place_name: Name des Ortes, z. B. "Garmisch-Partenkirchen" oder "Zugspitze".
        country_codes: Optional kommagetrennte ISO-Ländercodes zur Eingrenzung, z. B. "de,at,ch".

    Returns:
        Bis zu 3 Treffer mit name, lat, lon und type, der beste zuerst.
    """
    key = (place_name.strip().lower(), country_codes)
    if key in _cache:
        return _cache[key]

    params: dict[str, Any] = {"q": place_name, "limit": 3}
    if country_codes:
        params["countrycodes"] = country_codes
    try:
        items = await nominatim_search(ctx, params)
        if not items and (fallback := station_fallback(place_name)):
            found = await nominatim_search(ctx, params | {"q": fallback})
            items = [i for i in found if _type(i) in STATION_TYPES]
    except httpx.HTTPError as exc:
        return tool_error(http_error_message("Nominatim", exc))

    results = [
        {
            "name": item.get("display_name", place_name),
            "lat": round(float(item["lat"]), 6),
            "lon": round(float(item["lon"]), 6),
            "type": _type(item),
        }
        for item in _prefer_main_locality(items)
    ]
    if not results:
        return tool_error(f"Kein Ort zu '{place_name}' gefunden. Schreibweise prüfen oder den Nutzer fragen.")
    _cache[key] = results
    return results
