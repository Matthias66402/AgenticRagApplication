import datetime as dt
import itertools
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from pydantic_ai import ModelRequest, UserPromptPart

from app.agent.deps import AgentDeps
from app.agent.plan_schema import AccommodationType, TransportMode
from app.agent.tools import accommodation, around, named_route, quiet_roads, routing
from app.agent.tools import geocode as geocode_module
from app.agent.tools.accommodation import find_accommodation
from app.agent.tools.common import haversine_km
from app.agent.tools.geocode import geocode, station_fallback
from app.agent.tools.routing import (
    BROUTER_URL,
    ESTIMATE_ADVICE,
    ORS_URL,
    Coordinate,
    computed_route,
    elevation_gain,
    estimate_hiking_time,
    loop_note,
    plan_route,
    walking_hours,
)  # fmt: skip
from app.agent.tools.sun import sun_times
from app.agent.tools.transit import (
    _line,
    bahn_search_url,
    find_train_connections,
    format_train_queries,
    next_timetable_change,
    timetable_change,
)
from app.agent.tools.weather import ARCHIVE_URL, FORECAST_URL, get_weather
from app.config import get_settings
from app.db import SessionLocal
from app.models import LongDistanceRoute

TODAY = dt.date(2026, 7, 1)


@pytest.fixture(autouse=True)
def reset_overpass_state(monkeypatch) -> None:
    monkeypatch.setattr(accommodation, "_cache", {})
    monkeypatch.setattr(accommodation, "_unavailable_until", 0.0)
    monkeypatch.setattr(routing, "_slow_until", {})
    monkeypatch.setattr(quiet_roads, "_tiles", {})
    monkeypatch.setattr(named_route, "_graphs", {})
    monkeypatch.setattr(named_route, "_catalog_graphs", {})
    monkeypatch.setattr(geocode_module, "_last_request", 0.0)

    async def no_throttle() -> None:
        pass

    monkeypatch.setattr(geocode_module, "_throttle", no_throttle)


@pytest.fixture
async def ctx():
    settings = get_settings().model_copy(update={"ors_api_key": "test-key"})
    async with httpx.AsyncClient() as http:
        yield SimpleNamespace(
            deps=AgentDeps(settings=settings, http=http, session_factory=SessionLocal, user_name="T", today=TODAY)
        )


@pytest.fixture
def quiet_roads_enabled(ctx) -> None:
    ctx.deps.settings = ctx.deps.settings.model_copy(update={"avoid_main_roads_enabled": True})
    # Ohne Wunsch des Nutzers ignoriert plan_route avoid_main_roads
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Bitte möglichst ohne Hauptstraßen")])]


@respx.mock
async def test_geocode(ctx) -> None:
    geocode_module._cache.clear()
    respx.get(geocode_module.NOMINATIM_URL).respond(
        json=[{"display_name": "Garmisch", "lat": "47.49", "lon": "11.09", "category": "boundary", "type": "x"}]
    )
    result = await geocode(ctx, "Garmisch")
    assert result[0]["lat"] == 47.49


@respx.mock
async def test_geocode_prefers_locality_over_municipality_area(ctx) -> None:
    """Gemeinde ohne Ortspunkt (Flächenmitte im Moor) und gleichnamige Ortschaft darin: die Ortschaft zuerst."""
    geocode_module._cache.clear()
    municipality = {
        "display_name": "Worpswede, Landkreis Osterholz", "name": "Worpswede", "lat": "53.2616751", "lon": "8.9758702",
        "category": "boundary", "type": "administrative", "place_rank": 16,
        "boundingbox": ["53.1844", "53.3420", "8.8510", "9.1210"],
    }  # fmt: skip
    locality = municipality | {
        "lat": "53.2230018", "lon": "8.9283482", "place_rank": 18, "boundingbox": ["53.2000", "53.2400", "8.9000", "8.9600"],
    }  # fmt: skip
    respx.get(geocode_module.NOMINATIM_URL).respond(json=[municipality, locality])
    result = await geocode(ctx, "Worpswede")
    assert [(r["lat"], r["lon"]) for r in result] == [(53.223002, 8.928348), (53.261675, 8.97587)]

    # Ortspunkt statt Ortschaftsgrenze (z. B. Bad Zwischenahn)
    geocode_module._cache.clear()
    respx.get(geocode_module.NOMINATIM_URL).respond(
        json=[municipality, locality | {"category": "place", "type": "town"}]
    )
    assert (await geocode(ctx, "Worpswede"))[0]["lat"] == 53.223002

    # Gleichnamiger Ort außerhalb der Gemeinde (anderswo in Deutschland) ändert die Reihenfolge nicht
    geocode_module._cache.clear()
    elsewhere = locality | {"lat": "50.1", "lon": "10.1"}
    respx.get(geocode_module.NOMINATIM_URL).respond(json=[municipality, elsewhere])
    assert (await geocode(ctx, "Worpswede"))[0]["lat"] == 53.261675


@respx.mock
async def test_geocode_keeps_municipality_near_station(ctx) -> None:
    """Abenteuer 338: Die Fläche des Ortsteils Ilsenburg hat ihren Mittelpunkt 5 km vom Ort entfernt im Wald."""
    geocode_module._cache.clear()
    box = ["51.7903", "51.8877", "10.5762", "10.7566"]
    area = {"display_name": "Ilsenburg", "name": "Ilsenburg", "category": "boundary", "type": "administrative",
            "boundingbox": box}  # fmt: skip
    municipality = area | {"lat": "51.8667349", "lon": "10.6831785", "place_rank": 16}
    district = area | {"lat": "51.8387750", "lon": "10.6289763", "place_rank": 18}
    station = area | {
        "lat": "51.8691916",
        "lon": "10.6830061",
        "place_rank": 30,
        "category": "railway",
        "type": "station",
    }
    respx.get(geocode_module.NOMINATIM_URL).respond(json=[municipality, station, district])
    assert (await geocode(ctx, "Ilsenburg"))[0]["lat"] == 51.866735

    # Liegt die Ortschaft näher am Bahnhof als die Gemeindemitte, rückt sie weiterhin vor
    geocode_module._cache.clear()
    swapped = [municipality | {"place_rank": 18}, station, district | {"place_rank": 16}]
    respx.get(geocode_module.NOMINATIM_URL).respond(json=swapped[::-1])
    assert (await geocode(ctx, "Ilsenburg"))[0]["lat"] == 51.866735


@respx.mock
async def test_geocode_finds_station_without_main_station_name(ctx) -> None:
    """Leer heißt in OpenStreetMap "Leer (Ostfriesland)": "Leer Hbf" findet nichts, "Bahnhof Leer" den Bahnhof."""
    geocode_module._cache.clear()
    station = {"display_name": "Leer (Ostfriesland), Bahnhofsring", "lat": "53.2263", "lon": "7.4597",
               "category": "railway", "type": "station"}  # fmt: skip
    bus_stop = {"display_name": "Bahnhof", "lat": "53.2", "lon": "7.4", "category": "highway", "type": "bus_stop"}

    def nominatim(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[station, bus_stop] if request.url.params["q"] == "Bahnhof Leer" else [])

    route = respx.get(geocode_module.NOMINATIM_URL).mock(side_effect=nominatim)
    result = await geocode(ctx, "Leer Hbf, Leer", "de")
    assert [r["type"] for r in result] == ["railway/station"]  # ohne die Bushaltestelle
    assert [call.request.url.params["q"] for call in route.calls] == ["Leer Hbf, Leer", "Bahnhof Leer"]
    assert route.calls[1].request.url.params["countrycodes"] == "de"

    # Ohne Bahnhof im Ort bleibt es beim Fehler, statt eine Bushaltestelle als Bahnhof auszugeben
    geocode_module._cache.clear()
    respx.get(geocode_module.NOMINATIM_URL).mock(
        side_effect=lambda r: httpx.Response(200, json=[bus_stop] if r.url.params["q"].startswith("Bahnhof") else [])
    )
    assert "error" in await geocode(ctx, "Weener Hbf")


def test_station_fallback_query() -> None:
    assert station_fallback("Leer Hbf") == "Bahnhof Leer"
    assert station_fallback("Leer (Ostfriesland) Hauptbahnhof") == "Bahnhof Leer (Ostfriesland)"
    assert station_fallback("Hbf.") is None
    assert station_fallback("Leer") is None
    assert station_fallback("Hbfstraße 3, Leer") is None  # nur das ganze Wort


@respx.mock
async def test_invalid_json_is_a_tool_error(ctx, monkeypatch) -> None:
    """HTML mit Status 200 (z. B. Wartungsseite): Tool-Fehler statt Abbruch des Planer-Laufs."""
    monkeypatch.setattr(geocode_module, "_cache", {})
    respx.route().respond(html="<html>Wartung</html>")
    results = [
        await geocode(ctx, "Garmisch"),
        await get_weather(ctx, 47.5, 11.1, TODAY),
        await find_accommodation(ctx, 47.5, 11.1, AccommodationType.hut),
        await find_train_connections(ctx, "A", 53.1, 8.2, "B", 52.4, 9.7, TODAY),
    ]
    for result in results:
        assert isinstance(result, dict) and "unlesbare Antwort" in result["error"], result


@respx.mock
async def test_geocode_not_found(ctx) -> None:
    geocode_module._cache.clear()
    respx.get(geocode_module.NOMINATIM_URL).respond(json=[])
    assert "error" in await geocode(ctx, "Nirgendwo-XYZ")


@respx.mock
async def test_route_with_ors(ctx) -> None:
    respx.post(ORS_URL.format(profile="foot-hiking")).respond(
        json={
            "features": [
                {
                    "geometry": {"coordinates": [[11.0, 47.0, 700], [11.1, 47.1, 900]]},
                    "properties": {
                        "summary": {"distance": 21000, "duration": 18000},
                        "ascent": 900,
                        "descent": 400,
                        "segments": [{"distance": 21000, "duration": 18000, "ascent": 900, "descent": 400}],
                    },
                }
            ]
        }
    )
    result = await plan_route(ctx, [Coordinate(lat=47, lon=11), Coordinate(lat=47.1, lon=11.1)], TransportMode.hiking)
    assert result["distance_km"] == 21.0
    assert result["ascent_m"] == 900
    # Gehzeit nach DAV-Formel statt der Router-Dauer (5 h), damit der Agent kein estimate_hiking_time braucht
    assert result["duration_hours"] == result["segments"][0]["duration_hours"] == walking_hours(21, 900, 400)
    assert result["duration_hours"] != 5.0
    # Geometrie landet in den Deps (für die Karte), nicht im LLM-Ergebnis
    assert ctx.deps.routes[result["route_id"]] == [[47.0, 11.0, 700.0], [47.1, 11.1, 900.0]]
    assert "geometry" not in result


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Tageswanderung morgen rund um den Tegernsee ab 9:00Uhr", True),
        ("Radtour rund ums Steinhuder Meer", True),
        ("Ich möchte den Chiemsee umrunden", True),
        ("Umrundung des Ammersees", True),
        ("Wanderung um den Schliersee herum", True),
        ("einmal um die Insel", True),
        ("Start rund um 9 Uhr, Wanderung zum Tegernsee", False),
        ("Wanderung von Gmund nach Tegernsee, gern mit dem Schiff zurück", False),
    ],
)
def test_wants_circumnavigation(text: str, expected: bool) -> None:
    ctx = SimpleNamespace(messages=[ModelRequest(parts=[UserPromptPart(content=text)])])
    assert routing.wants_circumnavigation(ctx) is expected


@respx.mock
async def test_circumnavigation_routes_without_ferries(ctx) -> None:
    """Abenteuer 234: "rund um den Tegernsee" ging per Fähre quer über den See; Fähren sind sonst erlaubt."""
    ors = respx.post(ORS_URL.format(profile="foot-hiking")).respond(json=ORS_OK)
    waypoints = [START, END]
    await plan_route(ctx, waypoints, TransportMode.hiking)
    assert "options" not in json.loads(ors.calls[-1].request.content)

    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Tageswanderung rund um den Tegernsee")])]
    result = await plan_route(ctx, waypoints, TransportMode.hiking)
    assert json.loads(ors.calls[-1].request.content)["options"] == {"avoid_features": ["ferries"]}
    assert "ohne Fähren" in result["note"]

    ors.mock(side_effect=httpx.ReadTimeout("langsam"))
    brouter = respx.get(BROUTER_URL).respond(json=BROUTER_OK)
    await plan_route(ctx, waypoints, TransportMode.hiking)
    assert brouter.calls[-1].request.url.params["profile:allow_ferries"] == "0"


def test_order_around_sorts_loop_waypoints() -> None:
    """Abenteuer 237: Tegernsee → Gmund (Nord) → Rottach-Egern (Süd) → Bad Wiessee (West) → Tegernsee lief im
    Zickzack; im Kreis sortiert geht es über Gmund, Bad Wiessee und Rottach-Egern zurück."""
    tegernsee = Coordinate(lat=47.709919, lon=11.754334)
    gmund, rottach, wiessee = (
        Coordinate(lat=47.750822, lon=11.738955), Coordinate(lat=47.69096, lon=11.770711),
        Coordinate(lat=47.712811, lon=11.725486),
    )  # fmt: skip
    assert routing.order_around([tegernsee, gmund, rottach, wiessee, tegernsee]) == [0, 2, 1]
    # Richtung folgt dem ersten Zwischenort: über Rottach-Egern zuerst im Uhrzeigersinn
    assert routing.order_around([tegernsee, rottach, gmund, wiessee, tegernsee]) == [0, 2, 1]
    assert routing.order_around([tegernsee, gmund, wiessee, rottach, tegernsee]) == [0, 1, 2]
    assert routing.order_around([tegernsee, gmund, tegernsee]) is None  # nur ein Zwischenort
    assert routing.order_around([tegernsee, gmund, rottach, wiessee]) is None  # keine Rundtour


@respx.mock
async def test_circumnavigation_reorders_waypoints(ctx) -> None:
    ors = respx.post(ORS_URL.format(profile="foot-hiking")).respond(json=ORS_OK)
    tegernsee = Coordinate(lat=47.709919, lon=11.754334)
    zigzag = [
        tegernsee, Coordinate(lat=47.750822, lon=11.738955), Coordinate(lat=47.69096, lon=11.770711),
        Coordinate(lat=47.712811, lon=11.725486), tegernsee,
    ]  # fmt: skip
    result = await plan_route(ctx, zigzag, TransportMode.hiking)
    assert "waypoint_order" not in result  # ohne Umrundungswunsch bleibt die Reihenfolge des Modells

    # Ohne Umriss aus Nominatim: Zwischenorte des Modells im Kreis sortiert
    respx.get(geocode_module.NOMINATIM_URL).respond(json=[])
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Wanderung rund um den Tegernsee")])]
    result = await plan_route(ctx, zigzag, TransportMode.hiking)
    assert result["waypoint_order"] == [1, 3, 2] and "Kein Umriss für „Tegernsee“" in result["note"]
    sent = json.loads(ors.calls[-1].request.content)["coordinates"]
    assert [c[0] for c in sent] == [11.754334, 11.738955, 11.725486, 11.770711, 11.754334]


# Quadratischer "See" von etwa 2,2 × 1,5 km (lat 47.00–47.02, lon 11.00–11.02), gegen den Uhrzeigersinn
LAKE_RING = [(47.00, 11.00), (47.00, 11.02), (47.02, 11.02), (47.02, 11.00), (47.00, 11.00)]
LAKE_START = (46.999, 11.01)  # am Südufer


def _inside_lake(point: tuple[float, float]) -> bool:
    return 47.00 < point[0] < 47.02 and 11.00 < point[1] < 11.02


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("Tages-Wanderung ab 8:00 rund um den Tegernsee, Start und Ende ist Tegernsee (Ort)", "Tegernsee"),
        ("Radtour rund ums Steinhuder Meer", "Steinhuder Meer"),
        ("Rund um Fehmarn mit dem Rad", "Fehmarn"),
        ("Ich möchte den Chiemsee umrunden", "Chiemsee"),
        ("Wanderung um den Schliersee herum", "Schliersee"),
        ("Umrundung des Ammersees", "Ammersees"),
        ("rund um 9 Uhr los", None),
    ],
)
def test_circumnavigation_target(text: str, target: str | None) -> None:
    ctx = SimpleNamespace(messages=[ModelRequest(parts=[UserPromptPart(content=text)])])
    assert routing.circumnavigation_target(ctx) == target


def test_plan_around_lake_points_on_land_and_far_stops_dropped() -> None:
    """Abenteuer 239: Kreuth (5 km südlich des Tegernsees) kam als Zwischenort dazu; er fällt weg, die übrigen
    Punkte liegen gleichmäßig knapp neben dem Ufer an Land."""
    lake = around.Outline(name="Testsee", kind="natural/water", ring=LAKE_RING, land_side=1)
    east, far_south = (47.01, 11.0205), (46.96, 11.01)
    planned = around.plan_around(lake, LAKE_START, LAKE_START, [east, far_south], 25)
    assert planned.dropped == [2]
    assert planned.waypoints[0] == planned.waypoints[-1] == LAKE_START
    assert [planned.waypoints[i] for i in planned.stops] == [LAKE_START, east, LAKE_START]
    generated = [p for i, p in enumerate(planned.waypoints) if i not in planned.stops]
    # Kleiner See (7,5 km Umfang): 6 Punkte, die nahe dem Zwischenort im Osten entfallen
    assert len(generated) >= 4 and not any(_inside_lake(p) for p in generated)
    # Richtung nach dem ersten Zwischenort: vom Südufer zuerst nach Osten, dann über Nord und West zurück
    lons = [p[1] for p in planned.waypoints[1 : planned.stops[1]]]
    assert all(lon > 11.01 for lon in lons)
    assert planned.outline_km == pytest.approx(7.5, abs=0.1)

    # Insel: Land liegt innen, Punkte also innerhalb des Umrisses
    island = around.Outline(name="Testinsel", kind="place/island", ring=LAKE_RING, land_side=-1)
    planned = around.plan_around(island, (47.001, 11.01), (47.001, 11.01), [], 25)
    assert all(_inside_lake(p) for p in planned.waypoints[1:-1])


def test_merge_segments() -> None:
    parts = [{"distance": 1000, "duration": 600, "ascent": 10, "descent": 5}] * 4
    assert around.merge_segments(parts, [0, 3, 4]) == [
        {"distance": 3000, "duration": 1800, "ascent": 30, "descent": 15},
        {"distance": 1000, "duration": 600, "ascent": 10, "descent": 5},
    ]


@respx.mock
async def test_circumnavigation_routes_along_outline(ctx) -> None:
    """Abenteuer 239: Start = Ziel und around genügen; Punkte am Umriss statt geratener Orte, natürliche Objekte vor
    der gleichnamigen Stadt."""
    town = {"category": "boundary", "type": "administrative", "display_name": "Teststadt",
            "geojson": {"type": "Polygon", "coordinates": [[[10.99, 46.99], [11.0, 46.99], [11.0, 47.0], [10.99, 46.99]]]}}  # fmt: skip
    lake = {"category": "natural", "type": "water", "display_name": "Testsee",
            "geojson": {"type": "Polygon", "coordinates": [[[lon, lat] for lat, lon in LAKE_RING]]}}  # fmt: skip
    nominatim = respx.get(geocode_module.NOMINATIM_URL).respond(json=[town, lake])

    def ors_echo(request: httpx.Request) -> httpx.Response:
        coordinates = json.loads(request.content)["coordinates"]
        segments = [{"distance": 1000, "duration": 900, "ascent": 5, "descent": 5}] * (len(coordinates) - 1)
        return httpx.Response(200, json={"features": [{
            "geometry": {"coordinates": [[*c, 725.0] for c in coordinates]},
            "properties": {"summary": {"distance": 1000 * len(segments), "duration": 900}, "segments": segments},
        }]})  # fmt: skip

    ors = respx.post(ORS_URL.format(profile="foot-hiking")).mock(side_effect=ors_echo)
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Wanderung morgen am See")])]
    start = Coordinate(lat=LAKE_START[0], lon=LAKE_START[1])
    result = await plan_route(ctx, [start, start], TransportMode.hiking, around="Testsee")
    assert nominatim.calls[0].request.url.params["polygon_geojson"] == "1"
    assert result["around"]["outline"] == "Testsee" and result["around"]["points"] >= 5
    sent = json.loads(ors.calls[-1].request.content)["coordinates"]
    assert len(sent) == result["around"]["points"] + 2
    assert len(result["segments"]) == 1 and result["segments"][0]["distance_km"] == len(sent) - 1


ORS_OK = {
    "features": [
        {
            "geometry": {"coordinates": [[8.2, 53.1, 5], [8.4, 52.9, 20]]},
            "properties": {
                "summary": {"distance": 36000, "duration": 7200},
                "ascent": 40,
                "descent": 25,
                "segments": [],
            },
        }
    ]
}


# Gerade Strecke 53.10 → 52.90 entlang 8.2 mit Zwischenpunkt bei 53.00; Höhe steigt erst, fällt dann
BROUTER_OK = {
    "features": [
        {
            "geometry": {"coordinates": [
                [8.2, 53.10, 10.0], [8.2, 53.05, 40.0], [8.2, 53.00, 60.0], [8.2, 52.95, 30.0], [8.2, 52.90, 15.0],
            ]},
            "properties": {"track-length": "22300", "total-time": "4000"},
        }
    ]
}  # fmt: skip
START, VIA, END = Coordinate(lat=53.1, lon=8.2), Coordinate(lat=53.0, lon=8.2), Coordinate(lat=52.9, lon=8.2)


@respx.mock
async def test_route_falls_back_to_brouter(ctx) -> None:
    respx.post(ORS_URL.format(profile="cycling-regular")).mock(side_effect=httpx.ReadTimeout("langsam"))
    brouter = respx.get(BROUTER_URL).respond(json=BROUTER_OK)
    result = await plan_route(ctx, [START, VIA, END], TransportMode.cycling)

    assert result["estimated"] is False
    assert result["source"] == "BRouter trekking"
    assert brouter.calls[0].request.url.params["lonlats"] == "8.200000,53.100000|8.200000,53.000000|8.200000,52.900000"
    assert result["distance_km"] == 22.3
    assert (result["ascent_m"], result["descent_m"]) == (50, 45)
    # Segmente werden am Zwischenpunkt geteilt, Dauer anteilig nach Strecke
    first, second = result["segments"]
    assert (first["ascent_m"], first["descent_m"], second["ascent_m"], second["descent_m"]) == (50, 0, 0, 45)
    assert first["distance_km"] == second["distance_km"] == 11.1
    assert first["duration_hours"] == second["duration_hours"] == 0.6

    # Das hängende ORS-Profil wird beim nächsten Aufruf übersprungen → nur noch BRouter
    calls_before = respx.calls.call_count
    await plan_route(ctx, [START, END], TransportMode.cycling)
    assert respx.calls.call_count == calls_before + 1


@respx.mock
async def test_route_uses_ors_cycling_electric_when_brouter_fails(ctx) -> None:
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(status_code=503)
    respx.get(BROUTER_URL).respond(status_code=500)
    respx.post(ORS_URL.format(profile="cycling-electric")).respond(json=ORS_OK)
    result = await plan_route(ctx, [START, END], TransportMode.cycling)
    assert result["source"] == "OpenRouteService cycling-electric"
    assert result["distance_km"] == 36.0


@respx.mock
async def test_route_retries_same_profile_after_sporadic_timeout(ctx) -> None:
    route = respx.post(ORS_URL.format(profile="cycling-regular")).mock(
        side_effect=[httpx.ReadTimeout("hängt"), httpx.Response(200, json=ORS_OK)]
    )
    result = await plan_route(ctx, [START, END], TransportMode.cycling)
    assert result["source"] == "OpenRouteService cycling-regular"
    assert route.call_count == 2
    assert json.loads(route.calls[0].request.content)["instructions"] is True  # sonst fehlen die segments
    assert routing._slow_until == {}  # ein einzelner Aussetzer sperrt das Profil nicht


@respx.mock
async def test_route_without_ors_key_uses_brouter(ctx) -> None:
    ctx.deps.settings = ctx.deps.settings.model_copy(update={"ors_api_key": ""})
    respx.get(BROUTER_URL).respond(json=BROUTER_OK)
    result = await plan_route(ctx, [START, END], TransportMode.cycling)
    assert result["source"] == "BRouter trekking"


@respx.mock
async def test_route_estimates_when_all_providers_fail(ctx) -> None:
    respx.post(url__startswith="https://api.heigit.org/openrouteservice/").mock(
        side_effect=httpx.ReadTimeout("langsam")
    )
    respx.get(BROUTER_URL).respond(status_code=503)
    result = await plan_route(ctx, [START, END], TransportMode.cycling)
    assert result["estimated"] is True
    assert "cycling-regular" in result["note"] and "BRouter" in result["note"]
    # Keine Etappenorte auf der Luftlinie verteilen, sondern mit Orten am Weg erneut routen
    assert result["note"].endswith(ESTIMATE_ADVICE)


# Landesstraße ~13 m östlich der BRouter-Route aus BROUTER_OK (straßenbegleitender Radweg)
MAIN_ROAD = {"elements": [{"type": "way", "id": 1, "tags": {"highway": "secondary", "ref": "L 123"},
                           "geometry": [{"lat": 53.11, "lon": 8.2002}, {"lat": 52.89, "lon": 8.2002}]}]}  # fmt: skip
QUIET_DETOUR = {"features": [{
    "geometry": {"coordinates": [[8.2, 53.1, 10.0], [8.25, 53.05, 10.0], [8.25, 52.95, 10.0], [8.2, 52.9, 10.0]]},
    "properties": {"track-length": "24100", "total-time": "4400"},
}]}  # fmt: skip


def brouter_quiet(request: httpx.Request) -> httpx.Response:
    """Ohne Sperrflächen entlang der Landesstraße, mit ihnen über einen Umweg nach Osten."""
    return httpx.Response(200, json=QUIET_DETOUR if "polygons" in request.url.params else BROUTER_OK)


@respx.mock
@pytest.mark.usefixtures("quiet_roads_enabled")
async def test_route_avoids_main_roads(ctx) -> None:
    """Abenteuer 206: Radwege neben Landesstraßen zählen als Hauptstraße; BRouter bekommt sie als Sperrflächen."""
    ors = respx.post(url__startswith="https://api.heigit.org/openrouteservice/").respond(json=ORS_OK)
    overpass = respx.post(url__startswith="https://overpass").respond(json=MAIN_ROAD)
    brouter = respx.get(BROUTER_URL).mock(side_effect=brouter_quiet)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, avoid_main_roads=True)

    assert not ors.called  # Sperrflächen gibt es nur bei BRouter
    assert overpass.call_count == 1
    polygons = brouter.calls[1].request.url.params["polygons"]
    assert polygons.endswith(f",{quiet_roads.PENALTY_WEIGHT}")
    assert result["source"].startswith("BRouter trekking abseits von Hauptstraßen")
    assert result["distance_km"] == 24.1
    main_roads = result["main_roads"]
    assert main_roads["before_km"] == pytest.approx(22.2, abs=0.2)
    assert main_roads["along_main_roads_km"] == 0
    assert main_roads["detour_km"] == pytest.approx(1.9, abs=0.3)
    assert main_roads["variants"][0]["along_main_roads_km"] == main_roads["before_km"]
    assert "ändert nichts" in result["note"]
    # Nach dem Umweg nichts mehr zu meiden → keine weitere Runde
    assert brouter.call_count == 2


@respx.mock
@pytest.mark.usefixtures("quiet_roads_enabled")
async def test_main_roads_reported_when_unavoidable(ctx) -> None:
    """Weicht BRouter nicht aus, bleibt die Route und der Plan nennt die km an der Landesstraße."""
    respx.post(url__startswith="https://overpass").respond(json=MAIN_ROAD)
    respx.get(BROUTER_URL).respond(json=BROUTER_OK)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, avoid_main_roads=True)
    assert result["main_roads"]["along_main_roads_km"] == pytest.approx(22.2, abs=0.2)
    assert result["main_roads"]["sections"] == [{"road": "L 123", "km": pytest.approx(22.2, abs=0.2)}]


@respx.mock
@pytest.mark.usefixtures("quiet_roads_enabled")
@pytest.mark.parametrize("answer", [{"status_code": 504}, {"html": "<html>Überlastet</html>"}])
async def test_avoid_main_roads_without_overpass_says_so(ctx, answer) -> None:
    respx.post(url__startswith="https://overpass").respond(**answer)
    respx.get(BROUTER_URL).respond(json=BROUTER_OK)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, avoid_main_roads=True)
    assert "main_roads" not in result
    assert result["source"] == "BRouter trekking"
    assert "Hauptstraßen nicht prüfbar" in result["note"]


@respx.mock
@pytest.mark.usefixtures("quiet_roads_enabled")
async def test_avoid_main_roads_not_for_car(ctx) -> None:
    respx.post(ORS_URL.format(profile="driving-car")).respond(json=ORS_OK)
    result = await plan_route(ctx, [START, END], TransportMode.car, avoid_main_roads=True)
    assert "main_roads" not in result and "nur für Rad" in result["note"]


@respx.mock
async def test_avoid_main_roads_switched_off(ctx) -> None:
    """Abgeschaltet (Overpass unzuverlässig): normal mit ORS geroutet, ohne Overpass, mit ehrlichem Hinweis."""
    # Unabhängig von einer lokalen .env mit AVOID_MAIN_ROADS_ENABLED=true
    ctx.deps.settings = ctx.deps.settings.model_copy(update={"avoid_main_roads_enabled": False})
    overpass = respx.post(url__startswith="https://overpass").respond(json=MAIN_ROAD)
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(json=ORS_OK)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, avoid_main_roads=True)
    assert not overpass.called and "main_roads" not in result
    assert result["source"].startswith("OpenRouteService")
    assert "derzeit abgeschaltet" in result["note"]


@respx.mock
@pytest.mark.usefixtures("quiet_roads_enabled")
async def test_avoid_main_roads_ignored_without_wish(ctx) -> None:
    """Abenteuer 237: ungefragt gesetzt, die Ausweichroute um den Tegernsee ging 38 km über die Berge."""
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Tageswanderung rund um den Tegernsee")])]
    overpass = respx.post(url__startswith="https://overpass").respond(json=MAIN_ROAD)
    respx.post(ORS_URL.format(profile="foot-hiking")).respond(json=ORS_OK)
    result = await plan_route(ctx, [START, END], TransportMode.hiking, avoid_main_roads=True)
    assert not overpass.called and "main_roads" not in result
    assert result["source"].startswith("OpenRouteService")
    assert "avoid_main_roads ignoriert" in result["note"]


def ors_track(*points: tuple[float, float], km: float) -> dict[str, Any]:
    feature = ORS_OK["features"][0]
    summary = {"distance": km * 1000, "duration": km * 200}
    return {"features": [{
        "geometry": {"coordinates": [[lon, lat, 5] for lat, lon in points]},
        "properties": feature["properties"] | {"summary": summary},
    }]}  # fmt: skip


@respx.mock
async def test_round_trip_back_on_same_way_is_reported(ctx) -> None:
    """Abenteuer 210: Rundtour über zwei Orte hintereinander auf einer Linie → Rückweg über dieselbe Strecke."""
    there_and_back = ors_track((53.1, 8.2), (53.0, 8.2), (52.9, 8.2), (53.1, 8.2), km=44)
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(json=there_and_back)
    result = await plan_route(ctx, [START, VIA, END, START], TransportMode.cycling)
    assert result["round_trip"]["doubled_pct"] > 90
    assert "Schleife" in result["note"] and "route_name" not in result["note"]


def test_loop_note_explains_route_name_for_both_ways() -> None:
    """Abenteuer 227: Mit route_name folgt auch der Rückweg dem Fernweg."""
    assert loop_note(5, 59) is None
    note = loop_note(50, 59, "Hunteradweg")
    assert note and "„Hunteradweg“ gilt für alle Teilstücke" in note and "zwei Aufrufen" in note


@respx.mock
async def test_round_trip_loop_passes(ctx) -> None:
    loop = ors_track((53.1, 8.2), (53.0, 8.2), (53.0, 8.4), (53.1, 8.4), (53.1, 8.2), km=58)
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(json=loop)
    result = await plan_route(ctx, [START, VIA, Coordinate(lat=53.1, lon=8.4), START], TransportMode.cycling)
    assert result["round_trip"]["doubled_km"] < 0.5  # nur der Treffpunkt von Start und Ziel
    assert "note" not in result


def test_elevation_gain_ignores_noise() -> None:
    noisy = [[0, 0, e] for e in (100, 104, 99, 103, 100, 130, 126, 131, 100)]
    # Rauschen um 100 m und die Delle 130 → 126 zählen nicht, der Gipfel bei 131 m schon
    assert elevation_gain(noisy) == (31.0, 31.0)


async def test_route_estimate_for_canoe(ctx) -> None:
    result = await plan_route(
        ctx, [Coordinate(lat=53.0, lon=13.0), Coordinate(lat=53.1, lon=13.0)], TransportMode.canoe
    )
    assert result["estimated"] is True
    assert result["distance_km"] > 11


# Fernweg als Bogen nach Norden: zwei Wege mit ~45 m Lücke zwischen 8.30 und der Fortsetzung
COAST_START, COAST_VIA, COAST_END = (
    Coordinate(lat=53.10, lon=8.20),
    Coordinate(lat=53.15, lon=8.30),
    Coordinate(lat=53.10, lon=8.40),
)
COAST_RELATIONS = {
    "elements": [
        {"type": "relation", "id": 1, "tags": {"name": "D2 Testküsten-Radweg - Abschnitt Nord", "network": "ncn"}},
        {"type": "relation", "id": 2, "tags": {"name": "Nord-Testküsten-Weg", "network": "rcn"}},
        {"type": "relation", "id": 3, "tags": {"name": "Moortour", "network": "lcn"}},
    ]
}
COAST_WAYS = {"elements": [
    {"type": "way", "id": 10, "nodes": [1, 2, 3],
     "geometry": [{"lat": 53.10, "lon": 8.20}, {"lat": 53.15, "lon": 8.25}, {"lat": 53.15, "lon": 8.30}]},
    {"type": "way", "id": 11, "nodes": [4, 5, 6],
     "geometry": [{"lat": 53.1504, "lon": 8.30}, {"lat": 53.15, "lon": 8.35}, {"lat": 53.10, "lon": 8.40}]},
]}  # fmt: skip


def overpass_coast(request: httpx.Request) -> httpx.Response:
    query = request.content.decode()
    return httpx.Response(200, json=COAST_RELATIONS if "rel%28bw%29" in query else COAST_WAYS)


WAYMARKED_CYCLING = named_route.WAYMARKED_URLS[TransportMode.cycling][0]


def waymarked_down() -> respx.Route:
    """Waymarked Trails nicht erreichbar → Overpass als Ersatz."""
    return respx.get(url__startswith=WAYMARKED_CYCLING).respond(status_code=503)


def waymarked_way(way: dict[str, Any]) -> dict[str, Any]:
    """Weg wie in `details/relation/{id}`: Web-Mercator-Koordinaten, keine Knoten-IDs."""
    coords = [list(named_route.to_mercator(p["lat"], p["lon"])) for p in way["geometry"]]
    return {
        "route_type": "base",
        "id": way["id"],
        "tags": {},
        "geometry": {"type": "LineString", "coordinates": coords},
    }


def waymarked_coast(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/list/by_area"):
        return httpx.Response(200, json={"results": [
            {"type": "relation", "id": 3, "name": "Moortour", "group": "LOC"},
            {"type": "relation", "id": 1, "ref": "D2", "name": "D2 Testküsten-Radweg - Abschnitt Nord", "group": "NAT"},
            {"type": "relation", "id": 2, "name": "Nord-Testküsten-Weg", "group": "REG"},
        ]})  # fmt: skip
    assert request.url.path.endswith("/details/relation/1")
    first, second = (waymarked_way(w) for w in COAST_WAYS["elements"])
    # Superroute mit Abschnitten; ein Weg zusätzlich als Anhang (Variante) → nur einmal im Graphen
    return httpx.Response(200, json={"route": {"route_type": "route", "main": [
        {"route_type": "linear", "ways": [first]}, {"route_type": "linear", "ways": [second]},
    ], "appendices": [{"route_type": "appendix", "ways": [second]}]}})  # fmt: skip


def brouter_echo(request: httpx.Request) -> httpx.Response:
    """BRouter-Antwort mit geraden Linien zwischen den übergebenen Punkten."""
    points = [[float(v) for v in p.split(",")] for p in request.url.params["lonlats"].split("|")]
    meters = sum(haversine_km(a[1], a[0], b[1], b[0]) for a, b in itertools.pairwise(points)) * 1000
    return httpx.Response(200, json={"features": [{
        "geometry": {"coordinates": [[lon, lat, 10.0] for lon, lat in points]},
        "properties": {"track-length": str(meters), "total-time": str(meters / 5)},
    }]})  # fmt: skip


def test_named_route_matching() -> None:
    assert named_route.matches("Ostseeküsten-Radweg", {"name": "D2 Ostseeküsten-Radweg - Abschnitt SH-Ost"})
    assert named_route.matches("ostseekuesten radweg", {"name": "EV10 Ostseeküsten-Radweg"})
    assert named_route.matches("EV10", {"name": "EuroVelo", "ref": "EV10"})
    # Kein beliebiger Teilstring: "Ostseeradweg" ist nicht der Nord-Ostsee-Radweg
    assert not named_route.matches("Ostseeradweg", {"name": "Nord-Ostsee-Radweg"})


@respx.mock
async def test_route_follows_named_route_from_waymarked_trails(ctx) -> None:
    waymarked = respx.get(url__startswith=WAYMARKED_CYCLING).mock(side_effect=waymarked_coast)
    overpass = respx.post(url__startswith="https://overpass").respond(status_code=504)
    brouter = respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    result = await plan_route(ctx, [COAST_START, COAST_VIA, COAST_END], TransportMode.cycling, "Testküsten-Radweg")

    assert overpass.call_count == 0
    assert waymarked.call_count == 4  # Gebietssuche je Wegpunkt, Verlauf der passenden Relation
    assert "8.250000,53.150000" in brouter.calls.last.request.url.params["lonlats"]  # Bogen nach Norden
    assert result["named_route"]["routes"] == ["D2 Testküsten-Radweg"]
    assert result["named_route"]["source"] == "waymarked"  # für die Datenquellen des Plans
    assert result["named_route"]["off_route_legs"] == []
    assert result["named_route"]["on_route_km"] == pytest.approx(19.8, abs=0.5)

    # Weitere Aufrufe derselben Tour nutzen den gespeicherten Graphen
    await plan_route(ctx, [COAST_START, COAST_END], TransportMode.cycling, "Testküsten-Radweg")
    assert waymarked.call_count == 4


@respx.mock
async def test_named_route_unknown_name_lists_routes_from_waymarked_trails(ctx) -> None:
    respx.get(url__startswith=WAYMARKED_CYCLING).mock(side_effect=waymarked_coast)
    result = await plan_route(ctx, [COAST_START, COAST_END], TransportMode.cycling, "Küstenradweg")
    assert "„D2 Testküsten-Radweg“, „Nord-Testküsten-Weg“, „Moortour“" in result["error"]


def test_waymarked_trails_coordinates() -> None:
    lat, lon = named_route.from_mercator(*named_route.to_mercator(56.751, 8.418))
    assert (lat, lon) == (56.751, 8.418)
    assert named_route.spread([(float(i), 0.0) for i in range(11)], 3) == [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]


@respx.mock
async def test_route_follows_named_route(ctx) -> None:
    """Overpass als Ersatz, wenn Waymarked Trails nicht erreichbar ist."""
    waymarked_down()
    overpass = respx.post(get_settings().overpass_url_list[0]).mock(side_effect=overpass_coast)
    brouter = respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    result = await plan_route(ctx, [COAST_START, COAST_VIA, COAST_END], TransportMode.cycling, "Testküsten-Radweg")

    assert overpass.call_count == 2  # Relationen nahe den Wegpunkten, dann deren Wege
    assert "rel(id:1)" in httpx.QueryParams(overpass.calls[1].request.content.decode())["data"]
    # BRouter zuerst (viele Teilanfragen); der Bogen nach Norden kommt als Stützpunkt mit
    assert "8.250000,53.150000" in brouter.calls.last.request.url.params["lonlats"]
    assert result["source"].startswith("BRouter trekking entlang D2 Testküsten-Radweg")
    assert "OpenStreetMap" in result["source"]
    assert result["named_route"]["routes"] == ["D2 Testküsten-Radweg"]
    assert result["named_route"]["source"] == "overpass"
    assert result["named_route"]["off_route_legs"] == []
    # Lücke zwischen den Wegen überbrückt: beide Teilstücke liegen auf dem Fernweg
    assert result["named_route"]["on_route_km"] == pytest.approx(19.8, abs=0.5)
    assert len(result["segments"]) == 2
    assert result["distance_km"] == pytest.approx(19.8, abs=0.5)

    # Weitere Aufrufe derselben Tour nutzen den gespeicherten Graphen
    await plan_route(ctx, [COAST_START, COAST_END], TransportMode.cycling, "Testküsten-Radweg")
    assert overpass.call_count == 2


async def add_test_route() -> None:
    """Katalogeintrag "Testweg" als leichter Bogen nach Osten zwischen START und END."""
    async with SessionLocal() as session:
        session.add(LongDistanceRoute(
            name="Testweg", aliases=["Testradweg", "T1"], route_type="bicycle", relation_ids=[99],
            course="Nordheim – Südheim",
            ways=[[[1, 2, 3], [[53.10, 8.20], [53.00, 8.25], [52.90, 8.20]]]], length_km=23.2,
        ))  # fmt: skip
        await session.commit()


def test_catalog_matching() -> None:
    names = ["Ostseeküsten-Radweg", "Ostseeradweg", "D2", "EV10"]
    assert named_route.catalog_matches("Ostseeradweg", names)
    assert named_route.catalog_matches("EV10 Ostseeküsten-Radweg", names)  # Kürzel davor
    assert named_route.catalog_matches("Ostseeküsten", names)  # Namensanfang
    assert not named_route.catalog_matches("D", names)
    assert not named_route.catalog_matches("D1", ["Elberadweg", "D10"])  # Kürzel nur exakt


@respx.mock
async def test_named_route_from_catalog_without_overpass(ctx) -> None:
    await add_test_route()
    overpass = respx.post(url__startswith="https://overpass").respond(status_code=503)
    brouter = respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, "Testradweg")

    assert overpass.call_count == 0
    assert "8.250000,53.000000" in brouter.calls[0].request.url.params["lonlats"]
    assert result["named_route"] == {
        "routes": ["Testweg"], "source": "catalog", "on_route_km": 23.2, "off_route_legs": [],
        "checkpoints": [{"km": 12, "lat": 53.0, "lon": 8.25}],  # Stützpunkt der Echo-Geometrie
    }  # fmt: skip
    assert result["source"] == "BRouter trekking entlang Testweg (Verlauf: © OpenStreetMap-Mitwirkende)"
    # Wandern sucht nur Wanderwege im Katalog → live über Waymarked Trails bzw. Overpass (hier nicht erreichbar)
    respx.post(url__startswith="https://api.heigit.org/openrouteservice/").respond(status_code=503)
    respx.get(url__startswith=named_route.WAYMARKED_URLS[TransportMode.hiking][0]).respond(status_code=503)
    result = await plan_route(ctx, [START, END], TransportMode.hiking, "Testradweg")
    assert "named_route" not in result and overpass.call_count > 0


@respx.mock
async def test_catalog_route_far_away_is_searched_live_by_its_other_names(ctx) -> None:
    """Abenteuer 216/217: "Ostsee-Radweg" Malmö → Kalmar traf den Katalogeintrag in Deutschland und Polen; in Schweden
    heißt derselbe Fernweg EuroVelo 10. Hier: "Testradweg" (Katalog bei Oldenburg) weit im Norden als "T1"."""
    await add_test_route()
    north = [(55.0, 10.0), (55.0, 10.1), (55.0, 10.2)]

    def waymarked(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/list/by_area"):
            return httpx.Response(200, json={"results": [
                {"type": "relation", "id": 7, "ref": "T1", "name": "T1 Nordroute - Abschnitt 3", "group": "INT"},
            ]})  # fmt: skip
        way = {"id": 70, "geometry": [{"lat": lat, "lon": lon} for lat, lon in north]}
        return httpx.Response(200, json={"route": {"route_type": "linear", "ways": [waymarked_way(way)]}})

    respx.get(url__startswith=WAYMARKED_CYCLING).mock(side_effect=waymarked)
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    start, end = (Coordinate(lat=lat, lon=lon) for lat, lon in (north[0], north[-1]))
    result = await plan_route(ctx, [start, end], TransportMode.cycling, "Testradweg")
    assert result["named_route"]["routes"] == ["T1 Nordroute"]
    assert result["named_route"]["source"] == "waymarked" and result["named_route"]["off_route_legs"] == []


def test_gap_in_named_route_is_bridged() -> None:
    """EuroVelo 10 ist in OpenStreetMap zwischen Karlshamn und Ronneby unterbrochen (36 km): Die Lücke wird frei
    geroutet, statt das ganze Teilstück abseits des Fernwegs zu berechnen. Zu große Lücken bleiben abseits."""
    west = [(56.2, 14.0 + i * 0.1) for i in range(9)]  # bis 14.8° O
    east = [(56.2, 15.3 + i * 0.1) for i in range(9)]  # ab 15.3° O, ~31 km Lücke
    graph = named_route.build_graph(["EuroVelo 10"], [(list(range(1, 10)), west), (list(range(11, 20)), east)])
    route_guide = named_route.guide(graph, [west[0], east[-1]])
    assert route_guide.off_route_legs == [] and route_guide.gap_legs == ["Teilstück 1: 31 km"]
    assert route_guide.on_route_km == pytest.approx(99, abs=1)  # ohne die Lücke
    assert west[-1] in route_guide.waypoints and east[0] in route_guide.waypoints

    far_east = [(56.2, 15.6 + i * 0.1) for i in range(9)]  # ~50 km Lücke
    graph = named_route.build_graph(["EuroVelo 10"], [(list(range(1, 10)), west), (list(range(11, 20)), far_east)])
    assert named_route.guide(graph, [west[0], far_east[-1]]).off_route_legs == [1]


def test_route_ends_are_ordered_and_plausible() -> None:
    """Endpunkte aus der Katalogdatei: Quelle vor Mündung, nur wo der Katalog den ganzen Verlauf enthält."""
    ends = named_route.route_ends("Neckartal-Radweg")
    assert ends and "Neckarquelle" in ends[0].name and ends[0].lat < ends[1].lat
    assert named_route.route_ends("Elberadweg") is None  # Quelle in Tschechien fehlt im Katalog
    assert named_route.route_ends("Testweg") is None


@pytest.fixture
def testweg_ends(monkeypatch) -> None:
    ends = (named_route.RouteEnd("Testquelle", 53.10, 8.20), named_route.RouteEnd("Testmündung", 52.90, 8.20))
    for module in (named_route, routing):
        monkeypatch.setattr(module, "route_ends", lambda name: ends if name == "Testweg" else None)


@respx.mock
async def test_waypoints_off_the_named_route_are_rejected_with_its_ends(ctx, testweg_ends) -> None:
    """Abenteuer 284: geratener Start weitab vom Neckar → Fehler mit den Endpunkten statt einer Route abseits."""
    await add_test_route()
    brouter = respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    guessed = Coordinate(lat=53.10, lon=9.20)  # ~65 km östlich
    result = await plan_route(ctx, [guessed, END], TransportMode.cycling, "Testweg")
    assert "route_id" not in result and ctx.deps.routes == {} and brouter.call_count == 0
    assert "Wegpunkt 1 liegt 64 km entfernt" in result["error"]
    assert "Testquelle (lat 53.1, lon 8.2) bis Testmündung (lat 52.9, lon 8.2)" in result["error"]


@respx.mock
async def test_whole_route_starts_and_ends_at_its_ends(ctx, testweg_ends) -> None:
    await add_test_route()
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Testweg von der Quelle bis zur Mündung")])]
    middle = Coordinate(lat=52.94, lon=8.22)
    result = await plan_route(ctx, [middle, END], TransportMode.cycling, "Testweg")
    assert "ganzen Fernweg" in result["error"] and "Testquelle" in result["error"]
    # Der Hinweis kommt nur einmal; mit den Endpunkten (auch in Gegenrichtung) gäbe es ihn nicht
    assert "route_id" in await plan_route(ctx, [middle, END], TransportMode.cycling, "Testweg")
    ctx.deps.route_ends_hinted, ctx.deps.named_route = False, None
    assert "route_id" in await plan_route(ctx, [END, START], TransportMode.cycling, "Testweg")


@pytest.mark.parametrize(
    ("message", "whole"),
    [
        ("Neckarradweg von der Quelle bis zur Mündung", True),
        ("von der Neckarquelle zur Neckarmündung radeln", True),
        ("den gesamten Weser-Radweg fahren", True),
        ("Auf dem Weser-Radweg von Hameln nach Bremen", False),
        ("Berechne die ganze Route neu", False),
    ],
)
def test_wants_whole_route(message: str, whole: bool) -> None:
    ctx = SimpleNamespace(messages=[ModelRequest(parts=[UserPromptPart(content=message)])])
    assert routing.wants_whole_route(ctx) is whole


@respx.mock
async def test_route_without_name_after_named_route_gets_hint(ctx) -> None:
    await add_test_route()
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    respx.post(url__startswith="https://api.heigit.org/openrouteservice/").respond(status_code=503)
    # klein geschrieben: plan_route erkennt den Namen nicht und kann ihn nicht selbst ergänzen
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Auf dem testradweg")])]
    await plan_route(ctx, [START, END], TransportMode.cycling, "Testweg")
    stage = Coordinate(lat=53.0, lon=8.2)
    result = await plan_route(ctx, [START, stage, END], TransportMode.cycling)
    assert 'route_name "Testweg" erneut' in result["note"]


async def test_route_calls_are_limited(ctx) -> None:
    ctx.deps.route_calls = routing.MAX_ROUTE_CALLS
    result = await plan_route(ctx, [START, END], TransportMode.cycling)
    assert "keine weitere berechnet" in result["error"]


@respx.mock
async def test_repeated_accommodation_search_is_answered_from_the_run(ctx) -> None:
    geocode_module._cache.clear()
    search = respx.get(geocode_module.NOMINATIM_URL).respond(json=[])
    first = await find_accommodation(ctx, 49.668, 9.16, AccommodationType.camping)
    again = await find_accommodation(ctx, 49.66803, 9.15965, AccommodationType.camping)  # gerundete Koordinaten
    assert search.call_count == 1 and again["results"] == first["results"]
    assert "schon gesucht" in again["hint"] and "hint" not in first
    await find_accommodation(ctx, 49.7, 9.16, AccommodationType.camping)  # 3,5 km weiter
    assert search.call_count == 2


@respx.mock
async def test_unroutable_section_of_named_route_is_routed_freely(ctx) -> None:
    """Erreicht kein Router einen Stützpunkt (Radweg über den Abschlussdeich), wird nur dieser Abschnitt zwischen
    Anfang und Ende geroutet, statt die ganze Route ohne Fernweg zu berechnen."""
    await add_test_route()
    respx.post(url__startswith="https://api.heigit.org/openrouteservice/").respond(status_code=404)

    def brouter(request: httpx.Request) -> httpx.Response:
        if "8.250000,53.000000" in request.url.params["lonlats"]:  # Stützpunkt auf dem Fernweg nicht erreichbar
            return httpx.Response(400, text="target island detected for section 0")
        return brouter_echo(request)

    respx.get(BROUTER_URL).mock(side_effect=brouter)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, "Testweg")
    # Der frei geroutete Abschnitt zählt nicht als Fernweg; der Hinweis nennt die Abweichung in km
    assert result["estimated"] is False and result["named_route"]["on_route_km"] == 0
    assert result["named_route"]["blocked_sections"] == [{
        "from": {"lat": 53.1, "lon": 8.2}, "to": {"lat": 52.9, "lon": 8.2}, "off_route_km": 22.2, "named_route_km": 23.2,
        "via": [[53.0, 8.25]],
    }]  # fmt: skip
    assert "Behaupte nicht, sie führe dort über den Fernweg" in result["note"]


@respx.mock
async def test_named_route_unknown_name_lists_routes_nearby(ctx) -> None:
    waymarked_down()
    respx.post(get_settings().overpass_url_list[0]).mock(side_effect=overpass_coast)
    result = await plan_route(ctx, [COAST_START, COAST_END], TransportMode.cycling, "Küstenradweg")
    # Fernwege zuerst, Abschnittsangaben gekürzt
    assert "„D2 Testküsten-Radweg“, „Nord-Testküsten-Weg“, „Moortour“" in result["error"]


@respx.mock
async def test_named_route_far_waypoint_is_routed_normally(ctx) -> None:
    respx.get(url__startswith=WAYMARKED_CYCLING).mock(side_effect=waymarked_coast)
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    inland = Coordinate(lat=52.90, lon=8.40)  # ~22 km vom Fernweg
    result = await plan_route(ctx, [COAST_START, COAST_END, inland], TransportMode.cycling, "Testküsten-Radweg")
    assert result["named_route"]["off_route_legs"] == [2]
    assert "Teilstück(e) 2 folgen nicht dem Fernweg (Teilstück 2: Wegpunkt 3 weiter als 15 km" in result["note"]


def test_named_route_connects_start_and_end_in_hinterland() -> None:
    """Start und Ziel einige km abseits (z. B. Tønder, Hurup): Anbindung zum Fernweg, dazwischen dem Fernweg folgen."""
    bow = [(53.10, 8.20), (53.20, 8.20), (53.20, 8.30), (53.10, 8.30)]
    graph = named_route.build_graph(["Bucht-Radweg"], [([1, 2, 3, 4], bow)])
    start, end = (53.03, 8.20), (53.03, 8.30)  # je ~8 km südlich der Enden
    route_guide = named_route.guide(graph, [start, end])
    assert route_guide.off_route_legs == [] and route_guide.on_route_km == pytest.approx(28.9, abs=0.5)
    assert route_guide.waypoints[:2] == [start, bow[0]] and route_guide.waypoints[-2:] == [bow[-1], end]


def test_long_leg_follows_named_route_that_ends_before_the_goal() -> None:
    """Fernweg endet ~21 km vor dem Ziel (Camino del Norte vor Santiago): Bei einem langen Teilstück trotzdem dem
    Fernweg folgen und nur das Ende normal anbinden; bei einer kurzen Etappe bleibt es bei MAX_SNAP_KM."""
    line = [(43.0, -2.0 - i * 0.1) for i in range(60)]  # ~480 km nach Westen
    graph = named_route.build_graph(["Küstenweg"], [(list(range(1, 61)), line)])
    goal = (43.0, -7.9 - 0.26)  # ~21 km westlich des Endes (-7.9)
    route_guide = named_route.guide(graph, [line[0], goal])
    assert route_guide.off_route_legs == [] and route_guide.on_route_km == pytest.approx(480, abs=10)
    assert route_guide.long_connections == ["Wegpunkt 2 (21 km)"]
    assert route_guide.waypoints[-2:] == [line[-1], goal]
    short = named_route.guide(graph, [line[-3], goal])  # ~37 km Luftlinie, Ziel ~21 km vom Fernweg
    assert short.off_route_legs == [1] and "weiter als 15 km" in short.off_route_reasons[0]


def test_leg_follows_named_route_as_far_as_it_goes() -> None:
    """Fernweg endet weit vor dem Ziel (Katalog-D6 endet in Passau, Ziel Wien): bis zu seinem Ende folgen, dann direkt
    anbinden, statt das ganze Teilstück abseits zu routen. Trägt der Fernweg kaum zur Strecke bei, bleibt es abseits."""
    line = [(48.0, 8.5 + i * 0.1) for i in range(51)]  # ~370 km nach Osten bis 13.5° O
    graph = named_route.build_graph(["Donauweg"], [(list(range(1, 52)), line)])
    goal = (48.2, 16.4)  # ~215 km hinter dem Ende
    route_guide = named_route.guide(graph, [line[0], goal])
    assert route_guide.off_route_legs == [] and route_guide.on_route_km == pytest.approx(372, abs=1)
    assert route_guide.partial_legs == [
        "Teilstück 1: 372 km auf dem Fernweg, dann direkt angebunden (Wegpunkt 2 216 km entfernt)"
    ]
    assert route_guide.waypoints[-2:] == [line[-1], goal]
    sideways = named_route.guide(graph, [line[-5], (49.5, 13.1)])  # ~170 km nach Norden, Fernweg nur ~30 km Teil
    assert sideways.off_route_legs == [1] and sideways.partial_legs == []
    # Kurze Etappe im Hinterland, beide Enden 40-70 km vom Fernweg: kein Umweg über den Fernweg
    inland = named_route.guide(graph, [(48.4, 9.0), (48.6, 9.6)])  # ~50 km Luftlinie
    assert inland.off_route_legs == [1] and inland.partial_legs == []


def test_partial_leg_bridges_gaps_in_named_route() -> None:
    """Abenteuer 255: Die Rhein-Route (D8) hat kleine Lücken und endet ~130 km vor Hoek van Holland. Das Teilstück
    folgt ihr über die Lücken bis zum Ende, statt komplett abseits geroutet zu werden."""
    west = [(48.0, 8.5 + i * 0.1) for i in range(26)]  # bis 11.0° O
    east = [(48.0, 11.02 + i * 0.1) for i in range(25)]  # ~1,5 km Lücke, bis 13.42° O
    graph = named_route.build_graph(["Donauweg"], [(list(range(1, 27)), west), (list(range(31, 56)), east)])
    route_guide = named_route.guide(graph, [west[0], (48.2, 16.4)])
    assert route_guide.off_route_legs == [] and route_guide.on_route_km == pytest.approx(365, abs=3)
    assert route_guide.gap_legs == ["Teilstück 1: 1 km"] and route_guide.partial_legs


def test_named_route_follows_long_coastal_bow() -> None:
    """Küstenwege um Buchten sind ein Mehrfaches der Luftlinie lang; genau diesem Verlauf soll die Route folgen."""
    bow = [(53.10, 8.20), (53.20, 8.20), (53.20, 8.30), (53.10, 8.30)]  # ~29 km bei ~7 km Luftlinie
    graph = named_route.build_graph(["Bucht-Radweg"], [([1, 2, 3, 4], bow)])
    route_guide = named_route.guide(graph, [bow[0], bow[-1]])
    assert route_guide.off_route_legs == [] and route_guide.on_route_km == pytest.approx(28.9, abs=0.5)
    assert (53.20, 8.30) in route_guide.waypoints


def test_detour_between_named_places_is_routed_directly() -> None:
    """Dangast → Wilhelmshaven "entlang des Jadebusens": Der Fernweg biegt landeinwärts ab (33,6 statt 16,8 km). Zwischen
    genannten Zwischenorten wird so ein Teilstück direkt geroutet; nur mit Start und Ziel bleibt der lange Fernweg."""
    line = [(53.10, 8.10), (53.10, 8.20), (53.20, 8.20), (53.20, 8.30), (53.10, 8.30)]  # erst Osten, dann Bogen
    graph = named_route.build_graph(["Bucht-Radweg"], [([1, 2, 3, 4, 5], line)])
    places = [line[0], line[1], line[-1]]
    straight = [named_route.haversine_km(*a, *b) for a, b in itertools.pairwise(places)]  # je ~6,7 km
    route_guide = named_route.guide(graph, places, straight)
    assert route_guide.detour_legs == ["Teilstück 2: 29 km über den Fernweg, 7 km direkt"]
    assert route_guide.off_route_legs == [] and route_guide.on_route_km == pytest.approx(6.7, abs=0.2)
    assert (53.20, 8.30) not in route_guide.waypoints and route_guide.waypoints[-2:] == [line[1], line[-1]]
    # Ohne direkte Längen oder ohne Zwischenorte folgt die Route dem Bogen
    assert (53.20, 8.30) in named_route.guide(graph, places).waypoints
    assert (53.20, 8.30) in named_route.guide(graph, [line[1], line[-1]], straight[1:]).waypoints


@respx.mock
async def test_plan_route_compares_named_route_with_direct_route(ctx) -> None:
    """Mit Zwischenorten berechnet plan_route zuerst die direkte Route und meldet Umwege über den Fernweg."""
    respx.get(url__startswith=WAYMARKED_CYCLING).mock(side_effect=waymarked_coast)
    brouter = respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    back = Coordinate(lat=53.10, lon=8.30)  # vom Ende zurück zur Mitte: über den Fernweg-Bogen ~15 km statt ~7 km
    result = await plan_route(ctx, [COAST_START, COAST_END, back], TransportMode.cycling, "Testküsten-Radweg")
    assert result["named_route"]["detour_legs"] == ["Teilstück 2: 15 km über den Fernweg, 7 km direkt"]
    assert "Direkt geroutet, weil der Fernweg dort ein Umweg wäre" in result["note"]
    assert brouter.call_count == 2  # direkte Route, dann entlang des Fernwegs

    # Nennt der Nutzer den Fernweg, folgt die Route ihm auch auf dem Bogen (Emden → Wilhelmshaven "auf dem
    # Nordseeradweg" mit Etappenorten aus den checkpoints)
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Von Emden auf dem Nordseeradweg nach Wilhelmshaven")])]
    brouter.reset()
    ctx.deps.computed_routes.clear()  # neuer Lauf
    result = await plan_route(ctx, [COAST_START, COAST_END, back], TransportMode.cycling, "Testküsten-Radweg")
    assert "detour_legs" not in result["named_route"] and brouter.call_count == 1
    assert routing.user_named_route(SimpleNamespace(messages=[
        ModelRequest(parts=[UserPromptPart(content="über Vareler Hafen entlang des Jadebusens nach Dangast")]),
    ])) is False  # fmt: skip


def test_merged_named_routes_switch_where_they_meet() -> None:
    """Erst Fluss-Radweg nach Osten, dann Küsten-Radweg nach Norden: Der Pfad wechselt am Treffpunkt, auch ohne
    gemeinsamen Knoten (andere Quelle, Treffpunkt nur ~50 m entfernt)."""
    river = named_route.build_graph(["Fluss-Radweg"], [([1, 2, 3], [(53.10, 8.20), (53.10, 8.30), (53.10, 8.40)])])
    coast = named_route.build_graph(
        ["Küsten-Radweg"], [([11, 12, 13], [(53.1004, 8.40), (53.20, 8.40), (53.30, 8.40)])], "catalog"
    )
    merged = named_route.merge_graphs([river, coast])
    assert merged.names == ["Fluss-Radweg", "Küsten-Radweg"] and merged.source == "catalog"
    route_guide = named_route.guide(merged, [(53.10, 8.20), (53.30, 8.40)])
    assert route_guide.off_route_legs == [] and route_guide.on_route_km == pytest.approx(35.5, abs=1)
    assert (53.10, 8.30) in route_guide.waypoints  # entlang des Flusses statt quer
    assert len(river.edges[3]) == 1  # Graphen im Cache bleiben unverändert


@respx.mock
async def test_route_follows_several_named_routes(ctx) -> None:
    await add_test_route()
    respx.get(url__startswith=WAYMARKED_CYCLING).mock(side_effect=waymarked_coast)
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, "Testradweg, Testküsten-Radweg")
    assert result["named_route"]["routes"] == ["Testweg", "D2 Testküsten-Radweg"]
    assert result["named_route"]["source"] == "catalog,waymarked"
    # Unbekannter Name unter mehreren: Fehler mit den Routen in der Nähe
    result = await plan_route(ctx, [START, END], TransportMode.cycling, "Testradweg, Küstenradweg")
    assert "D2 Testküsten-Radweg" in result["error"]


def test_checkpoints_along_route() -> None:
    line = [[53.0, 8.0 + i * 0.01, 5.0] for i in range(60)]  # ~39 km nach Osten
    marks = routing.checkpoints(line, TransportMode.cycling)
    assert [m["km"] for m in marks] == [10, 20, 30]
    assert marks[0]["lat"] == 53.0
    # Lange Wanderungen: größere Abstände statt beliebig vieler Marken
    long_line = [[53.0, 8.0 + i * 0.01, 5.0] for i in range(300)]  # ~200 km
    assert len(routing.checkpoints(long_line, TransportMode.hiking)) <= routing.MAX_CHECKPOINTS


@respx.mock
async def test_named_route_without_overpass_routes_normally(ctx) -> None:
    ctx.deps.settings = ctx.deps.settings.model_copy(update={"ors_api_key": ""})
    waymarked_down()
    respx.post(url__startswith="https://overpass").respond(status_code=400)
    respx.get(BROUTER_URL).respond(json=BROUTER_OK)
    result = await plan_route(ctx, [START, END], TransportMode.cycling, "Testküsten-Radweg")
    assert result["source"] == "BRouter trekking"
    assert "named_route" not in result
    assert "nicht abrufbar" in result["note"]


@respx.mock
async def test_weather_forecast(ctx) -> None:
    respx.get(FORECAST_URL).respond(
        json={
            "daily": {
                "time": ["2026-07-03"],
                "weather_code": [95],
                "temperature_2m_max": [27.0],
                "temperature_2m_min": [14.0],
                "precipitation_sum": [12.0],
                "precipitation_probability_max": [80],
                "wind_speed_10m_max": [20.0],
            }
        }
    )
    result = await get_weather(ctx, 47.0, 11.0, dt.date(2026, 7, 3), 1)
    assert result["kind"] == "forecast"
    assert result["days"][0]["conditions"] == "Gewitter"


@respx.mock
async def test_weather_climate_far_future(ctx) -> None:
    respx.get(ARCHIVE_URL).respond(
        json={"daily": {"temperature_2m_max": [20.0], "temperature_2m_min": [10.0], "precipitation_sum": [2.0]}}
    )
    result = await get_weather(ctx, 47.0, 11.0, dt.date(2026, 9, 1), 1)
    assert result["kind"] == "climate"
    assert result["days"][0]["temp_max_c"] == 20.0


@respx.mock
async def test_weather_climate_beyond_one_week(ctx) -> None:
    """Zwei Wochen voraus ist eine Tagesvorhersage nicht belastbar: nur Klimawerte, keine Vorhersage abfragen."""
    forecast = respx.get(FORECAST_URL)
    respx.get(ARCHIVE_URL).respond(
        json={"daily": {"temperature_2m_max": [20.0], "temperature_2m_min": [10.0], "precipitation_sum": [2.0]}}
    )
    result = await get_weather(ctx, 47.0, 11.0, TODAY + dt.timedelta(days=10), 1)
    assert result["kind"] == "climate"
    assert "nicht als Vorhersage" in result["note"]
    assert not forecast.called


@respx.mock
async def test_weather_mixed_forecast_and_climate(ctx) -> None:
    def forecast(request: httpx.Request) -> httpx.Response:
        assert request.url.params["end_date"] == "2026-07-07"  # letzter Tag der Vorhersage-Woche
        return httpx.Response(200, json={"daily": {
            "time": ["2026-07-06", "2026-07-07"], "weather_code": [0, 3],
            "temperature_2m_max": [25.0, 22.0], "temperature_2m_min": [12.0, 11.0], "precipitation_sum": [0.0, 1.0],
            "precipitation_probability_max": [5, 30], "wind_speed_10m_max": [10.0, 15.0],
        }})  # fmt: skip

    respx.get(FORECAST_URL).mock(side_effect=forecast)
    respx.get(ARCHIVE_URL).respond(json={"daily": {
        "temperature_2m_max": [21.0, 23.0], "temperature_2m_min": [9.0, 10.0], "precipitation_sum": [3.0, 0.0],
    }})  # fmt: skip
    result = await get_weather(ctx, 47.0, 11.0, dt.date(2026, 7, 6), 4)
    assert result["kind"] == "mixed"
    assert [d["kind"] for d in result["days"]] == ["forecast", "forecast", "climate", "climate"]
    assert [d["date"] for d in result["days"]][2:] == ["2026-07-08", "2026-07-09"]
    assert "2026-07-07" in result["note"]


async def test_weather_rejects_past(ctx) -> None:
    assert "error" in await get_weather(ctx, 47.0, 11.0, dt.date(2026, 6, 1), 1)


@respx.mock
async def test_accommodation_via_nominatim(ctx) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        query = request.url.params["q"]
        assert request.url.params["bounded"] == "1" and request.url.params["extratags"] == "1"
        if query == "[tourism=alpine_hut]":
            return httpx.Response(200, json=[
                {"osm_type": "way", "osm_id": 1, "name": "Ferne Hütte", "lat": "47.04", "lon": "11.0", "extratags": None},
                {"osm_type": "node", "osm_id": 2, "name": "Nahe Hütte", "lat": "47.01", "lon": "11.0",
                 "extratags": {"contact:website": "https://huette.example", "capacity": "40"}},
                {"osm_type": "node", "osm_id": 3, "name": "", "lat": "47.0", "lon": "11.005", "extratags": {}},
            ])  # fmt: skip
        # Selbstversorgerhütte taucht doppelt auf (beide Filter) → nur einmal im Ergebnis
        return httpx.Response(
            200, json=[{"osm_type": "node", "osm_id": 2, "name": "Nahe Hütte", "lat": "47.01", "lon": "11.0"}]
        )

    route = respx.get(geocode_module.NOMINATIM_URL).mock(side_effect=respond)
    result = await find_accommodation(ctx, 47.0, 11.0, AccommodationType.hut, radius_km=5)

    assert route.call_count == 2  # alpine_hut + wilderness_hut
    assert result["source"] == "Nominatim"
    assert [r["name"] for r in result["results"]] == ["Nahe Hütte", "Ferne Hütte", "Unbenannt"]
    assert result["results"][0]["capacity"] == "40"


@respx.mock
async def test_bivouac_filters_shelter_type(ctx) -> None:
    shelters = [
        {"osm_type": "node", "osm_id": 1, "name": "Biwakschachtel", "lat": "47.0", "lon": "11.0", "extratags": {"shelter_type": "basic_hut"}},
        {"osm_type": "node", "osm_id": 2, "name": "Bushaltestelle", "lat": "47.0", "lon": "11.0", "extratags": {"shelter_type": "public_transport"}},
    ]  # fmt: skip
    respx.get(geocode_module.NOMINATIM_URL).mock(
        side_effect=lambda request: httpx.Response(200, json=shelters if "shelter" in request.url.params["q"] else [])
    )
    result = await find_accommodation(ctx, 47.0, 11.0, AccommodationType.bivouac)
    assert [r["name"] for r in result["results"]] == ["Biwakschachtel"]


@respx.mock
async def test_bivouac_finds_overnight_shelters(ctx) -> None:
    """Dänische Shelterplätze: offene Shelter (lean_to) mit Buchungsangaben und einfache Plätze (camp_site=basic).

    Offene Shelter ohne Hinweis auf Übernachtung (z. B. auf einem Klinikgelände) und private fallen weg;
    amenity=shelter wird nur einmal abgefragt.
    """
    shelters = [
        {
            "osm_type": "way",
            "osm_id": 1,
            "name": "",
            "lat": "56.0",
            "lon": "8.1",
            "extratags": {"shelter_type": "lean_to", "reservation": "yes", "website": "https://www.pladsinaturen.dk/x"},
        },
        {
            "osm_type": "way",
            "osm_id": 2,
            "name": "",
            "lat": "56.0",
            "lon": "8.1",
            "extratags": {"shelter_type": "lean_to"},
        },
        {
            "osm_type": "way",
            "osm_id": 3,
            "name": "Shelter Hof",
            "lat": "56.0",
            "lon": "8.1",
            "extratags": {"shelter_type": "lean_to", "access": "private"},
        },
    ]
    camp_sites = [
        {"osm_type": "node", "osm_id": 4, "name": "Shelterplads ved Å", "lat": "56.01", "lon": "8.1", "extratags": {"camp_site": "basic"}},
        {"osm_type": "node", "osm_id": 5, "name": "Ferienpark", "lat": "56.0", "lon": "8.1", "extratags": {}},
    ]  # fmt: skip

    def respond(request: httpx.Request) -> httpx.Response:
        query = request.url.params["q"]
        return httpx.Response(200, json=shelters if "shelter" in query else camp_sites if "camp_site" in query else [])

    route = respx.get(geocode_module.NOMINATIM_URL).mock(side_effect=respond)
    result = await find_accommodation(ctx, 56.0, 8.1, AccommodationType.bivouac)
    assert [r["name"] for r in result["results"]] == ["Shelterplads ved Å", "Unbenannt"]
    assert result["results"][1]["website"] == "https://www.pladsinaturen.dk/x"
    assert route.call_count == 3  # wilderness_hut, shelter, camp_site


@respx.mock
async def test_accommodation_fallback_types_in_order(ctx) -> None:
    camp = {"osm_type": "node", "osm_id": 1, "name": "Klitcamping", "lat": "56.0", "lon": "8.1", "extratags": {}}
    route = respx.get(geocode_module.NOMINATIM_URL).mock(
        side_effect=lambda request: httpx.Response(200, json=[camp] if "camp_site" in request.url.params["q"] else [])
    )
    types = [AccommodationType.camping, AccommodationType.hotel]
    result = await find_accommodation(ctx, 56.0, 8.1, AccommodationType.bivouac, fallback_types=types)
    assert [(r["name"], r["type"]) for r in result["results"]] == [("Klitcamping", "camping")]
    assert result["note"] == "Keine Unterkünfte vom Typ bivouac im Umkreis von 5 km."
    assert route.call_count == 4  # bivouac (3 Kategorien), camping; Hotel nicht mehr nötig

    respx.get(geocode_module.NOMINATIM_URL).respond(json=[])
    result = await find_accommodation(ctx, 57.0, 9.0, AccommodationType.bivouac, fallback_types=types)
    assert result["results"] == []
    assert result["note"] == (
        f"Keine Unterkünfte vom Typ bivouac, camping, hotel im Umkreis von 5 km. {accommodation.SHIFT_STAGE_HINT}"
    )


@respx.mock
async def test_accommodation_overpass_fallback_and_filter(ctx) -> None:
    respx.get(geocode_module.NOMINATIM_URL).respond(status_code=503)
    urls = ctx.deps.settings.overpass_url_list
    respx.post(urls[0]).respond(status_code=504)
    respx.post(urls[1]).respond(
        json={
            "elements": [
                {"type": "node", "lat": 47.01, "lon": 11.0, "tags": {"name": "Nahe Hütte", "website": "https://x"}},
                {"type": "way", "center": {"lat": 47.0, "lon": 11.005}, "tags": {}},
                {"type": "node", "lat": 47.5, "lon": 11.0, "tags": {"name": "Zu weit weg"}},
            ]
        }
    )
    result = await find_accommodation(ctx, 47.0, 11.0, AccommodationType.hut, radius_km=5)
    names = [r["name"] for r in result["results"]]
    assert names == ["Nahe Hütte", "Unbenannt"]
    assert result["results"][0]["website"] == "https://x"
    assert result["source"] == "Overpass"


@respx.mock
async def test_accommodation_circuit_breaker(ctx) -> None:
    respx.get(geocode_module.NOMINATIM_URL).respond(status_code=503)
    routes = [respx.post(url).respond(status_code=504) for url in ctx.deps.settings.overpass_url_list]
    assert "error" in await find_accommodation(ctx, 47.0, 11.0, AccommodationType.hut)
    calls = sum(r.call_count for r in routes)
    # Zweite Anfrage (anderer Ort) wird ohne HTTP-Aufruf sofort abgelehnt
    result = await find_accommodation(ctx, 47.2, 11.2, AccommodationType.hut)
    assert "überlastet" in result["error"]
    assert sum(r.call_count for r in routes) == calls


def test_hiking_time_dav_formula() -> None:
    # 12 km → 3 h horizontal; 900 Hm auf → 3 h vertikal → 3 + 1.5 = 4.5 h
    assert estimate_hiking_time(12, 900, 0)["walking_hours"] == 4.5


def test_sun_times() -> None:
    result = sun_times(47.5, 11.1, dt.date(2026, 6, 21))
    assert result["daylight_hours"] > 15


def transit_place(name: str, tz: str | None = "Europe/Berlin", track: str | None = None) -> dict:
    return {"name": name, "lat": 48.0, "lon": 11.0, "tz": tz} | ({"track": track} if track else {})


def transit_leg(mode: str, origin: dict, destination: dict, start: str, end: str, **extra) -> dict:
    duration = (dt.datetime.fromisoformat(end) - dt.datetime.fromisoformat(start)).seconds
    return {
        "mode": mode,
        "from": origin,
        "to": destination,
        "startTime": start,
        "endTime": end,
        "duration": duration,
    } | extra


# Zeiten in UTC wie bei der MOTIS-API; Ende Oktober gilt in Berlin noch Sommerzeit (UTC+2)
TRANSIT_OK = {
    "itineraries": [
        {
            "startTime": "2026-10-24T06:20:00Z",
            "endTime": "2026-10-24T08:28:00Z",
            "duration": 7680,
            "transfers": 0,
            "legs": [
                transit_leg("WALK", transit_place("START"), transit_place("München Hbf", track="28"),
                            "2026-10-24T06:20:00Z", "2026-10-24T06:28:00Z"),
                transit_leg("REGIONAL_RAIL", transit_place("München Hbf", track="28"),
                            transit_place("Garmisch-Partenkirchen"), "2026-10-24T06:28:00Z", "2026-10-24T07:52:00Z",
                            displayName="RB6", headsign="Mittenwald"),
                transit_leg("WALK", transit_place("Garmisch-Partenkirchen"), transit_place("END"),
                            "2026-10-24T07:52:00Z", "2026-10-24T07:53:00Z"),
            ],
        },
        {
            "startTime": "2026-10-24T05:12:00Z",
            "endTime": "2026-10-24T07:28:00Z",
            "duration": 8160,
            "transfers": 1,
            "legs": [
                transit_leg("REGIONAL_RAIL", transit_place("München Hbf", track="27"), transit_place("Weilheim"),
                            "2026-10-24T05:12:00Z", "2026-10-24T06:42:00Z", routeShortName="RB74"),
                transit_leg("WALK", transit_place("Weilheim"), transit_place("weilheim "),
                            "2026-10-24T06:42:00Z", "2026-10-24T06:44:00Z"),
                transit_leg("REGIONAL_RAIL", transit_place("Weilheim", track="Gl3"),
                            transit_place("Garmisch-Partenkirchen"), "2026-10-24T06:49:00Z", "2026-10-24T07:28:00Z",
                            displayName="RE61", cancelled=True),
            ],
        },
    ]
}  # fmt: skip

TRANSIT_ARGS = {
    "from_name": "München", "from_lat": 48.14, "from_lon": 11.56,
    "to_name": "Garmisch-Partenkirchen", "to_lat": 47.49, "to_lon": 11.1,
    "date": dt.date(2026, 10, 24),
}  # fmt: skip


@respx.mock
async def test_train_connections(ctx) -> None:
    route = respx.get(get_settings().transit_api_url).respond(json=TRANSIT_OK)
    result = await find_train_connections(ctx, **TRANSIT_ARGS, time=dt.time(10, 0), arrive_by=True)

    params = route.calls.last.request.url.params
    assert params["fromPlace"] == "48.14,11.56"
    assert params["time"] == "2026-10-24T10:00:00+02:00"
    assert params["arriveBy"] == "true"
    assert "COACH" not in params["transitModes"]
    assert result["source"].startswith("Fahrplandaten: Transitous")
    # chronologisch, Ortszeit statt UTC
    early, late = result["connections"]
    assert (early["departure"], early["arrival"], early["transfers"]) == ("2026-10-24T07:12", "2026-10-24T09:28", 1)
    assert early["legs"][0] == {
        "line": "RB74", "from_stop": "München Hbf", "to_stop": "Weilheim",
        "departure": "2026-10-24T07:12", "arrival": "2026-10-24T08:42", "track": "27",
    }  # fmt: skip
    assert early["legs"][1]["cancelled"] is True
    assert early["legs"][1]["track"] == "3"
    # Bahnsteigwechsel entfällt
    assert len(early["legs"]) == 2
    # Fußweg zum Bahnhof mit Abfahrtsort statt START; 1 min vom Bahnhof zum gleichnamigen Ziel entfällt
    assert late["duration_minutes"] == 128
    assert [leg["line"] for leg in late["legs"]] == ["Fußweg (8 min)", "RB6"]
    assert late["legs"][0]["from_stop"] == "München"
    assert late["legs"][1]["direction"] == "Mittenwald"


@respx.mock
async def test_train_connections_without_bus(ctx) -> None:
    """Abenteuer 286-291: Rückfahrt einer Radtour mit dem Bus 440."""
    with_bus = dict(TRANSIT_OK["itineraries"][1])
    bus = transit_leg("BUS", transit_place("Stachus"), transit_place("München Hbf"),
                      "2026-10-24T05:00:00Z", "2026-10-24T05:08:00Z", displayName="440")  # fmt: skip
    with_bus |= {"legs": [bus, *with_bus["legs"]]}
    route = respx.get(get_settings().transit_api_url).respond(json={"itineraries": [with_bus]})
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Radtour, mit der Bahn zurück")])]
    result = await find_train_connections(ctx, **TRANSIT_ARGS)
    assert "BUS" not in route.calls.last.request.url.params["transitModes"]
    assert "nur Züge, ohne Bus" in result["error"]
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Wanderung, mit der Bahn zurück")])]
    assert (await find_train_connections(ctx, **TRANSIT_ARGS))["connections"]


@respx.mock
async def test_route_suggests_stops_for_daily_distance(ctx) -> None:
    await add_test_route()
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Testradweg, täglich nicht mehr als 15 km")])]
    result = await plan_route(ctx, [START, END], TransportMode.cycling, "Testweg")
    assert "checkpoints" not in result["named_route"]
    assert len(result["suggested_stops"]) == 1 and "nur an diesen 1 Punkten" in result["note"]
    ctx.deps.computed_routes.clear()  # sonst käme dasselbe Ergebnis zurück
    again = await plan_route(ctx, [START, END], TransportMode.cycling, "Testweg")
    assert "suggested_stops" not in again  # einmal je Lauf


@respx.mock
async def test_train_connections_none_found(ctx) -> None:
    respx.get(get_settings().transit_api_url).respond(json={"itineraries": []})
    result = await find_train_connections(ctx, **TRANSIT_ARGS)
    assert "Keine Verbindung München → Garmisch-Partenkirchen" in result["error"]


@respx.mock
async def test_train_connections_service_down(ctx) -> None:
    respx.get(get_settings().transit_api_url).respond(status_code=503)
    result = await find_train_connections(ctx, **TRANSIT_ARGS)
    assert "Transitous meldet HTTP 503" in result["error"]


async def test_train_connections_disabled_or_past(ctx) -> None:
    assert (
        "Vergangenheit"
        in (await find_train_connections(ctx, **TRANSIT_ARGS | {"date": TODAY - dt.timedelta(days=1)}))["error"]
    )
    ctx.deps.settings = ctx.deps.settings.model_copy(update={"transit_api_url": ""})
    assert "nicht konfiguriert" in (await find_train_connections(ctx, **TRANSIT_ARGS))["error"]


@respx.mock
async def test_train_connections_repeated_query_is_not_sent_again(ctx) -> None:
    route = respx.get(get_settings().transit_api_url).respond(json=TRANSIT_OK)
    first = await find_train_connections(ctx, **TRANSIT_ARGS)
    again = await find_train_connections(ctx, **TRANSIT_ARGS)
    assert route.call_count == 1
    assert again["connections"] == first["connections"]
    assert "bereits ausgeführt" in again["hint"]
    assert "hint" not in first


def hourly_rs30(hours: range) -> list[dict]:
    """Stündliche RS30-Fahrten Oldenburg → Bremen (UTC), alle mit gleicher Dauer und gleichem Liniennamen."""
    return [
        {
            "startTime": f"2026-10-24T{h:02d}:02:00Z", "endTime": f"2026-10-24T{h:02d}:29:00Z", "duration": 1620,
            "transfers": 0,
            "legs": [transit_leg("METRO", transit_place("Oldenburg(Oldb) Hbf"), transit_place("Bremen Hbf"),
                                 f"2026-10-24T{h:02d}:02:00Z", f"2026-10-24T{h:02d}:29:00Z", displayName="RS30")],
        }
        for h in hours
    ]  # fmt: skip


@respx.mock
async def test_train_connections_closest_to_requested_time(ctx) -> None:
    """Fahrten derselben Linie bleiben getrennt; bei arrive_by die spätesten Ankünfte, sonst die frühesten Abfahrten."""
    respx.get(get_settings().transit_api_url).respond(json={"itineraries": hourly_rs30(range(3, 9))})
    arrive = await find_train_connections(ctx, **TRANSIT_ARGS, time=dt.time(11, 0), arrive_by=True)
    assert [c["arrival"][11:] for c in arrive["connections"]] == ["08:29", "09:29", "10:29"]
    depart = await find_train_connections(ctx, **TRANSIT_ARGS, time=dt.time(5, 0))
    assert [c["departure"][11:] for c in depart["connections"]] == ["05:02", "06:02", "07:02"]


def test_local_lines_name_their_mode() -> None:
    assert _line({"mode": "BUS", "displayName": "24"}) == "Bus 24"
    assert _line({"mode": "TRAM", "displayName": "1"}) == "Tram 1"
    assert _line({"mode": "BUS", "routeShortName": "303E"}) == "Bus 303E"
    assert _line({"mode": "SUBWAY", "displayName": "U3"}) == "U3"
    assert _line({"mode": "TRAM", "displayName": "STR 4"}) == "STR 4"
    assert _line({"mode": "LONG_DISTANCE", "displayName": "IC 2035"}) == "IC 2035"
    assert _line({"mode": "BUS"}) == "Bus"


@respx.mock
async def test_train_connections_merge_variants_with_same_trains(ctx) -> None:
    direct, with_bus = TRANSIT_OK["itineraries"][1], dict(TRANSIT_OK["itineraries"][1])
    bus = transit_leg("BUS", transit_place("Stachus"), transit_place("München Hbf"),
                      "2026-10-24T05:00:00Z", "2026-10-24T05:08:00Z", displayName="100")  # fmt: skip
    with_bus |= {"legs": [bus, *direct["legs"]], "transfers": 2, "duration": direct["duration"] + 720}
    respx.get(get_settings().transit_api_url).respond(json={"itineraries": [with_bus, *TRANSIT_OK["itineraries"]]})
    result = await find_train_connections(ctx, **TRANSIT_ARGS)
    assert [c["transfers"] for c in result["connections"]] == [1, 0]


def test_timetable_change_is_second_sunday_in_december() -> None:
    assert [timetable_change(year) for year in (2025, 2026, 2027)] == [
        dt.date(2025, 12, 14), dt.date(2026, 12, 13), dt.date(2027, 12, 12),
    ]  # fmt: skip
    assert next_timetable_change(dt.date(2026, 12, 12)) == dt.date(2026, 12, 13)
    assert next_timetable_change(dt.date(2026, 12, 13)) == dt.date(2027, 12, 12)


def test_bahn_search_url() -> None:
    moment = dt.datetime(2026, 12, 20, 12, 0)
    url = bahn_search_url("Oldenburg", 53.1435, 8.2146, "Hannover", 52.3767, 9.741, moment, arrive_by=True)
    assert url.startswith("https://www.bahn.de/buchung/fahrplan/suche#sts=true&so=Oldenburg&zo=Hannover&")
    assert "soid=A%3D2%40O%3DOldenburg%40X%3D8214600%40Y%3D53143500%40" in url
    assert "hd=2026-12-20T12%3A00%3A00&hza=A" in url


def one_trip(start: str, end: str, mode: str = "REGIONAL_RAIL") -> dict:
    """Eine Verbindung ohne Umstieg (Zeiten in UTC)."""
    leg = transit_leg(mode, transit_place("München Hbf"), transit_place("Garmisch-Partenkirchen"), start, end,
                      displayName="RB6")  # fmt: skip
    return {"startTime": start, "endTime": end, "duration": leg["duration"], "transfers": 0, "legs": [leg]}


AFTER_CHANGE = TRANSIT_ARGS | {"date": dt.date(2026, 12, 20), "time": dt.time(9, 0)}


@respx.mock
async def test_train_connections_missing_timetable_after_change(ctx) -> None:
    """Nach dem Fahrplanwechsel liefert Transitous nur Verbindungen weit ab der Wunschzeit: Daten fehlen noch."""
    trip = one_trip("2026-12-20T19:31:00Z", "2026-12-20T21:00:00Z")
    respx.get(get_settings().transit_api_url).respond(json={"itineraries": [trip]})
    result = await find_train_connections(ctx, **AFTER_CHANGE)

    assert result["connections"] == []
    assert "Fahrplanwechsel am 13.12.2026" in result["error"]
    assert "hd=2026-12-20T09%3A00%3A00&hza=D" in result["bahn_url"]
    shown = format_train_queries(list(ctx.deps.train_queries.values()))
    assert f"[Verbindungen bei bahn.de]({result['bahn_url']})" in shown


@respx.mock
async def test_train_connections_after_change_with_data(ctx) -> None:
    trip = one_trip("2026-12-20T08:28:00Z", "2026-12-20T09:52:00Z")
    respx.get(get_settings().transit_api_url).respond(json={"itineraries": [trip]})
    result = await find_train_connections(ctx, **AFTER_CHANGE)

    assert [c["departure"] for c in result["connections"]] == ["2026-12-20T09:28"]
    assert "unvollständig" in result["note"]
    shown = format_train_queries(list(ctx.deps.train_queries.values()))
    assert "09:28 RB6" in shown
    assert f"[bei bahn.de prüfen]({result['bahn_url']})" in shown


@respx.mock
async def test_train_connections_before_change_far_from_time_is_kept(ctx) -> None:
    """Vor dem Fahrplanwechsel sind große Lücken echt (z. B. nachts, auf dem Land) und kein Datenproblem."""
    trip = one_trip("2026-10-24T17:00:00Z", "2026-10-24T18:00:00Z")
    respx.get(get_settings().transit_api_url).respond(json={"itineraries": [trip]})
    result = await find_train_connections(ctx, **TRANSIT_ARGS)
    assert [c["departure"] for c in result["connections"]] == ["2026-10-24T19:00"]
    assert "bahn_url" not in result


@respx.mock
async def test_train_connections_none_found_links_bahn(ctx) -> None:
    respx.get(get_settings().transit_api_url).respond(json={"itineraries": []})
    result = await find_train_connections(ctx, **TRANSIT_ARGS)
    assert "https://www.bahn.de/buchung/fahrplan/suche#" in result["error"]
    assert not ctx.deps.train_queries


@respx.mock
async def test_computed_route_is_reused_for_its_stages(ctx) -> None:
    """Abenteuer 326: Etappen einer schon berechneten Route wurden siebenmal einzeln abgefragt."""
    brouter = respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(status_code=503)
    cycling = TransportMode.cycling
    full = await plan_route(ctx, [START, VIA, END], cycling)
    calls = brouter.call_count
    hotel = Coordinate(lat=VIA.lat + 0.004, lon=VIA.lon)  # 0,4 km neben dem Wegpunkt
    for part, where in (([START, hotel], "Teilstück 1"), ([VIA, END], "Teilstück 2"), ([START, hotel, END], "1 bis 2")):
        again = await plan_route(ctx, part, cycling)
        assert again["route_id"] == full["route_id"] and where in again["hint"]
    assert brouter.call_count == calls and "hint" not in full

    # Wirklich andere Anfragen werden berechnet: weiter entfernter Ort, Gegenrichtung, andere Fortbewegungsart
    away = Coordinate(lat=VIA.lat + 0.03, lon=VIA.lon)
    for waypoints in ([START, away], [END, VIA], [START, END]):
        assert (await plan_route(ctx, waypoints, cycling))["route_id"] != full["route_id"]
    assert computed_route(ctx, [START, VIA], TransportMode.mtb, None, False) is None
    # Wunsch nach einem Fernweg, dem die vorhandene Route nicht folgt
    assert computed_route(ctx, [START, VIA], cycling, "Weserradweg", False) is None
    ctx.deps.computed_routes[0]["names"] = {"hunteradweg", "weserradweg"}
    assert computed_route(ctx, [START, VIA], cycling, "Hunte-Radweg", False) is not None


@respx.mock
async def test_no_route_for_the_train_ride_home(ctx) -> None:
    """Abenteuer 326: Radroute Cuxhaven → Oldenburg, obwohl die Rückfahrt mit der Bahn schon gefunden war."""
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(status_code=503)
    key = (END.lat, END.lon, START.lat, START.lon)
    ctx.deps.train_queries[key] = {"result": {"connections": [{"departure": "x"}]}}
    assert "route_id" in await plan_route(ctx, [START, VIA, END], TransportMode.cycling)  # Hinweg
    assert "mit der Bahn zurück" in (await plan_route(ctx, [END, START], TransportMode.cycling))["error"]
    ctx.deps.train_queries.clear()
    assert "route_id" in await plan_route(ctx, [END, START], TransportMode.cycling)


@respx.mock
async def test_second_way_named_by_user_is_added(ctx, monkeypatch) -> None:
    """Das Modell gab bei "Hunte- und Weserradweg" nur einen der beiden Wege an."""
    await add_test_route()
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    load, loaded = routing.load_route_graph, []

    async def load_route_graph(ctx, name, *args):
        loaded.append(name)
        return "Kein Fernweg gefunden" if name == "Nebenradweg" else await load(ctx, name, *args)

    monkeypatch.setattr(routing, "load_route_graph", load_route_graph)
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Auf dem Neben- und Testradweg")])]
    result = await plan_route(ctx, [START, END], TransportMode.cycling, "Testradweg")
    assert loaded == ["Nebenradweg", "Testradweg"]
    assert result["named_route"]["routes"] == ["Testweg"]  # der ergänzte Weg fehlt im Kartendienst: kein Fehler


@respx.mock
async def test_way_named_by_user_is_used_without_route_name(ctx) -> None:
    """Abenteuer 333: Via Claudia Augusta gewünscht, aber ohne route_name über den Brenner geroutet."""
    await add_test_route()
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(status_code=503)
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Ich möchte den Testradweg fahren")])]
    result = await plan_route(ctx, [START, END], TransportMode.cycling)
    assert result["named_route"]["routes"] == ["Testweg"]
    assert "route_name „Testradweg“ ergänzt" in result["note"] and ctx.deps.route_calls == 1
    # Dieselbe Tour mit Etappenort folgt ihm auch, der Rückweg nicht
    stop = Coordinate(lat=53.0, lon=8.25)
    assert "named_route" in await plan_route(ctx, [START, stop, END], TransportMode.cycling)
    assert "named_route" not in await plan_route(ctx, [END, START], TransportMode.cycling)


@respx.mock
async def test_unknown_way_named_by_user_is_reported(ctx, monkeypatch) -> None:
    async def load_route_graph(*args):
        return "Kein Fernweg gefunden"

    monkeypatch.setattr(routing, "load_route_graph", load_route_graph)
    respx.get(BROUTER_URL).mock(side_effect=brouter_echo)
    respx.post(ORS_URL.format(profile="cycling-regular")).respond(status_code=503)
    ctx.messages = [ModelRequest(parts=[UserPromptPart(content="Ich möchte den Fantasieradweg fahren")])]
    result = await plan_route(ctx, [START, END], TransportMode.cycling)
    assert "route_id" in result and "folgt „Fantasieradweg“ nicht" in result["note"]
