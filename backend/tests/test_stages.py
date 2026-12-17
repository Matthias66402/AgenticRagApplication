"""Tagesdistanz und Dauer aus Nutzernachrichten, daraus berechnete Etappenenden und die Prüfungen des Plans dazu."""

import datetime as dt
import itertools
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from pydantic_ai import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)  # fmt: skip

from app.agent.plan_schema import AdventurePlan, TextAnswer
from app.agent.planner import (
    check_daily_distance,
    check_journeys_searched,
    check_return_by_train,
    check_return_date,
    check_stage_distances,
    check_tour_as_text,
    check_tour_complete,
    offer_hiking_time,
    rest_on_return_day,
)  # fmt: skip
from app.agent.tools.named_route import missing_route_names, named_way, split_route_names
from app.agent.tools.stages import (
    DailyDistance,
    long_climbs,
    parse_daily_distance,
    parse_days,
    shorter_climbs,
    suggested_stops,
    tour_days,
)
from app.agent.tools.transit import find_train_connections, returns_on_first_day, wants_rail_only
from app.config import get_settings
from tests.test_agent import make_plan
from tests.test_tools import TRANSIT_OK

NECKAR = "Neckarradweg von der Quelle bis zur Mündung. Täglich 65 - 75km. Übernachten auf Campingplätzen."


def prompt(*texts: str) -> list[ModelMessage]:
    return [ModelRequest(parts=[UserPromptPart(content=text)]) for text in texts]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Täglich 65 - 75km. Übernachten auf Campingplätzen", DailyDistance(65, 75)),
        ("Täglich möchte ich zwischen 60 und 70 km fahren", DailyDistance(60, 70)),
        ("Durchschnittlich 60 bis 75 km pro Tag", DailyDistance(60, 75)),
        ("täglich zwischen 50 und 75km fahren, in Ausnahmen auch bis zu 85km", DailyDistance(50, 75, 85)),
        ("Täglich 60 bis 75 km. Es dürfen max. 85 km sein", DailyDistance(60, 75, 85)),
        ("nicht mehr als 75km am Tag", DailyDistance(None, 75)),
        ("Ich möchte täglich nicht mehr als 25-27km wandern", DailyDistance(None, 27)),
        ("Tagesetappen nicht weniger als 45km und nicht mehr als 80km", DailyDistance(45, 80)),
        ("etwa 70 km pro Tag", DailyDistance(60, 80)),
        ("Rundtour, ca. 60 km", None),
        ("22,2km sind mir zu wenig", None),
        ("Von Emden nach Wilhelmshaven", None),
    ],
)
def test_parse_daily_distance(text: str, expected: DailyDistance | None) -> None:
    assert parse_daily_distance(text) == expected


@pytest.mark.parametrize(
    ("text", "days"),
    [
        ("eine 10-Tägige Tour", 10),
        ("dreitägig", 3),
        ("mit zwei Übernachtungen", 3),
        ("zwei Wochen", 14),
        ("in acht Tagen eine Radtour", None),  # Startdatum
        ("ab dem 3.5. in acht Tagen nach Bremen", 8),
        ("täglich 65 - 75km ab 15.07.2027", None),
    ],
)
def test_parse_days(text: str, days: int | None) -> None:
    assert parse_days(text) == days


def test_suggested_stops_split_evenly() -> None:
    line = [[48.0 + i * 0.01, 9.0] for i in range(325)]  # ~360 km nach Norden
    stops = suggested_stops(line, DailyDistance(65, 75), None)
    assert [s["km"] for s in stops] == pytest.approx([72, 144, 216, 288], abs=1.5)  # 5 Tage, das Ziel fehlt
    assert [stops[0][k]["km"] for k in ("earlier", "later")] == pytest.approx([64, 80], abs=1.5)
    # Feste Dauer, Ziel weit voraus ("10 Tage Richtung Osten"): auch das Ende des letzten Tages
    assert [s["km"] for s in suggested_stops(line, DailyDistance(50, 70), 3)] == pytest.approx([60, 120, 180], abs=1.5)
    assert len(suggested_stops(line, DailyDistance(65, 75), 5)) == 4
    assert suggested_stops(line[:60], DailyDistance(65, 75), None) == []  # ein Tag


CLIMBS = "Täglich zwischen 60 und 75km fahren. Auf langen steilen Abschnitten etwas weniger."


def test_stops_are_closer_on_climbs() -> None:
    """Abenteuer 334: Die Etappen mit über 1000 Hm waren die längsten."""
    # ~360 km, davon km 120-180 bergauf (2000 Hm)
    line = [[48.0 + i * 0.01, 9.0, min(max(i - 108, 0), 54) * 37.0] for i in range(325)]
    wish = DailyDistance(60, 75)
    flat = [stop["km"] for stop in suggested_stops(line, wish, None)]
    marks = [0, *(stop["km"] for stop in suggested_stops(line, wish, None, climbs=True)), 361]
    stages = [b - a for a, b in itertools.pairwise(marks)]
    assert flat == pytest.approx([72, 144, 216, 288], abs=1.5)
    assert min(stages) < 50 and max(stages) <= 75  # bergauf deutlich kürzer, sonst im Wunschbereich
    assert len(stages) in (5, 6)


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        (CLIMBS, True),
        ("60 bis 75 km pro Tag, bei Strecken mit langen, steilen Anstiegen weniger.", True),
        ("bei Tagesstrecken mit langer und starker Steigung weniger als den Schnitt", True),
        ("Kürzere Etappen, wenn es steil wird", True),
        ("Es muss nicht flach sein, Anstiege und Abstiege sind OK.", False),
        ("Möglichst wenig Steigung. Tag 2 bitte kürzer", False),
    ],
)
def test_shorter_climbs(text: str, wanted: bool) -> None:
    assert shorter_climbs(prompt(text)) is wanted


async def test_hiking_time_only_for_hikes() -> None:
    def ctx(*transports: str) -> Any:
        calls = [ToolCallPart("plan_route", {"transport": transport}) for transport in transports]
        return SimpleNamespace(messages=[*prompt("Tour"), ModelResponse(parts=calls)])

    tool: Any = object()
    assert await offer_hiking_time(ctx("cycling"), tool) is None
    assert await offer_hiking_time(ctx("cycling", "hiking"), tool) is tool
    assert await offer_hiking_time(ctx(), tool) is tool


def tour(*km: float, reached: bool = True) -> AdventurePlan:
    """Plan nach Norden mit diesen Etappen; ohne `reached` liegt das Ziel 50 km hinter der letzten Etappe."""
    plan: dict[str, Any] = make_plan(days=len(km), accommodation="camping") | {
        "transport": "cycling",
        "route_ids": ["r-1"],
    }
    lat = 48.0
    for stage, distance in zip(plan["stages"], km, strict=True):
        stage |= {"distance_km": distance, "start": {"name": "A", "lat": lat, "lon": 9.0}}
        lat += distance / 115
        stage["end"] = {"name": "B", "lat": lat, "lon": 9.0}
    plan["destination"] = {"name": "Ziel", "lat": lat if reached else lat + 0.45, "lon": 9.0}
    return AdventurePlan.model_validate(plan)


def context(distance_km: float, *texts: str) -> SimpleNamespace:
    result = {
        "route_id": "r-1", "distance_km": distance_km,
        "suggested_stops": [{"day": 1, "km": 72, "lat": 48.4, "lon": 8.7}],
    }  # fmt: skip
    return SimpleNamespace(
        messages=[*prompt(*texts), ModelRequest(parts=[ToolReturnPart("plan_route", result, tool_call_id="r")])]
    )


def rejected(ctx: SimpleNamespace, hint: str) -> SimpleNamespace:
    part = ToolReturnPart("final_plan", hint, tool_call_id="f", outcome="retried")
    return SimpleNamespace(messages=[*ctx.messages, ModelRequest(parts=[part])])


def test_tour_must_reach_destination() -> None:
    """Abenteuer 292: 281 von 391 km geplant, letzte Etappe endet vor dem Ziel."""
    ctx = context(391, NECKAR)
    with pytest.raises(ModelRetry, match="nicht bis zum Ziel") as hint:
        check_tour_complete(ctx, tour(70, 70, 70, 71, reached=False))
    with pytest.raises(ModelRetry):  # bleibt auch beim zweiten Mal falsch
        check_tour_complete(rejected(ctx, str(hint.value)), tour(70, 70, 70, 71, reached=False))
    with pytest.raises(ModelRetry, match="281 km, die Route 391 km"):  # Ziel erreicht, aber Strecke fehlt
        check_tour_complete(ctx, tour(70, 70, 70, 71))
    check_tour_complete(ctx, tour(78, 78, 78, 78, 79))


def test_stages_must_match_daily_distance() -> None:
    """Abenteuer 285: 36 / 36 / 97 / 91 / 101 km statt 65-75 km."""
    ctx = context(361, NECKAR)
    uneven = tour(36, 36, 97, 91, 101)
    with pytest.raises(ModelRetry, match=r"Tag 1 \(36 km\).*Tag 1 bei km 72") as hint:
        check_daily_distance(ctx, uneven)
    check_daily_distance(rejected(ctx, str(hint.value)), uneven)  # einmal je Lauf
    check_daily_distance(ctx, tour(69, 86, 69, 92, 70))  # Unterkünfte abseits des genauen Punkts
    check_daily_distance(ctx, tour(72, 72, 20))  # kurze letzte Etappe
    check_daily_distance(context(361, "Neckarradweg"), uneven)  # kein Wunsch
    # Drei Tage gewünscht, die Tagesdistanz passt nicht dazu
    check_daily_distance(context(361, NECKAR + " Ich habe drei Tage Zeit."), tour(120, 120, 121))


def test_steep_stages_must_be_shorter() -> None:
    def ctx(text: str, *km: float, climb: int) -> SimpleNamespace:
        ctx = context(sum(km), text)
        segments = [{"distance_km": value, "long_climbs_m": climb if i == 1 else 0} for i, value in enumerate(km)]
        ctx.messages[-1].parts[0].content["segments"] = segments
        return ctx

    with pytest.raises(ModelRetry, match=r"Tag 2 \(78 km, 700 Hm in langen.*auf steilen Abschnitten weniger"):
        check_daily_distance(ctx(CLIMBS, 69, 78, 70, climb=700), tour(69, 78, 70))
    check_daily_distance(ctx(CLIMBS, 69, 78, 70, climb=100), tour(69, 78, 70))
    # Ohne den Wunsch zählt nur die Strecke
    check_daily_distance(ctx("Täglich 60 bis 75 km", 69, 78, 70, climb=700), tour(69, 78, 70))
    check_daily_distance(ctx(CLIMBS, 69, 38, 70, climb=1000), tour(69, 38, 70))  # kurz, weil steil


def test_long_climbs_ignore_noise() -> None:
    def climbs(*heights: float) -> list[float]:
        return long_climbs([[48.0 + i * 0.01, 9.0, height] for i, height in enumerate(heights)])

    assert climbs(*[500, 560] * 20)[-1] == 0  # viele kleine Wellen
    # Zählt ab dem Fuß des Anstiegs und über eine kleine Senke hinweg
    assert climbs(500, 480, 540, 600, 570, 700, 500) == [0, 0, 60, 120, 120, 220, 220]
    assert climbs(500, 700, 500, 800)[-1] == 500  # zwei Anstiege
    assert long_climbs([[48.0, 9.0], [48.1, 9.0]]) == [0, 0]  # ohne Höhendaten


def test_rail_only() -> None:
    for text in (
        "Radtour nach Cuxhaven, zurück mit der Bahn, keine Busverbindungen",
        "nur mit der Bahn ohne Busverbindung zurück",
        "mit der Bahn (nur Bahnverbindungen)",
        "entlang des Weserradwegs nach Cuxhaven, mit der Bahn zurück",  # Rad und Bus passen nicht zusammen
    ):
        assert wants_rail_only(prompt(text)), text
    for text in (
        "Wanderung, Anreise mit der Bahn",
        "Radtour, zurück mit Bus oder Bahn",
        "Radtour, zurück mit öffentlichen Verkehrsmitteln",
    ):
        assert not wants_rail_only(prompt(text)), text


def test_plan_without_bus_when_only_rail_is_wanted() -> None:
    leg = {"from_stop": "A", "to_stop": "B", "departure": "2026-12-18T16:22", "arrival": "2026-12-18T17:00"}
    journey = {
        "departure": leg["departure"], "arrival": leg["arrival"], "duration_minutes": 38, "transfers": 1,
        "legs": [leg | {"line": "RB33"}, leg | {"line": "Bus 440"}],
    }  # fmt: skip
    plan = AdventurePlan.model_validate(make_plan() | {"return_journey": journey})
    with pytest.raises(ModelRetry, match="Bus 440"):
        check_journeys_searched(SimpleNamespace(messages=prompt("Radtour, mit der Bahn zurück")), plan)


OLDENBURG = {"name": "Oldenburg", "lat": 53.148, "lon": 8.213}
LEER = {"name": "Leer", "lat": 53.233, "lon": 7.457}


def leer_context() -> Any:
    """Bahnabfrage Leer → Oldenburg sowie Routen hin, zurück und als Rundtour."""
    connection = {"departure": "2026-12-19T16:30", "arrival": "2026-12-19T17:39"}
    args = {
        f"{side}_{key}": place[key]
        for side, place in (("from", LEER), ("to", OLDENBURG))
        for key in ("name", "lat", "lon")
    }
    there, back = [[53.148, 8.213], [53.233, 7.457]], [[53.233, 7.457], [53.148, 8.213]]
    return SimpleNamespace(
        messages=[
            *prompt("Mit dem Rad nach Leer, dort übernachten und am Folgetag mit der Bahn zurück"),
            ModelResponse(parts=[ToolCallPart("find_train_connections", args, tool_call_id="t")]),
            ModelRequest(
                parts=[ToolReturnPart("find_train_connections", {"connections": [connection]}, tool_call_id="t")]
            ),
        ],
        deps=SimpleNamespace(routes={"r-hin": there, "r-zurueck": back, "r-rund": there + back}),
    )


def leer_tour(last_end: dict[str, Any], last_km: float, *route_ids: str, journey: bool = True) -> AdventurePlan:
    plan = make_plan(days=2, accommodation="hotel") | {
        "transport": "cycling", "start": OLDENBURG, "destination": LEER, "route_ids": list(route_ids),
    }  # fmt: skip
    plan["stages"][0] |= {"start": OLDENBURG, "end": LEER, "distance_km": 60.1}
    plan["stages"][1] |= {"start": LEER, "end": last_end, "distance_km": last_km}
    if journey:
        times = {"departure": "2026-12-19T16:30", "arrival": "2026-12-19T17:39"}
        leg = times | {"line": "IC56", "from_stop": "Leer(Ostfriesl)", "to_stop": "Oldenburg(Oldb) Hbf"}
        plan["return_journey"] = times | {"duration_minutes": 69, "transfers": 0, "legs": [leg]}
    return AdventurePlan.model_validate(plan)


@pytest.mark.parametrize("walk_km", [0, 0.6])
def test_train_return_day_is_not_a_stage(walk_km: float) -> None:
    """Abenteuer 300 und 301: Rückreisetag als Etappe "Leer → Oldenburg, 0 km" führte zum Abbruch."""
    ctx = leer_context()
    plan = leer_tour(OLDENBURG, walk_km, "r-hin")
    with pytest.raises(ModelRetry):
        check_stage_distances(plan)
    fixed = rest_on_return_day(ctx, plan)
    assert (fixed.stages[1].start.name, fixed.stages[1].end.name, fixed.stages[1].distance_km) == ("Leer", "Leer", 0)
    check_return_by_train(ctx, fixed)
    check_stage_distances(fixed)
    check_tour_complete(ctx, fixed)
    # Wohnort als Ziel eingetragen: Die Tour endet trotzdem in Leer
    home = plan.model_copy(update={"destination": plan.start})
    assert rest_on_return_day(ctx, home).destination.name == "Leer"


def test_missing_stage_distance_is_still_rejected() -> None:
    """Ohne passende Bahnrückreise bleibt eine Etappe mit 0 km ein Fehler."""
    ctx = leer_context()
    without_train = leer_tour(OLDENBURG, 0, "r-hin", journey=False)
    elsewhere = leer_tour({"name": "Emden", "lat": 53.367, "lon": 7.206}, 0, "r-hin")
    for plan in (without_train, elsewhere):
        assert rest_on_return_day(ctx, plan) == plan
        with pytest.raises(ModelRetry):
            check_stage_distances(plan)


def test_no_ride_home_with_train_return() -> None:
    """Abenteuer 299 bis 301: Rückweg mit dem Rad geplant, obwohl die Rückreise mit der Bahn erfolgt."""
    ctx = leer_context()
    for plan in (
        leer_tour(OLDENBURG, 60.1, "r-hin", "r-zurueck"),
        leer_tour(LEER, 0, "r-rund"),
        leer_tour(LEER, 0, "r-zurueck"),
    ):
        with pytest.raises(ModelRetry, match="Die Tour endet in Leer"):
            check_return_by_train(ctx, plan)
    check_return_by_train(ctx, leer_tour(LEER, 0, "r-hin"))
    check_return_by_train(ctx, leer_tour(OLDENBURG, 60.1, "r-hin", "r-zurueck", journey=False))


def test_return_journey_not_before_last_day() -> None:
    """Abenteuer 305: Rückfahrt für den ersten statt den letzten Tourtag abgefragt."""
    plan = leer_tour(LEER, 0, "r-hin")
    first, last = plan.stages
    day = (
        first.model_copy(update={"date": dt.date(2026, 12, 18)}),
        last.model_copy(update={"date": dt.date(2026, 12, 19)}),
    )
    check_return_date(plan.model_copy(update={"stages": list(day)}))
    late = [day[0], day[1].model_copy(update={"date": dt.date(2026, 12, 20)})]
    with pytest.raises(ModelRetry, match="vor dem letzten Tourtag"):
        check_return_date(plan.model_copy(update={"stages": late}))


def test_planned_tour_is_not_answered_as_text() -> None:
    """Abenteuer 305: alles recherchiert, dann nur "Hier ist dein Abenteuerplan" als Text."""
    ctx = context(110, "Von Zuhause nach Cuxhaven mit Übernachtung in Bremerhaven")
    claim = TextAnswer(message="Hier ist dein Abenteuerplan mit der Radtour über Bremerhaven.")
    neutral = TextAnswer(message="Die Strecke ist 110 km lang.")
    with pytest.raises(ModelRetry, match="final_plan"):
        check_tour_as_text(ctx, claim)
    check_tour_as_text(ctx, neutral)  # nur eine Frage zur Strecke
    calls = [ToolCallPart(name, {}) for name in ("find_accommodation", "get_weather")]
    ctx.messages.append(ModelResponse(parts=calls))
    with pytest.raises(ModelRetry) as hint:
        check_tour_as_text(ctx, neutral)
    part = ToolReturnPart("answer_user", str(hint.value), tool_call_id="a", outcome="retried")
    ctx.messages.append(ModelRequest(parts=[part]))
    check_tour_as_text(ctx, neutral)  # einmal je Lauf
    with pytest.raises(ModelRetry):
        check_tour_as_text(ctx, claim)
    check_tour_as_text(SimpleNamespace(messages=prompt("Hallo")), claim)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Hunte- und Weserradweg", ["Hunteradweg", "Weserradweg"]),
        ("Hunte-, Weser- und Elbe-Radweg", ["Hunteradweg", "Weserradweg", "Elbe-Radweg"]),
        ("Hunte-Radweg und Weser-Radweg", ["Hunte-Radweg", "Weser-Radweg"]),
        ("Hunteradweg, Weserradweg", ["Hunteradweg", "Weserradweg"]),
        ("Radtour durch Geest und Moor", ["Radtour durch Geest und Moor"]),
        ("D1", ["D1"]),
    ],
)
def test_split_route_names(text: str, names: list[str]) -> None:
    assert split_route_names(text) == names


@pytest.mark.parametrize(
    ("given", "texts", "missing"),
    [
        ("Weserradweg", ["gerne entlang des Hunte- und Weserradwegs, mit"], ["Hunteradweg"]),
        ("Hunte-Radweg", ["auf Hunte- und Weser-Radweg"], ["Weser-Radweg"]),
        ("Weserradweg", ["auf dem Hunteradweg und Weserradweg"], ["Hunteradweg"]),
        ("Elberadweg", ["auf Hunte-, Weser- und Elberadweg"], ["Hunteradweg", "Weserradweg"]),
        ("Hunte-Radweg, Weserradweg", ["entlang des Hunte- und Weserradwegs"], []),
        ("Weserradweg", ["Hunte- und Weserradweg", "jetzt doch nur auf dem Weserradweg"], []),
        ("Weserradweg", ["Hunte- und Weserradweg", "bitte ein anderes Hotel"], ["Hunteradweg"]),
        ("Weserradweg", ["hin auf dem Hunteradweg und zurück auf dem Weserradweg"], []),
        ("Weserradweg", ["Hunte- oder Weserradweg"], []),
        ("Elberadweg", ["entlang des Hunte- und Weserradwegs"], []),
        ("Weserradweg", [], []),
    ],
)
def test_missing_route_names(given: str, texts: list[str], missing: list[str]) -> None:
    assert missing_route_names(given, texts) == missing


@pytest.mark.parametrize(
    ("texts", "way"),
    [
        (["Alpen-Radtour machen und die Via-Claudia-Augusta fahren. Starten in Augsburg"], "Via-Claudia-Augusta"),
        (["die Via Claudia Augusta von Augsburg", "Tag 2 bitte kürzer"], "Via Claudia Augusta"),
        (["gerne entlang des Hunte- und Weserradwegs, mit einer Übernachtung"], "Hunteradweg, Weserradweg"),
        (["auf dem Elberadweg. Der Elberadweg ist schön"], "Elberadweg"),
        (["auf dem Ostseeküsten-Radweg nach Kiel"], "Ostseeküsten-Radweg"),
        (["auf dem Rennsteig wandern"], "Rennsteig"),
        (["hin auf dem Hunteradweg und zurück auf dem Weserradweg"], None),
        (["auf dem Elberadweg", "bitte doch nicht auf dem Radweg"], None),
        (["nach Hamburg, aber ohne Elberadweg"], None),
        (["mit dem Rad via Bremen nach Hamburg, möglichst auf Radwegen"], None),
        (["auf einem Radfernweg oder einer Fahrradroute"], None),
        (["Treffpunkt am Bahnsteig, dann auf einem Radweg"], None),
        ([], None),
    ],
)
def test_named_way(texts: list[str], way: str | None) -> None:
    assert named_way(texts) == way


async def test_no_train_search_within_town() -> None:
    """Abenteuer 302, 305 und 306: Züge von Oldenburg zur Wohnadresse in Oldenburg."""
    deps = SimpleNamespace(settings=get_settings(), train_queries={}, today=dt.date(2026, 12, 17))
    ctx: Any = SimpleNamespace(deps=deps, messages=[])
    result = await find_train_connections(
        ctx, "Oldenburg", 53.138975, 8.214602, "Zuhause", 53.148252, 8.213307, dt.date(2026, 12, 18)
    )
    assert "keine Bahn" in result["error"] and not deps.train_queries


async def test_return_train_not_on_first_day_with_overnight() -> None:
    """Abenteuer 305: Rückfahrt trotz Übernachtung für den Starttag abgefragt; der Hinweis kommt einmal."""
    start = dt.date(2026, 12, 18)
    deps: Any = SimpleNamespace(
        settings=SimpleNamespace(transit_api_url=""), train_queries={}, today=dt.date(2026, 12, 17),
        tour_start=start, return_date_hinted=False,
    )  # fmt: skip
    geocoded = ToolReturnPart("geocode", [{"name": "Oldenburg", "lat": 53.148, "lon": 8.213}], tool_call_id="g")
    ctx: Any = SimpleNamespace(
        deps=deps,
        messages=[*prompt("Nach Leer, dort übernachten, zurück mit der Bahn"), ModelRequest(parts=[geocoded])],
    )
    leer, home = (LEER["lat"], LEER["lon"]), (OLDENBURG["lat"], OLDENBURG["lon"])
    assert returns_on_first_day(ctx, leer, home, start)
    assert not returns_on_first_day(ctx, home, leer, start)  # Anreise
    assert not returns_on_first_day(ctx, leer, home, start + dt.timedelta(days=1))
    day_trip = SimpleNamespace(deps=deps, messages=[*prompt("Nach Leer und zurück"), ctx.messages[1]])
    assert not returns_on_first_day(day_trip, leer, home, start)  # type: ignore[arg-type]
    deps.return_date_hinted = True
    assert not returns_on_first_day(ctx, leer, home, start)


@respx.mock
async def test_return_train_is_searched_on_last_day() -> None:
    """Abenteuer 325: Steht die Dauer fest, sucht das Tool gleich am letzten Tourtag statt den Aufruf abzulehnen."""
    start = dt.date(2026, 12, 18)
    api = respx.get("https://transit.test/plan").respond(json=TRANSIT_OK)
    async with httpx.AsyncClient() as http:
        deps: Any = SimpleNamespace(
            settings=SimpleNamespace(transit_api_url="https://transit.test/plan", nominatim_user_agent="test"),
            http=http, train_queries={}, today=dt.date(2026, 12, 17), tour_start=start, return_date_hinted=False,
        )  # fmt: skip
        geocoded = ToolReturnPart("geocode", [{"name": "Oldenburg", "lat": 53.148, "lon": 8.213}], tool_call_id="g")
        ctx: Any = SimpleNamespace(
            deps=deps, messages=[*prompt("Nach Leer mit einer Übernachtung"), ModelRequest(parts=[geocoded])]
        )
        args = ("Leer", LEER["lat"], LEER["lon"], "Oldenburg", OLDENBURG["lat"], OLDENBURG["lon"])
        result = await find_train_connections(ctx, *args, start)
        assert "error" not in result and result["connections"]
        assert result["searched_date"] == "2026-12-19" and "2026-12-19" in result["date_note"]
        assert api.calls.last.request.url.params["time"].startswith("2026-12-19")
        await find_train_connections(ctx, *args, dt.date(2026, 12, 19))  # richtiger Tag: aus dem Lauf beantwortet
    assert api.call_count == 1
    assert [query["date"] for query in deps.train_queries.values()] == [dt.date(2026, 12, 19)]


def test_tour_days() -> None:
    assert tour_days(prompt("mit einer Übernachtung in Bremerhaven")) == 2
    assert tour_days(prompt("mit zwei Übernachtungen")) == 3
    assert tour_days(prompt("dort übernachten")) is None
