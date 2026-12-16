"""Tagesdistanz und Dauer aus Nutzernachrichten, daraus berechnete Etappenenden und die Prüfungen des Plans dazu."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai import ModelMessage, ModelRequest, ModelRetry, ToolReturnPart, UserPromptPart

from app.agent.plan_schema import AdventurePlan
from app.agent.planner import check_daily_distance, check_journeys_searched, check_tour_complete
from app.agent.tools.stages import DailyDistance, parse_daily_distance, parse_days, suggested_stops
from app.agent.tools.transit import wants_rail_only
from tests.test_agent import make_plan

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
