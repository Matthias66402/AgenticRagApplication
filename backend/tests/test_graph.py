"""LangGraph-Steuerung (app.agent.graph) und Runner mit geskriptetem Modell statt echtem LLM."""

import datetime as dt
import json
import socket
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx
import pytest
import respx
from pydantic_ai import ModelMessage, ModelResponse, ModelRetry
from pydantic_ai.exceptions import ModelRateLimitError, ModelTimeoutError, UsageLimitExceeded
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel

from app.agent.deps import AgentDeps
from app.agent.graph import (
    INTERNAL_MESSAGE,
    NETWORK_ERROR_MESSAGE,
    OFF_TOPIC_MESSAGE,
    planner_graph,
    weather_days,
    weather_queries,
)  # fmt: skip
from app.agent.intake import Prefetch, conversation_context, intake_agent, intake_prompt, plan_prefetch
from app.agent.plan_schema import TransportMode
from app.agent.planner import failed_check, planner_agent
from app.agent.runner import RunOutcome, run_planner
from app.agent.tools import geocode as geocode_module
from app.api.chat import trace_metadata
from app.config import get_settings
from app.db import SessionLocal
from tests.test_agent import RESEARCH, WEATHER, make_plan, scripted_model

pytestmark = pytest.mark.usefixtures("fake_weather")

QUESTION = ("ask_user", {"question": "Wo startest Du?", "missing_fields": ["start"]})


@pytest.fixture
async def deps() -> AsyncIterator[AgentDeps]:
    async with httpx.AsyncClient() as http:
        yield AgentDeps(settings=get_settings(), http=http, session_factory=SessionLocal, user_name="Test")


async def collect(
    message: str, deps: AgentDeps, history: list[Any] | None = None
) -> tuple[list[dict[str, Any]], RunOutcome]:
    outcome = RunOutcome()
    events = [event async for event in run_planner(message, history or [], deps, outcome)]
    return events, outcome


async def visited_nodes(deps: AgentDeps, message: str = "Hallo") -> list[str]:
    updates = planner_graph.astream({"message": message, "history_json": []}, context=deps, stream_mode="updates")
    return [node async for update in updates for node in update]


@pytest.mark.parametrize(
    ("step", "node"),
    [
        (QUESTION, "finish_question"),
        (("answer_user", {"message": "Gern geschehen."}), "finish_answer"),
    ],
)
async def test_graph_routes_by_output(deps: AgentDeps, step: tuple[str, dict[str, Any]], node: str) -> None:
    with planner_agent.override(model=scripted_model(step)):
        assert await visited_nodes(deps) == ["intake", "planner", node]


async def test_graph_routes_errors(deps: AgentDeps) -> None:
    async def fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError("Anbieter nicht erreichbar")
        yield ""  # pragma: no cover

    with planner_agent.override(model=FunctionModel(stream_function=fail)):
        assert await visited_nodes(deps) == ["intake", "planner", "finish_error"]


async def test_runner_streams_events_and_fills_outcome(deps: AgentDeps) -> None:
    model = scripted_model(
        ("estimate_hiking_time", {"distance_km": 12, "ascent_m": 300}),
        "Ich frage kurz nach.",  # Text statt Output-Tool → PydanticAI verlangt ein Output-Tool
        QUESTION,
    )
    with planner_agent.override(model=model):
        events, outcome = await collect("Wanderung morgen", deps)

    types = [e["type"] for e in events]
    assert types[:2] == ["tool_call", "tool_result"]
    assert "token" in types and "error" not in types
    assert outcome.text == "Ich frage kurz nach."
    [call] = outcome.tool_calls
    assert call["tool"] == "estimate_hiking_time" and call["args"] == {"distance_km": 12, "ascent_m": 300}
    assert call["id"] == events[0]["id"] and call["failed"] is False
    assert call["result"] == events[1]["result"] != ""
    assert outcome.question is not None and outcome.question.question == "Wo startest Du?"
    assert outcome.plan is None and outcome.answer is None and outcome.error is None
    assert outcome.history_json and outcome.history_json[0]["kind"] == "request"


async def test_runner_continues_history(deps: AgentDeps) -> None:
    with planner_agent.override(model=scripted_model(QUESTION)):
        _, first = await collect("Wanderung morgen", deps)
    with planner_agent.override(model=scripted_model(("answer_user", {"message": "  Alles klar.  "}))):
        _, second = await collect("Ab Garmisch", deps, first.history_json)
    assert second.answer == "Alles klar."
    assert second.history_json is not None and len(second.history_json) > len(first.history_json or [])


async def test_runner_reports_agent_errors(deps: AgentDeps) -> None:
    async def fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError("Anbieter nicht erreichbar")
        yield ""  # pragma: no cover

    with planner_agent.override(model=FunctionModel(stream_function=fail)):
        events, outcome = await collect("Hallo", deps)
    assert events == [{"type": "error", "message": "Fehler bei der Planung: RuntimeError: Anbieter nicht erreichbar"}]
    assert outcome.error == events[0]["message"]
    assert outcome.history_json is None
    assert trace_metadata(outcome)["outcome"] == "error" and trace_metadata(outcome)["error_kind"] == "other"


def dns_failure() -> Exception:
    """Wie ein Abbruch im Stream, dessen Ursache eine fehlgeschlagene Namensauflösung ist."""
    try:
        raise socket.gaierror(-3, "Temporary failure in name resolution")
    except socket.gaierror as cause:
        try:
            raise RuntimeError("Stream abgebrochen") from cause
        except RuntimeError as exc:
            return exc


@pytest.mark.parametrize(
    "error",
    [ModelTimeoutError("gpt-5-mini", "Request timed out."), dns_failure(), httpx.ConnectError("Verbindung abgelehnt")],
)
async def test_runner_reports_network_errors_clearly(deps: AgentDeps, error: Exception) -> None:
    """Statt "Request timed out" ein Hinweis auf die Verbindung (Sprachmodell und Tools scheitern dann gemeinsam)."""

    async def fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise error
        yield ""  # pragma: no cover

    with planner_agent.override(model=FunctionModel(stream_function=fail)):
        events, outcome = await collect("Hallo", deps)
    assert events == [{"type": "error", "message": NETWORK_ERROR_MESSAGE}]
    assert outcome.error == NETWORK_ERROR_MESSAGE and outcome.error_kind == "network"


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (ModelRateLimitError("gpt-5-mini", "Rate limit reached"), "rate_limit"),
        (UsageLimitExceeded("The next request would exceed the request_limit of 40"), "usage_limit"),
    ],
)
async def test_runner_reports_error_kind(deps: AgentDeps, error: Exception, kind: str) -> None:
    async def fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise error
        yield ""  # pragma: no cover

    with planner_agent.override(model=FunctionModel(stream_function=fail)):
        _, outcome = await collect("Hallo", deps)
    assert outcome.error and outcome.error_kind == kind


def test_trace_metadata_lists_failed_tools() -> None:
    """Ausfälle externer APIs fängt der Planer per Fallback ab; der Lauf zählt nicht als Fehler, die Tools stehen im Trace."""
    outcome = RunOutcome(
        answer="Hier Deine Route.",
        tool_calls=[
            {"id": "1", "tool": "plan_route", "failed": True},
            {"id": "2", "tool": "plan_route", "failed": False},
            {"id": "3", "tool": "get_weather", "failed": True},
            {"id": "4", "tool": "plan_route", "failed": True},
            {"id": "5", "tool": "geocode"},
        ],
    )
    assert trace_metadata(outcome) == {
        "outcome": "answer", "tool_calls": 5, "tool_errors": 3, "failed_tools": ["get_weather", "plan_route"],
        "validator_retries": 0, "retried_checks": [],
    }  # fmt: skip


async def test_validator_retries_are_named(deps: AgentDeps) -> None:
    """Plan ohne Wetter-Zusammenfassung: check_weather schickt ihn zurück, der Retry steht im Trace."""
    without = make_plan() | {"weather_summary": None}
    steps = (("research_knowledge", RESEARCH), WEATHER, ("final_plan", without), ("final_plan", make_plan()))
    with planner_agent.override(model=scripted_model(*steps)):
        _, outcome = await collect("Wanderung", deps)
    assert outcome.plan is not None and outcome.validator_retries == ["check_weather"]
    metadata = trace_metadata(outcome)
    assert metadata["validator_retries"] == 1 and metadata["retried_checks"] == ["check_weather"]


def test_failed_check_names_innermost_check() -> None:
    """Verschachtelte Prüfungen (check_train_trip → check_access) zählen unter der innersten."""

    def check_outer() -> None:
        check_inner()

    def check_inner() -> None:
        raise ModelRetry("zu weit")

    try:
        check_outer()
    except ModelRetry as exc:
        assert failed_check(exc) == "check_inner"
    assert failed_check(ModelRetry("ohne Traceback")) == "unknown"


GARMISCH = {
    "display_name": "Garmisch-Partenkirchen",
    "lat": "47.49",
    "lon": "11.09",
    "category": "place",
    "type": "town",
}


def intake_finds(
    *places: dict[str, Any],
    research: dict[str, Any] | None = None,
    start_date: str | None = None,
    topic: str = "outdoor",
) -> Any:
    output = {"places": list(places), "research": research, "start_date": start_date, "topic": topic}
    return intake_agent.override(model=TestModel(custom_output_args=output))


def test_planner_note_for_start_date() -> None:
    assert Prefetch().planner_note() is None
    note = Prefetch(start_date=dt.date(2026, 11, 10)).planner_note()
    assert note is not None and "Startdatum 2026-11-10 (Dienstag)" in note and "keine Dauer" in note


async def test_intake_note_reaches_planner_instructions_only(deps: AgentDeps) -> None:
    """Der Hinweis zum Startdatum steht in den Anweisungen dieses Laufs, nicht in der Nutzernachricht."""
    seen: list[str | None] = []

    async def planner_step(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        seen.append(info.instructions)
        yield {0: DeltaToolCall(name=QUESTION[0], json_args=json.dumps(QUESTION[1]))}

    with planner_agent.override(model=FunctionModel(stream_function=planner_step)):
        with intake_finds(start_date="2026-11-10"):
            _, outcome = await collect("Radtour in einer Woche", deps)
        with intake_finds():
            await collect("Ab Oldenburg", deps, outcome.history_json)
    assert seen[0] and "Vorab-Auswertung der aktuellen Nachricht" in seen[0] and "2026-11-10" in seen[0]
    assert seen[1] and "Vorab-Auswertung" not in seen[1]  # nur für die Nachricht, zu der er gehört
    # PydanticAI speichert Anweisungen je Anfrage mit (wie Datum und Profil); in Nutzernachrichten steht er nicht
    prompts = [p["content"] for m in outcome.history_json or [] for p in m["parts"] if p["part_kind"] == "user-prompt"]
    assert prompts == ["Radtour in einer Woche"]


@respx.mock
async def test_prefetched_places_are_in_planner_history(deps: AgentDeps) -> None:
    nominatim = respx.get(geocode_module.NOMINATIM_URL).respond(json=[GARMISCH])
    geocode_module._cache.clear()
    seen: dict[str, Any] = {}

    async def planner_step(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        seen["messages"] = messages
        seen["instructions"] = info.instructions
        yield {0: DeltaToolCall(name=QUESTION[0], json_args=json.dumps(QUESTION[1]))}

    with (
        intake_finds({"place_name": "Garmisch-Partenkirchen", "country_codes": "de"}),
        planner_agent.override(model=FunctionModel(stream_function=planner_step)),
    ):
        assert await visited_nodes(deps, "Wanderung ab Garmisch") == [
            "intake", "prefetch_geocode", "planner", "finish_question"
        ]  # fmt: skip
        events, outcome = await collect("Wanderung ab Garmisch", deps)

    assert nominatim.call_count == 1  # zweiter Lauf aus dem Cache
    # Der Planer sieht Nachricht, Vorab-Aufruf und Ergebnis, als hätte er geocode selbst aufgerufen
    kinds = [[p.part_kind for p in m.parts] for m in seen["messages"]]
    assert kinds == [["user-prompt"], ["tool-call"], ["tool-return"]]
    assert seen["messages"][0].parts[0].content == "Wanderung ab Garmisch"
    call, result = seen["messages"][1].parts[0], seen["messages"][2].parts[0]
    assert (call.tool_name, call.args, call.tool_call_id) == (
        "geocode",
        {"place_name": "Garmisch-Partenkirchen", "country_codes": "de"},
        result.tool_call_id,
    )
    assert result.content[0]["lat"] == 47.49
    assert seen["instructions"] and "Outdoor-Tourenplaner" in seen["instructions"]  # Anweisungen trotz fehlendem Prompt

    assert [e["type"] for e in events] == ["tool_call", "tool_result"]
    assert events[0]["tool"] == "geocode" and events[1]["failed"] is False
    assert [c["tool"] for c in outcome.tool_calls] == ["geocode"] and outcome.tool_calls[0]["result"]
    # Gespeicherter Verlauf: Nachricht genau einmal, danach Vorab-Aufruf und Rückfrage
    prompts = [p for m in outcome.history_json or [] for p in m["parts"] if p["part_kind"] == "user-prompt"]
    assert [p["content"] for p in prompts] == ["Wanderung ab Garmisch"]
    assert outcome.question is not None


@respx.mock
async def test_failed_prefetch_is_passed_to_planner(deps: AgentDeps) -> None:
    respx.get(geocode_module.NOMINATIM_URL).respond(status_code=503)
    geocode_module._cache.clear()
    with intake_finds({"place_name": "Nirgendwo-Vorab"}), planner_agent.override(model=scripted_model(QUESTION)):
        events, outcome = await collect("Tour ab Nirgendwo-Vorab", deps)
    assert events[1]["type"] == "tool_result" and events[1]["failed"] is True
    assert outcome.question is not None and outcome.error is None


async def test_intake_failure_falls_back_to_planner(deps: AgentDeps) -> None:
    async def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("Intake nicht erreichbar")

    with intake_agent.override(model=FunctionModel(fail)), planner_agent.override(model=scripted_model(QUESTION)):
        assert await visited_nodes(deps) == ["intake", "planner", "finish_question"]


async def test_off_topic_message_is_rejected_without_planner(deps: AgentDeps) -> None:
    """Fachfremde Nachricht: feste Absage, kein Planer-Lauf, Verlauf des Planers bleibt unverändert."""
    with (
        intake_finds({"place_name": "Afrika"}, topic="fachfremd"),
        planner_agent.override(model=scripted_model(QUESTION)),
    ):
        assert await visited_nodes(deps, "Wo leben Löwen?") == ["intake", "reject_off_topic"]
        events, outcome = await collect("Wo leben Löwen?", deps)
    assert events == []
    assert outcome.answer == OFF_TOPIC_MESSAGE and outcome.history_json is None and outcome.error is None
    assert outcome.rejected == "fachfremd" and trace_metadata(outcome)["outcome"] == "rejected"


async def test_internal_question_is_rejected_without_planner(deps: AgentDeps) -> None:
    """Frage nach Code bzw. Datenspeicherung: eigene feste Absage, kein Planer-Lauf (Abenteuer 196)."""
    message = "Wo werden die gesamten Daten gespeichert?"
    with intake_finds(topic="intern"), planner_agent.override(model=scripted_model(QUESTION)):
        assert await visited_nodes(deps, message) == ["intake", "reject_off_topic"]
        events, outcome = await collect(message, deps)
    assert events == []
    assert outcome.answer == INTERNAL_MESSAGE and outcome.history_json is None
    assert trace_metadata(outcome) == {
        "outcome": "rejected", "rejected": "intern", "tool_calls": 0, "tool_errors": 0, "failed_tools": [],
        "validator_retries": 0, "retried_checks": [],
    }  # fmt: skip


async def test_question_about_approach_reaches_planner(deps: AgentDeps) -> None:
    """Wie der Planer aus Nutzersicht vorgeht, beantwortet er selbst."""
    answer = ("answer_user", {"message": "Bei Fernwegen folge ich dem ausgeschilderten Verlauf aus OpenStreetMap."})
    with intake_finds(topic="smalltalk"), planner_agent.override(model=scripted_model(answer)):
        assert await visited_nodes(deps, "Wie wählst Du die Routen aus?") == ["intake", "planner", "finish_answer"]


async def test_answer_ending_with_colon_is_retried(deps: AgentDeps) -> None:
    """Kündigt die Antwort nur an ("… was wichtig ist:"), muss das Modell die vollständige Antwort ausgeben."""
    with planner_agent.override(
        model=scripted_model(
            ("answer_user", {"message": "Ich fasse kurz zusammen:"}), ("answer_user", {"message": "Fertig."})
        )
    ):
        _, outcome = await collect("Hallo", deps)
    assert outcome.answer == "Fertig."


async def test_announcement_instead_of_plan_is_retried(deps: AgentDeps) -> None:
    """ "Ich erstelle jetzt den Plan … ich melde mich" beendet den Lauf ohne Plan; das Modell muss liefern."""
    announcement = "Perfekt. Ich erstelle jetzt den detaillierten Tagesplan. Das dauert einen Moment; ich melde mich."
    with planner_agent.override(model=scripted_model(("answer_user", {"message": announcement}), QUESTION)):
        _, outcome = await collect("Keine Ruhetage", deps)
    assert outcome.answer is None and outcome.question is not None


@pytest.mark.parametrize(
    "summary",
    [
        "Ich erkläre kurz, wie ich Routen auswähle und welche technischen Prinzipien dahinterstehen.",
        "Erkläre kurz, wie Routen ausgewählt werden; gern mit einem konkreten Beispiel.",
        "Ich erkläre konkret, welche Daten und Regeln ich nutze, und zeige es an einem Beispiel.",
    ],
)
async def test_summary_instead_of_answer_is_retried(deps: AgentDeps, summary: str) -> None:
    """Nur eine Inhaltsangabe der Antwort (Abenteuer 196): Das Modell muss die Erklärung selbst ausgeben."""
    full = "Bei Fernwegen folge ich dem ausgeschilderten Verlauf, sonst berechnet ein Routing-Dienst die Strecke."
    with planner_agent.override(
        model=scripted_model(("answer_user", {"message": summary}), ("answer_user", {"message": full}))
    ):
        _, outcome = await collect("Wie wählst Du die Routen aus?", deps)
    assert outcome.answer == full


async def test_long_explanation_starting_with_announcement_is_accepted(deps: AgentDeps) -> None:
    explanation = (
        "Ich erkläre kurz, wie ich vorgehe: " + "Ich suche die Orte in OpenStreetMap und plane die Route. " * 8
    )
    with planner_agent.override(model=scripted_model(("answer_user", {"message": explanation}))):
        _, outcome = await collect("Wie wählst Du die Routen aus?", deps)
    assert outcome.answer == explanation.strip()


def test_intake_context_from_history(deps: AgentDeps) -> None:
    history = [
        {"kind": "request", "parts": [{"part_kind": "user-prompt", "content": "Wanderung morgen"}]},
        {"kind": "response", "parts": [
            {"part_kind": "tool-call", "tool_name": "geocode", "args": {"place_name": "Garmisch-Partenkirchen"}},
            {"part_kind": "tool-call", "tool_name": "ask_user", "args": {"question": "Wohin soll es gehen?"}},
        ]},
    ]  # fmt: skip
    context = conversation_context(history)
    assert context.user_messages == ["Wanderung morgen"] and context.question == "Wohin soll es gehen?"
    assert context.geocoded == {"garmisch-partenkirchen"}
    deps.home = "Nelkenstraße 10, 26121 Oldenburg"
    prompt = intake_prompt("Nach Mittenwald", context, deps)
    assert "Wohnadresse: Nelkenstraße 10" in prompt and "Letzte Rückfrage des Planers: Wohin" in prompt
    assert prompt.endswith("NEUE Nachricht: Nach Mittenwald")


GEOCODED_AND_RESEARCHED = [{"kind": "response", "parts": [
    {"part_kind": "tool-call", "tool_name": "geocode", "args": {"place_name": "Garmisch-Partenkirchen"}},
    {"part_kind": "tool-call", "tool_name": "research_knowledge", "args": RESEARCH},
]}]  # fmt: skip


async def test_prefetch_skips_what_history_already_has(deps: AgentDeps) -> None:
    found = ({"place_name": "garmisch-partenkirchen"}, {"place_name": "Mittenwald"}, {"place_name": " Mittenwald "})
    with intake_finds(*found, research=RESEARCH):
        prefetch = await plan_prefetch("Weiter nach Mittenwald", GEOCODED_AND_RESEARCHED, deps)
    assert [p.place_name for p in prefetch.places] == ["Mittenwald"]
    assert prefetch.research is None  # Recherche steht schon im Verlauf
    with intake_finds(research=RESEARCH):
        prefetch = await plan_prefetch("Wanderung ab Garmisch", [], deps)
    assert prefetch.research is not None and prefetch.research.transport == TransportMode.hiking


async def test_prefetch_research_after_questions_about_approach(deps: AgentDeps) -> None:
    """Abenteuer 196: Recherchen bei Fragen zur Routenwahl ersetzen nicht die Recherche für die erste Tour."""
    history = [
        {"kind": "request", "parts": [{"part_kind": "user-prompt", "content": "Wie wählst Du die Routen aus?"}]},
        {"kind": "response", "parts": [
            {"part_kind": "tool-call", "tool_name": "research_knowledge", "args": {"region": "Europa", "transport": "hiking"}},
            {"part_kind": "tool-call", "tool_name": "answer_user", "args": {"message": "Bei Fernwegen …"}},
        ]},
    ]  # fmt: skip
    with intake_finds(research=RESEARCH):
        prefetch = await plan_prefetch("Wanderung ab Garmisch", history, deps)
    assert prefetch.research is not None


@respx.mock
async def test_prefetched_research_satisfies_planner(deps: AgentDeps) -> None:
    """Geocoding und Recherche laufen parallel vor dem Planer; der Plan besteht den Validator, ohne dass der Planer
    selbst recherchiert."""
    respx.get(geocode_module.NOMINATIM_URL).respond(json=[GARMISCH])
    geocode_module._cache.clear()
    seen: dict[str, Any] = {}

    async def planner_step(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        seen["messages"] = messages
        if len(messages) == 3:  # Prompt, vorab ausgeführte Aufrufe und deren Ergebnisse
            yield {0: DeltaToolCall(name=WEATHER[0], json_args=json.dumps(WEATHER[1]))}
        else:
            yield {0: DeltaToolCall(name="final_plan", json_args=json.dumps(make_plan()))}

    with (
        intake_finds({"place_name": "Garmisch-Partenkirchen"}, research=RESEARCH),
        planner_agent.override(model=FunctionModel(stream_function=planner_step)),
    ):
        nodes = await visited_nodes(deps, "Tageswanderung ab Garmisch morgen")
        events, outcome = await collect("Tageswanderung ab Garmisch morgen", deps)

    assert len(nodes) == 5 and nodes[0] == "intake" and nodes[-2:] == ["planner", "finish_plan"]  # Planer nur einmal
    assert sorted(nodes[1:3]) == ["prefetch_geocode", "prefetch_research"]  # parallel, Reihenfolge beliebig
    # Feste Reihenfolge im Verlauf: Orte vor Recherche
    call_names = [p.tool_name for p in seen["messages"][1].parts]
    assert call_names == ["geocode", "research_knowledge"]
    research_call = seen["messages"][1].parts[1]
    assert research_call.args == {"region": "Garmisch", "transport": "hiking"}  # JSON wie vom Modell
    assert outcome.plan is not None and outcome.error is None
    assert sorted(c["tool"] for c in outcome.tool_calls) == ["geocode", "get_weather", "research_knowledge"]
    assert {e["type"] for e in events} == {"tool_call", "tool_result"}


async def test_runner_keeps_partial_outcome_when_client_disconnects(deps: AgentDeps) -> None:
    model = scripted_model("Moment …", QUESTION)
    with planner_agent.override(model=model):
        outcome = RunOutcome()
        async with aclosing(run_planner("Hallo", [], deps, outcome)) as events:
            async for event in events:
                assert event["type"] == "token"
                break
    assert outcome.text.startswith("Moment")
    assert outcome.question is None and outcome.history_json is None and outcome.error is None


@pytest.mark.parametrize(
    ("text", "start", "overnight", "days"),
    [
        ("dreitägige Radtour", dt.date(2026, 12, 18), True, 3),
        ("mit einer Übernachtung in Bremerhaven", dt.date(2026, 12, 18), True, 2),
        ("Tagestour nach Leer", dt.date(2026, 12, 18), False, 1),
        ("täglich 65 - 75km", dt.date(2026, 12, 18), True, 6),  # bis zum Ende der Vorhersage (23.12.)
        ("täglich 65 - 75km", dt.date(2026, 12, 23), True, 2),
        ("täglich 65 - 75km", dt.date(2027, 7, 15), True, 7),  # Klimawerte
        ("drei Wochen nach Rom", dt.date(2027, 7, 15), True, 14),
    ],
)
def test_weather_days(text: str, start: dt.date, overnight: bool, days: int) -> None:
    assert weather_days([text], start, dt.date(2026, 12, 17), overnight) == days


def test_weather_queries_only_for_new_tours() -> None:
    """Wetter vorab am ersten und letzten Ort, aber nicht bei Bahnauskunft, ohne Startdatum oder ohne Treffer."""
    today, start = dt.date(2026, 12, 17), dt.date(2026, 12, 18)

    def found(lat: float, lon: float) -> Any:
        return {"tool_call_id": "g", "tool_name": "geocode", "args": {}, "result": [{"lat": lat, "lon": lon}]}

    def state(**prefetch: Any) -> Any:
        return {"message": "Mit einer Übernachtung", "prefetch": Prefetch.model_validate(prefetch)}

    research = {"region": "Oldenburg", "transport": "cycling", "accommodation_type": "hotel"}
    tour = state(research=research, start_date=start)
    oldenburg, leer, nearby = found(53.148, 8.213), found(53.233, 7.457), found(53.14, 8.21)
    queries = weather_queries(tour, [oldenburg, leer], today)
    assert [(q.lat, q.lon, q.start_date, q.days) for q in queries] == [
        (53.148, 8.213, start, 2), (53.233, 7.457, start, 2),
    ]  # fmt: skip
    assert len(weather_queries(tour, [oldenburg, nearby], today)) == 1  # Rundtour
    failed = oldenburg | {"result": {"error": "nicht erreichbar"}}
    assert weather_queries(tour, [failed], today) == []
    assert weather_queries(state(start_date=start), [oldenburg, leer], today) == []  # Bahnauskunft
    assert weather_queries(state(research=research), [oldenburg], today) == []
    assert weather_queries(state(research=research, start_date="2026-12-01"), [oldenburg], today) == []


@respx.mock
async def test_prefetched_weather_satisfies_planner(deps: AgentDeps, monkeypatch: pytest.MonkeyPatch) -> None:
    """Der Plan geht ohne eigenen get_weather-Aufruf und ohne Zurückweisung durch check_weather durch."""
    respx.get(geocode_module.NOMINATIM_URL).respond(json=[GARMISCH])
    geocode_module._cache.clear()

    async def researched(*_: Any, **__: Any) -> dict[str, Any]:
        return {"region_notes": ["Testregion"], "queries": ["a", "b"], "documents": ["Testquelle"]}

    monkeypatch.setattr("app.agent.graph.research_knowledge", researched)
    plan = make_plan()
    with (
        intake_finds(
            {"place_name": "Garmisch-Partenkirchen", "country_codes": "de"},
            research={"region": "Garmisch", "transport": "hiking", "accommodation_type": None, "extra_topic": None},
            start_date=plan["start_date"],
        ),
        planner_agent.override(model=scripted_model(("final_plan", plan))),
    ):
        _, outcome = await collect("Tageswanderung morgen ab Garmisch", deps)
    assert outcome.error is None and outcome.plan is not None
    assert outcome.validator_retries == []
    weather = next(call for call in outcome.tool_calls if call["tool"] == "get_weather")
    assert weather["args"] == {"lat": 47.49, "lon": 11.09, "start_date": plan["start_date"], "days": 1}
    assert weather["failed"] is False
    assert sorted(call["tool"] for call in outcome.tool_calls) == ["geocode", "get_weather", "research_knowledge"]
