import json
from typing import Any

import httpx
import pytest
from pydantic_ai import (
    ModelRequest,
    ModelResponse,
    RequestUsage,
    RetryFeedbackPart,
    RetryInfo,
    ToolCallPart,
    ToolReturnPart,
)  # fmt: skip

from app.agent.deps import AgentDeps
from app.agent.plan_schema import AdventurePlan, ClarificationQuestion, TextAnswer
from app.agent.planner import planner_agent
from app.config import get_settings
from app.evaluation.planner import (
    CASES_FILE,
    OUTPUT_NAMES,
    CaseRun,
    check_output,
    covered_seconds,
    measure,
    measure_usage,
    phase_seconds,
    run_case,
    summarize,
    tool_time_stats,
)  # fmt: skip
from tests.test_agent import RESEARCH, WEATHER, make_plan, scripted_model

pytestmark = pytest.mark.usefixtures("fake_weather")


def deps(routes: dict[str, Any] | None = None) -> AgentDeps:
    return AgentDeps(settings=get_settings(), http=None, session_factory=None, user_name="Test", routes=routes or {})  # type: ignore[arg-type]


def call(tool: str, model: str = "gpt-5-mini") -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(tool, {})], usage=RequestUsage(input_tokens=100, output_tokens=10), model_name=model
    )


def test_plan_checks() -> None:
    case = {"id": "t", "expected_output": "final_plan", "transport": "hiking", "duration_days": 2}
    data = make_plan(days=2, accommodation="hut") | {"route_ids": ["r-1"], "safety_notes": []}
    data["stages"][0]["accommodation"] = {"name": "Meilerhütte", "type": "hut", "lat": 47.4, "lon": 11.1}
    plan = AdventurePlan.model_validate(data)
    found = ModelRequest(parts=[ToolReturnPart("find_accommodation", {"results": [{"name": "Meilerhütte"}]})])
    research = ModelRequest(parts=[ToolReturnPart("research_knowledge", {"queries": ["Harz", "Ausrüstung"]})])
    messages = [call("research_knowledge"), found, research]

    checks = check_output(case, plan, messages, deps({"r-1": []}))

    assert checks.pop("packing_and_safety") is False  # keine safety_notes
    assert all(checks.values()), checks
    # Nur eine Suche des Recherche-Agenten statt der beiden Pflichtsuchen
    single = ModelRequest(parts=[ToolReturnPart("research_knowledge", {"queries": ["Harz"]})])
    assert check_output(case, plan, [found, single], deps({"r-1": []}))["knowledge_searches"] is False


def test_via_check() -> None:
    case = {"expected_output": "final_plan", "via": {"lat": 51.7991, "lon": 10.6156, "km": 1.0}}
    routes = {
        "over": [[51.869, 10.683], [51.7991, 10.6156], [51.765, 10.660]],
        "past": [[51.869, 10.683], [51.765, 10.660]],
    }
    for route_id, expected in (("over", True), ("past", False)):
        plan = AdventurePlan.model_validate(make_plan() | {"route_ids": [route_id]})
        assert check_output(case, plan, [], deps(routes))["via"] is expected


def test_doubled_share() -> None:
    case = {"expected_output": "final_plan", "max_doubled_share": 0.2}
    square = [[53.0, 8.0], [53.0, 8.1], [53.1, 8.1], [53.1, 8.0], [53.0, 8.0]]
    routes = {"loop": square, "back": [*square[:3], *square[1::-1]], "one-way": square[:3], "home": square[2:]}

    def check(*route_ids: str) -> bool:
        plan = AdventurePlan.model_validate(make_plan() | {"route_ids": list(route_ids)})
        return check_output(case, plan, [], deps(routes))["doubled_share"]

    assert check("loop")
    assert check("one-way", "home")  # Hin- und Rückweg als zwei Routen
    assert not check("back")  # derselbe Weg zurück
    assert not check("one-way")  # keine Rundtour
    assert not check()


def test_route_length() -> None:
    """Gemessen an der Route, nicht an den Etappenwerten des Modells: 0,1° Breite sind rund 11,1 km."""
    routes = {"out": [[53.0, 8.0], [53.1, 8.0]], "back": [[53.1, 8.0], [53.0, 8.0]], "far": [[50.0, 8.0], [50.1, 8.0]]}

    def check(limits: list[float], *route_ids: str) -> bool:
        plan = AdventurePlan.model_validate(make_plan() | {"route_ids": list(route_ids)})
        case = {"expected_output": "final_plan", "distance_km": limits}
        return check_output(case, plan, [], deps(routes))["distance_km"]

    assert check([20, 25], "out", "back")
    assert check([10, 12], "out", "out")  # doppelt genannt zählt einmal
    assert check([20, 25], "out", "far")  # Lücke zwischen den Routen zählt nicht
    assert not check([50, 70], "out", "back")
    assert not check([1, 70])

    # Der Wert des Routers gilt vor der (vereinfachten, etwas kürzeren) Geometrie
    result = {"route_id": "out", "distance_km": 50.0}
    routed = ModelRequest(parts=[ToolReturnPart("plan_route", result, tool_call_id="r")])
    plan = AdventurePlan.model_validate(make_plan() | {"route_ids": ["out"]})
    case = {"expected_output": "final_plan", "distance_km": [50, 70]}
    assert check_output(case, plan, [routed], deps(routes))["distance_km"]


def test_other_outputs() -> None:
    assert check_output({"expected_output": "ask_user"}, ClarificationQuestion(question="Wohin?"), [], deps()) == {
        "output_type": True
    }
    answer = TextAnswer(message="Die schnellste Verbindung …")
    case = {"expected_output": "answer_user", "train_query": True}
    assert check_output(case, answer, [call("geocode")], deps()) == {"output_type": True, "train_query": False}
    assert check_output({"expected_output": "answer_user"}, answer, [call("geocode")], deps()) == {"output_type": True}
    case = {"expected_output": "answer_user", "no_tools": True}
    assert check_output(case, answer, [call("answer_user")], deps()) == {"output_type": True, "no_tools": True}
    assert check_output(case, answer, [call("research_knowledge")], deps())["no_tools"] is False


def test_measure_and_summarize() -> None:
    run = CaseRun(id="t", run=1)
    # Retry eines Tool-Aufrufs und Retry der Ausgabe (z. B. abgelehnter Plan) zählen beide
    tool_retry = ToolReturnPart(
        "geocode", "Ort nicht gefunden", "c-1", outcome="retried", retry=RetryInfo(cause="model_retry")
    )
    output_retry = RetryFeedbackPart("Etappe zu lang", retry=RetryInfo(cause="model_retry"))
    measure(run, [call("geocode"), ModelRequest(parts=[tool_retry, output_retry]), call("geocode")])
    assert run.tool_calls == {"geocode": 2} and run.retries == 2
    assert [c["tool"] for c in run.calls] == ["geocode", "geocode"]
    assert run.feedback and "Etappe zu lang" in run.feedback[-1]
    # Aufwand aus den aufgezeichneten Antworten aller Agenten, z. B. auch des Recherche-Agenten
    measure_usage(run, [call("geocode"), call("search_knowledge", "gpt-4.1-mini"), call("geocode")])
    assert (run.requests, run.input_tokens, run.output_tokens) == (3, 300, 30)
    assert run.requests_by_model == {"gpt-5-mini": 2, "gpt-4.1-mini": 1}

    run.checks = {"output_type": True}
    failed = CaseRun(id="t", run=2, error="Abbruch")
    summary = summarize([run, failed])
    assert (summary["runs"], summary["passed"], summary["errors"], summary["mean_requests"]) == (2, 1, 1, 1.5)
    assert summary["mean_requests_by_model"] == {"gpt-4.1-mini": 0.5, "gpt-5-mini": 1.0}


async def test_run_case_measures_planner_and_research() -> None:
    """Ganzer Fall über den Graphen mit geskripteten Modellen: Aufzeichnung umfasst auch den Recherche-Agenten."""
    case = {
        "id": "t",
        "message": "Wanderung ab Garmisch morgen",
        "expected_output": "final_plan",
        "transport": "hiking",
    }
    model = scripted_model(("research_knowledge", RESEARCH), WEATHER, ("final_plan", make_plan()))
    async with httpx.AsyncClient() as http:
        with planner_agent.override(model=model):
            run = await run_case(case, 1, http)
    assert run.error is None and run.output == "final_plan"
    assert run.tool_calls == {"research_knowledge": 1, "get_weather": 1, "final_plan": 1}
    # 3 Planer-Aufrufe (FunctionModel) + Intake (1) und Recherche-Agent (2: Suche + Zusammenfassung), beide TestModel
    assert run.requests_by_model == {"function::stream": 3, "test": 3}
    assert run.requests == 6
    # Zeiten: Dauer des Tool-Aufrufs (Ausgabe-Tools wie final_plan haben keine) und Ende der Graph-Knoten
    research, _, final = run.calls
    assert research["seconds"] >= 0 and "seconds" not in final
    assert list(run.node_done_seconds) == ["intake", "planner", "finish_plan"]
    assert run.node_done_seconds["intake"] <= run.node_done_seconds["planner"] <= run.seconds


async def test_aborted_run_keeps_tool_calls() -> None:
    """Bricht ein Tool den Lauf ab, zeigt der Bericht die Aufrufe bis dahin; der abgebrochene hat kein Ergebnis."""

    def crash(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("kaputt")

    case = {"id": "t", "message": "Wanderung ab Garmisch morgen", "expected_output": "final_plan"}
    model = scripted_model(
        ("estimate_hiking_time", {"distance_km": 15, "ascent_m": 600}),
        ("geocode", {"place_name": "Ort nur für den Abbruch-Test"}),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(crash)) as http:
        with planner_agent.override(model=model):
            run = await run_case(case, 1, http)
    assert run.error is not None and "kaputt" in run.error and not run.passed
    assert [c["tool"] for c in run.calls] == ["estimate_hiking_time", "geocode"]
    assert "result" in run.calls[0] and "result" not in run.calls[1]
    assert run.tool_calls == {"estimate_hiking_time": 1, "geocode": 1}


def test_tool_and_phase_times() -> None:
    run = CaseRun(id="t", run=1, seconds=30)
    run.calls = [
        {"tool": "geocode", "id": "pre_1", "seconds": 1.0},
        {"tool": "research_knowledge", "id": "pre_2", "seconds": 9.0},
        {"tool": "geocode", "id": "call_1", "seconds": 2.0},
        {"tool": "geocode", "id": "call_2", "seconds": 4.0},
        {"tool": "final_plan", "id": "call_3"},
    ]
    run.node_done_seconds = {"intake": 2.0, "prefetch_geocode": 3.5, "prefetch_research": 11.0, "planner": 29.0}
    assert phase_seconds(run) == {"intake": 2.0, "prefetch": 11.0, "planner": 18.0}
    stats = tool_time_stats([run])
    assert list(stats) == ["vorab:research_knowledge", "geocode", "vorab:geocode"]  # nach Summe absteigend
    assert stats["geocode"] == {"calls": 2, "mean_s": 3.0, "max_s": 4.0, "total_s": 6.0}
    summary = summarize([run])
    assert summary["mean_phase_seconds"] == {"intake": 2.0, "prefetch": 11.0, "planner": 18.0}
    assert summary["tool_seconds"]["vorab:geocode"]["calls"] == 1


def test_parallel_tool_time_counts_once() -> None:
    assert covered_seconds([(0, 4), (1, 3), (2, 5), (8, 9)]) == 6
    assert covered_seconds([]) == 0


def test_case_file_is_consistent() -> None:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))["cases"]
    assert len({c["id"] for c in cases}) == len(cases)
    assert all(c["message"].strip() and c["expected_output"] in OUTPUT_NAMES.values() for c in cases)
