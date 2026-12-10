"""Führt einen Chat-Durchlauf über den LangGraph-Graphen (app.agent.graph) aus und streamt UI-taugliche Events."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from app.agent.deps import AgentDeps
from app.agent.graph import USAGE_LIMITS, ErrorKind, PlannerState, planner_graph
from app.agent.plan_schema import AdventurePlan, ClarificationQuestion, TrainTripPlan

__all__ = ["USAGE_LIMITS", "RunOutcome", "run_planner"]


@dataclass
class RunOutcome:
    """Wird während des Streams befüllt und danach vom Aufrufer gespeichert."""

    plan: AdventurePlan | TrainTripPlan | None = None
    question: ClarificationQuestion | None = None
    # Antwort ohne Plan, inkl. der in diesem Lauf gefundenen Bahnverbindungen
    answer: str | None = None
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    history_json: list[Any] | None = None
    error: str | None = None
    error_kind: ErrorKind | None = None
    # Feste Absage ohne Planer (Knoten reject_off_topic): "fachfremd" bzw. "intern"
    rejected: str | None = None
    # Prüfungen der Planer-Ausgabe, die einen Retry auslösten (AgentDeps.validator_retries), je Retry ein Name
    validator_retries: list[str] = field(default_factory=list)

    @property
    def failed_tools(self) -> list[str]:
        """Tools, die ein Fehler-Ergebnis lieferten, je Name einmal. Der Planer arbeitet dann mit Fallback weiter,
        der Lauf zählt also nicht als Fehler; so werden Ausfälle externer APIs (ORS, Open-Meteo, Bahn) sichtbar."""
        return sorted({call["tool"] for call in self.tool_calls if call.get("failed")})


def _apply_state(state: PlannerState, outcome: RunOutcome) -> None:
    output = state.get("output")
    if isinstance(output, (AdventurePlan, TrainTripPlan)):
        outcome.plan = output
    elif isinstance(output, ClarificationQuestion):
        outcome.question = output
    outcome.answer = state.get("answer")
    outcome.history_json = state.get("new_history_json")
    outcome.error = state.get("error")
    outcome.error_kind = state.get("error_kind")
    if (prefetch := state.get("prefetch")) and prefetch.off_topic:
        outcome.rejected = prefetch.off_topic


async def run_planner(
    message: str, history_json: list[Any], deps: AgentDeps, outcome: RunOutcome
) -> AsyncIterator[dict[str, Any]]:
    """Streamt Events: token, tool_call, tool_result, error.

    Text und Tool-Aufrufe landen schon während des Streams im `outcome`, damit sie auch bei einem Abbruch durch den
    Client erhalten bleiben; Ergebnis und Verlauf erst nach dem letzten Graph-Schritt.
    """
    calls_by_id: dict[str, dict[str, Any]] = {}
    final: PlannerState | None = None
    graph_input: PlannerState = {"message": message, "history_json": history_json}
    try:
        async for mode, chunk in planner_graph.astream(graph_input, context=deps, stream_mode=["custom", "values"]):
            if mode == "values":
                final = chunk
                continue
            event: dict[str, Any] = chunk
            if event["type"] == "token":
                outcome.text += event["content"]
            elif event["type"] == "tool_call":
                call = {key: value for key, value in event.items() if key != "type"}
                calls_by_id[call["id"]] = call
                outcome.tool_calls.append(call)
            elif event["type"] == "tool_result" and (call := calls_by_id.get(event["id"])):
                call["result"] = event["result"]
                call["failed"] = event["failed"]
            yield event
    except Exception as exc:  # Fehler im Graphen selbst; Fehler des Agenten fängt schon der Planer-Knoten ab
        outcome.error = f"Fehler bei der Planung: {type(exc).__name__}: {exc}"
        outcome.error_kind = "graph"
    else:
        if final is not None:
            _apply_state(final, outcome)

    outcome.validator_retries = list(deps.validator_retries)
    if outcome.error:
        yield {"type": "error", "message": outcome.error}
