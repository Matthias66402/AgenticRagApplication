import datetime as dt
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic_ai import ModelMessagesTypeAdapter, ModelRequest, UserPromptPart

from app.agent.data_sources import data_sources
from app.agent.deps import AgentDeps
from app.agent.plan_schema import PLAN_KIND_TOUR, PLAN_KIND_TRAIN_TRIP, TrainTripPlan
from app.agent.runner import RunOutcome, run_planner
from app.agent.tools.transit import history_timetable_links
from app.api.adventures import get_owned_adventure
from app.auth.deps import CurrentUser, SessionDep
from app.config import get_settings
from app.db import SessionLocal
from app.models import Adventure, AdventureStatus, ChatMessage
from app.observability import chat_turn, register_home_address
from app.rag.attribution import knowledge_attributions, merge_attributions
from app.schemas.adventure import ChatRequest
from app.versions import version_metadata

router = APIRouter(prefix="/api/chat", tags=["chat"])


def sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def build_stored_plan(
    outcome: RunOutcome,
    deps: AgentDeps,
    previous: dict[str, Any] | None,
    attributions: list[dict[str, Any]] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Plan + Routengeometrien für die Karte + Quellenangaben. Geometrien und Quellen früherer Läufe bleiben erhalten.

    `kind` unterscheidet Touren von Reisekarten reiner Bahnfahrten (ältere Pläne ohne `kind` sind Touren).
    `timetable_links`: bahn.de-Links für Bahnabfragen ohne (sichere) Fahrplandaten, siehe `plan_timetable_links`.
    `data_sources`: Datendienste mit Lizenz aus dem Verlauf (app.agent.data_sources).
    """
    assert outcome.plan is not None
    known_routes = (previous or {}).get("routes", {}) | deps.routes
    if isinstance(outcome.plan, TrainTripPlan):
        # Geometrien der Wege zum Abfahrts- und vom Zielbahnhof für die Karte
        station_routes = [leg.route_id for leg in (outcome.plan.access, outcome.plan.egress) if leg is not None]
        routes = {rid: known_routes[rid] for rid in station_routes if rid in known_routes}
        return outcome.plan.model_dump(mode="json") | {
            "kind": PLAN_KIND_TRAIN_TRIP, "routes": routes, "data_sources": data_sources(history or []),
        }  # fmt: skip
    # Ohne Duplikate: Das Modell nennt dieselbe Route mitunter je Tag, Profil und GPX hängen die Tracks aneinander
    route_ids = [rid for rid in dict.fromkeys(outcome.plan.route_ids) if rid in known_routes]
    if not route_ids and deps.routes:
        # Modell hat route_ids vergessen → die zuletzt berechnete Route ist in der Regel die finale
        route_ids = [list(deps.routes)[-1]]
    return outcome.plan.model_dump(mode="json") | {
        "kind": PLAN_KIND_TOUR,
        "route_ids": route_ids,
        "routes": {rid: known_routes[rid] for rid in route_ids},
        "attributions": merge_attributions((previous or {}).get("attributions", []), attributions or []),
        "data_sources": data_sources(history or []),
        "timetable_links": plan_timetable_links(outcome.plan.model_dump(mode="json"), history or []),
    }


def plan_timetable_links(plan: dict[str, Any], history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """bahn.de-Links der Bahnabfragen im Verlauf, die zur Tour passen: vom Tag vor dem Start bis zum Tag nach dem Ende
    (Anreise am Vortag, Rückreise am Tag nach der letzten Etappe)."""
    start = dt.date.fromisoformat(plan["start_date"])
    last_day = start + dt.timedelta(days=plan["duration_days"])
    return history_timetable_links(history, start - dt.timedelta(days=1), last_day)


def assistant_text(outcome: RunOutcome) -> str:
    if outcome.question:
        return outcome.question.question
    if outcome.answer:
        return outcome.answer
    if outcome.plan:
        return outcome.text.strip() or f"Hier ist Dein Plan „{outcome.plan.title}“. {outcome.plan.summary}"
    return outcome.error or outcome.text.strip() or "Keine Antwort erhalten."


def outcome_kind(outcome: RunOutcome) -> str:
    """Art des Ergebnisses, z. B. zum Filtern der Traces in Langfuse."""
    if outcome.error:
        return "error"
    if outcome.rejected:  # sonst als "answer" nicht von Smalltalk und Bahnauskunft zu unterscheiden
        return "rejected"
    return "plan" if outcome.plan else "question" if outcome.question else "answer" if outcome.answer else "none"


def trace_metadata(outcome: RunOutcome) -> dict[str, Any]:
    """Metadaten des Traces zum Auswerten über alle Läufe: Verteilung der Ausgänge, Fehlerart und Tools mit
    Fehler-Ergebnis (Ausfälle externer APIs, die der Planer per Fallback abfängt und die sonst nicht auffallen)."""
    metadata: dict[str, Any] = {
        "outcome": outcome_kind(outcome),
        "tool_calls": len(outcome.tool_calls),
        "tool_errors": sum(bool(call.get("failed")) for call in outcome.tool_calls),
        "failed_tools": outcome.failed_tools,
        # Wie oft und von welchen Prüfungen das Modell nachbessern musste: zeigt, wo es schwächelt
        "validator_retries": len(outcome.validator_retries),
        "retried_checks": sorted(set(outcome.validator_retries)),
    }
    if outcome.error:
        metadata["error_kind"] = outcome.error_kind or "other"
    if outcome.rejected:
        metadata["rejected"] = outcome.rejected
    return metadata


def with_unanswered_message(history: list[Any], user_message: str) -> list[Any]:
    """Verlauf plus die Nachricht eines gescheiterten Laufs (z. B. Netzwerkfehler).

    Sonst fehlt sie dem Planer beim nächsten Lauf: In Abenteuer 201 ging so "Nein, bitte bis nach Kaliningrad"
    verloren, auf "bitte erneut versuchen!" fragte er dieselbe Frage noch einmal. PydanticAI hängt die nächste
    Nachricht an diese offene Anfrage an.
    """
    request = ModelRequest(parts=[UserPromptPart(user_message)])
    return [*history, *ModelMessagesTypeAdapter.dump_python([request], mode="json")]


async def save_outcome(adventure_id: int, user_message: str, outcome: RunOutcome, deps: AgentDeps) -> None:
    async with SessionLocal() as session:
        adventure = await session.get(Adventure, adventure_id)
        if adventure is None:  # während des Laufs gelöscht
            return
        session.add(ChatMessage(adventure_id=adventure_id, role="user", content=user_message, tool_calls=[]))
        session.add(
            ChatMessage(
                adventure_id=adventure_id,
                role="assistant",
                content=assistant_text(outcome),
                tool_calls=outcome.tool_calls,
            )
        )
        if outcome.history_json is not None:
            adventure.agent_history = outcome.history_json
        elif outcome.error:
            adventure.agent_history = with_unanswered_message(adventure.agent_history or [], user_message)
        # deps.routes enthält auch die vorher offenen Routen (siehe chat); ohne Plan bleiben alle für den nächsten Lauf
        adventure.pending_routes = {} if outcome.plan is not None else deps.routes
        if outcome.plan is not None:
            attributions = await knowledge_attributions(session, adventure.agent_history or [])
            adventure.plan = build_stored_plan(outcome, deps, adventure.plan, attributions, adventure.agent_history)
            adventure.title = outcome.plan.title
            adventure.status = AdventureStatus.planned
        elif deps.train_queries and adventure.plan and adventure.plan.get("kind", PLAN_KIND_TOUR) == PLAN_KIND_TOUR:
            # Bahn für die bestehende Tour abgefragt, aber nur geantwortet: Links trotzdem in den Plan
            links = plan_timetable_links(adventure.plan, adventure.agent_history or [])
            adventure.plan = adventure.plan | {"timetable_links": links}
        await session.commit()


@router.post("/{adventure_id}")
async def chat(
    adventure_id: int, data: ChatRequest, user: CurrentUser, session: SessionDep, request: Request
) -> StreamingResponse:
    """Schickt eine Nachricht an den Planungs-Agenten und streamt dessen Arbeit als Server-Sent Events.

    Events: `token`, `tool_call`, `tool_result`, `question`, `answer`, `plan`, `error`, `done`.
    """
    adventure = await get_owned_adventure(session, adventure_id, user.id)
    history = list(adventure.agent_history or [])
    # Routen aus früheren Läufen ohne Plan: Der Agent verweist im Plan oft auf eine schon berechnete route_id
    pending_routes = dict(adventure.pending_routes or {})
    user_name = user.display_name
    user_id = user.id
    home = ", ".join(part for part in (user.home_address, user.home_city) if part) or None
    default_transport = user.default_transport
    register_home_address(user.home_address)
    # Die Request-Session wird nicht in den Stream mitgenommen; Tools und Speichern öffnen eigene Sessions.
    await session.close()

    async def stream() -> AsyncIterator[str]:
        settings = get_settings()
        outcome = RunOutcome()
        async with httpx.AsyncClient(timeout=settings.http_timeout_seconds) as http:
            deps = AgentDeps(
                settings=settings, http=http, session_factory=SessionLocal, user_name=user_name, routes=pending_routes,
                home=home, default_transport=default_transport,
            )  # fmt: skip
            with chat_turn(
                message=data.message, user_id=user_id, adventure_id=adventure_id, versions=version_metadata()
            ) as trace:
                async with aclosing(run_planner(data.message, history, deps, outcome)) as events:
                    async for event in events:
                        if await request.is_disconnected():
                            break
                        yield sse(event)
                trace.update(
                    output=assistant_text(outcome),
                    metadata=trace_metadata(outcome),
                    **({"level": "ERROR", "status_message": outcome.error} if outcome.error else {}),
                )

        await save_outcome(adventure_id, data.message, outcome, deps)
        if outcome.plan is not None:
            yield sse({"type": "plan", "plan": build_stored_plan(outcome, deps, adventure.plan)})
        elif outcome.question is not None:
            yield sse({"type": "question", **outcome.question.model_dump()})
        elif outcome.answer is not None:
            yield sse({"type": "answer", "content": outcome.answer})
        yield sse({"type": "done"})

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
