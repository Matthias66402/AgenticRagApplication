from dataclasses import dataclass, field
from datetime import date
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings


@dataclass
class AgentDeps:
    """Abhängigkeiten, die jedes Tool über ``ctx.deps`` erhält."""

    settings: Settings
    http: httpx.AsyncClient
    # Factory statt Session: Tools können parallel laufen, eine AsyncSession ist nicht nebenläufig nutzbar.
    session_factory: async_sessionmaker[AsyncSession]
    user_name: str
    today: date = field(default_factory=date.today)
    # Vorgaben aus dem Profil: Wohnadresse (z. B. "Nelkenstraße 10, 26121 Oldenburg") und Fortbewegungsart
    home: str | None = None
    default_transport: str | None = None
    # route_id -> Geometrie [[lat, lon, ele], ...]; für Karte und GPX, wird nicht an das LLM zurückgegeben.
    # Enthält zu Beginn die offenen Routen früherer Läufe ohne Plan (Adventure.pending_routes).
    routes: dict[str, list[list[float]]] = field(default_factory=dict)
    # Fahrplanabfragen dieses Laufs: Schlüssel aus den Suchparametern -> Abfrage samt Verbindungen
    train_queries: dict[tuple[Any, ...], dict[str, Any]] = field(default_factory=dict)
    # Unterkunftssuchen dieses Laufs: (Suchparameter ohne Ort, lat, lon, Ergebnis); find_accommodation beantwortet
    # Wiederholungen daraus
    accommodation_searches: list[tuple[tuple[Any, ...], float, float, dict[str, Any]]] = field(default_factory=list)
    # `plan_route`-Aufrufe dieses Laufs (Obergrenze: routing.MAX_ROUTE_CALLS)
    route_calls: int = 0
    # Berechnete Routen dieses Laufs (Wegpunkte, Optionen, Ergebnis); plan_route beantwortet Teilstrecken daraus
    computed_routes: list[dict[str, Any]] = field(default_factory=list)
    # Name des Fernwegs, dem eine Route dieses Laufs überwiegend folgt
    named_route: str | None = None
    # Hinweis auf die Endpunkte des Fernwegs ("von der Quelle bis zur Mündung") schon gegeben; kommt einmal je Lauf
    route_ends_hinted: bool = False
    # Etappenenden für die Tagesdistanz (plan_route: suggested_stops) schon vorgeschlagen; kommt einmal je Lauf
    stops_suggested: bool = False
    # Hinweis aus dem Intake für die Anweisungen des Planers in diesem Lauf (z. B. aufgelöstes Startdatum); nicht in
    # der Nutzernachricht, weil er nur für die aktuelle Nachricht gilt und spätere Läufe ihn sonst als Nutzertext läsen
    intake_note: str | None = None
    # Startdatum aus dem Intake; `return_date_hinted`: Hinweis zum falschen Rückreisetag kam schon (find_train_connections)
    tour_start: date | None = None
    return_date_hinted: bool = False
    # Prüfungen der Planer-Ausgabe, die in diesem Lauf einen Retry auslösten (Name je Retry, für das Monitoring)
    validator_retries: list[str] = field(default_factory=list)
