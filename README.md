# AgenticRAG-Abenteuerplaner

Eingeloggte Nutzer beschreiben ein Abenteuer in eigenen Worten, etwa „3 Tage Hüttenwanderung von Garmisch nach Innsbruck ab Freitag, Anreise mit der Bahn aus München“. Ein Planer-Agent entscheidet dann selbst, welche Tools er aufruft: Wissensbasis (RAG, über einen eigenen Recherche-Agenten), Geocoding, Routing, Wetter, Unterkunftssuche, Hüttentouren mit Hütten auf dem Weg, Gehzeit, Sonnenzeiten und Bahnverbindungen. Fehlen Angaben, fragt er nach. Den fertigen Plan prüft er auf Plausibilität.

**Präsentation:** [PDF zum Ansehen](docs/Abenteuerplaner.pdf) · [ODP zum Bearbeiten](docs/Abenteuerplaner.odp) (13 Folien: Idee, Beispieltour, Technik, Messwerte)

**Funktionen**

- **Planung im Chat:** Der Agent arbeitet live sichtbar (jeder Tool-Aufruf mit Argumenten und Ergebnis) und passt den Plan bei Folgenachrichten an („Mach daraus 4 Tage“).
- **Planansicht:** Karte mit Route, Etappen und Unterkünften, interaktives Höhenprofil, Etappen, Wetter, Packliste, Sicherheitshinweise und Quellen.
- **An- und Abreise mit der Bahn:** konkrete Verbindungen mit Zeiten, Linien und Gleisen. Auch reine Bahnauskünfte ohne Tour sind möglich.
- **Exporte:** PDF als Druckversion mit OpenStreetMap-Karte und Höhenprofil, GPX mit Track und Wegpunkten.
- **Nachvollziehbare Quellen:** Genutzte Wikivoyage-Artikel (CC BY-SA) und die Datendienste, die Daten für den Plan geliefert haben (OpenStreetMap über Nominatim, Waymarked Trails bzw. Overpass, OpenRouteService, BRouter, Open-Meteo, Transitous), erscheinen mit Zweck und Lizenz im Plan, im PDF und im GPX. Beides ermittelt das Backend aus dem Verlauf des Agenten, nicht aus Angaben des LLM.
- **Messbare Suchqualität:** Eine Evaluation misst, wie gut die Wissensbasis passende Abschnitte findet und unpassende aussortiert.

| Schicht | Technik |
|---|---|
| Frontend | React 19, TypeScript, Vite, React Router, Leaflet |
| Backend | FastAPI, SQLAlchemy 2 (async), Alembic, JWT-Auth |
| Agent | LangGraph (Ablauf eines Chat-Durchlaufs), PydanticAI (Planer, Intake und Recherche-Agent, anbieter-agnostisch, Modell per `.env`) |
| RAG | pgvector (HNSW, Kosinus), Embeddings über PydanticAI `Embedder`, Relevanzprüfung der Treffer durch ein kleines LLM |
| Tracing | Langfuse (optional, OpenTelemetry über die PydanticAI-Instrumentierung) |
| Export | fpdf2 (PDF), Pillow (Kartenhintergrund aus OSM-Kacheln), GPX 1.1 |
| Datenquellen | Nominatim (Geocoding, Unterkünfte), OpenRouteService + BRouter (Routing), Open-Meteo (Wetter), Transitous (Bahnverbindungen), OpenStreetMap-Kacheln (PDF-Karte), Overpass als Ersatz |

## Schnellstart

Voraussetzungen: Docker und Node 20+.

```bash
cp .env.example .env            # OPENAI_API_KEY, JWT_SECRET, optional ORS_API_KEY eintragen
docker compose up -d --build    # Postgres/pgvector (Port 5440) + Backend (Port 8010, Hot-Reload)
docker compose exec backend alembic upgrade head
docker compose exec backend python -m app.seed      # Admin-Konto + Beispieldokumente einlesen
docker compose exec backend python -m app.seed.long_distance_routes  # Fernwege aus OSM (einige Minuten)

cd frontend && npm install && npm run dev            # http://localhost:5180
```

- Anmeldung mit `ADMIN_EMAIL` / `ADMIN_PASSWORD` aus der `.env`. Neue Nutzer können sich auch selbst registrieren.
- API-Dokumentation: http://localhost:8010/docs
- Datenbank direkt ansehen (z. B. mit DBeaver): PostgreSQL auf `localhost:5440`, Datenbank, Benutzer und Passwort jeweils `adventure`.

> **Warum läuft das Backend im Container?** Auf manchen Windows-Rechnern blockiert die Anwendungssteuerung (Smart App Control) die nativen Postgres-Treiber (`asyncpg`, `psycopg`) und die Cython-Module von SQLAlchemy. Im Linux-Container tritt das nicht auf. Der Ordner `backend/` ist per Volume eingebunden, Codeänderungen werden also sofort neu geladen.

## Tests

```bash
docker compose exec backend pytest -q
```

Die Tests laufen gegen die Datenbank `adventure_test`. Sie verwenden ein geskriptetes Modell (`FunctionModel`), Fake-Embeddings und eine Relevanzprüfung ohne LLM, rufen also kein echtes LLM auf. HTTP-Aufrufe der Tools (Routing, Wetter, Fahrplan, Kartenkacheln usw.) werden mit `respx` gemockt.

GitHub Actions führt die Tests bei jeder Änderung an Backend, Docker-Dateien oder `.env.example` in Docker aus (`.github/workflows/docker.yml`): Image bauen, `docker compose up` mit `.env.example` als `.env`, beide Datenbanken migrieren, `/api/health` abfragen, `pytest`. So fällt auch auf, wenn Dockerfile, Compose-Datei oder Migrationen nicht mehr zusammenpassen. Das Frontend baut `.github/workflows/frontend.yml` mit `npm ci && npm run build` (Typprüfung mit `tsc` und Vite-Build), sobald sich etwas in `frontend/` ändert. Jeder Workflow läuft außerdem, wenn sich seine eigene Datei ändert; reine Doku-Änderungen starten keinen Lauf.

Für die Test-DB-Migration (einmalig):

```bash
docker compose exec backend sh -c 'ALEMBIC_DATABASE_URL=$TEST_DATABASE_URL alembic upgrade head'
```

## Linting und Formatierung

Backend: [Ruff](https://docs.astral.sh/ruff/) (Konfiguration in `backend/pyproject.toml`). Frontend: [Biome](https://biomejs.dev/) (`frontend/biome.json`), weil typescript-eslint TypeScript 7 noch nicht unterstützt.

```bash
docker compose exec backend ruff check --fix .     # Regeln prüfen, Sicheres automatisch beheben
docker compose exec backend ruff format .          # formatieren
cd frontend && npm run lint                        # Biome: Regeln + Formatierung prüfen
cd frontend && npm run format                      # Biome: beheben und formatieren
```

Der Formatter bricht Python-Code bei 120 Zeichen um; der Linter meldet Überlänge erst ab 150 Zeichen, damit Prompts und Docstrings nicht zerstückelt werden müssen. Ausnahmen stehen als `# noqa: <Regel>` bzw. `// biome-ignore <Regel>: <Grund>` direkt an der Stelle, immer mit Begründung.

Damit Fehler schon beim Commit auffallen, einmalig pre-commit einrichten (prüft nur Ruff und Biome, siehe `.pre-commit-config.yaml`):

```bash
pip install pre-commit && pre-commit install
git config blame.ignoreRevsFile .git-blame-ignore-revs   # Formatierungs-Commits in git blame überspringen
```

In GitHub Actions prüft `.github/workflows/lint.yml` das Backend mit Ruff, `.github/workflows/frontend.yml` das Frontend mit `biome ci` vor dem Build.

## Wie der Agent arbeitet

Ausführliche Erklärung mit Code-Verweisen: [docs/agentic-rag.md](docs/agentic-rag.md)

**Ablauf als Graph** (`backend/app/agent/graph.py`, LangGraph): Zuerst bestimmt ein kleines Modell im Knoten `intake` (`backend/app/agent/intake.py`), was der Planer für diese Nachricht sicher braucht, etwa Orte und Startdatum. Danach laufen Geocoding und Recherche in der Wissensbasis parallel als Vorab-Knoten, ohne eigene Planer-Runde; steht bei einer neuen Tour das Startdatum fest, kommt nach dem Geocoding gleich das Wetter dazu. Ihre Ergebnisse stehen als gewöhnliche Tool-Aufrufe im Verlauf des Planers, der jedes Tool trotzdem selbst aufrufen kann. Am Ende bereitet je ein Knoten Plan, Rückfrage, Antwort oder Fehler auf.

`backend/app/agent/planner.py`

1. **Strukturierte Ausgabe:** Der Agent liefert `final_plan` (ein `AdventurePlan`), `ask_user` (eine `ClarificationQuestion`) oder – bei Anfragen ohne Tour, etwa einer reinen Bahnauskunft – `answer_user` (eine `TextAnswer`). Gefundene Bahnverbindungen hängt das Backend an solche Antworten selbst an, das LLM muss sie nicht abschreiben. Wählt der Nutzer eine Verbindung aus, gibt der Agent über `final_train_trip` eine Reisekarte aus (ein `TrainTripPlan`, gespeichert mit `kind: "train_trip"`): rechts erscheint die Verbindung statt Etappen. Will der Nutzer mit dem Rad oder zu Fuß zum Bahnhof, enthält die Reisekarte diesen Weg mit Karte, Höhenprofil und Losfahrzeit (`access`, Route aus `plan_route`, Ankunft am Bahnhof vor der Zugabfahrt). Für die Exporte bringt `backend/app/export/trip.py` die Reisekarte in Tourform: Das PDF enthält Weg zum Bahnhof und Verbindung, das GPX den Weg zum Bahnhof (ohne diesen Weg gibt es nur das PDF, da Verbindungen keine Koordinaten haben).
2. **Pydantic-Validierung:** Bei mehrtägigen Touren ist die Übernachtungsart Pflicht, und es muss genau eine Etappe pro Tag geben. Schlägt die Validierung fehl, korrigiert sich das Modell selbst.
3. **Output-Validator:** Er verlangt vor jedem Plan mindestens eine Suche in der Wissensbasis, weist ein Startdatum in der Vergangenheit und zu lange Etappen je Fortbewegungsart zurück (`MAX_STAGE_KM`) und akzeptiert Bahnverbindungen nur, wenn sie aus der Fahrplanabfrage stammen. Eine Anreise vor dem ersten Tourtag (außer auf Wunsch, z. B. Nachtzug) und eine Route, die nicht über ein genanntes Zwischenziel führt („über den Brocken“), gehen je Lauf einmal zurück, ebenso ein Plan ohne Packliste oder Sicherheitshinweise oder mit der Behauptung, einem Weg zu folgen, dessen Verlauf nicht gefunden wurde (danach ergänzt er selbst einen Hinweis in der Zusammenfassung). Tage nur für die Bahnan- oder -rückreise korrigiert er selbst zu einem Tag ohne Strecke am Ankunfts- bzw. Abfahrtsort. Verweist eine Antwort auf Verbindungen „unten“, ohne dass in dieser Nachricht welche abgefragt wurden, geht sie zurück an das Modell.
4. **Fehler als Ergebnis:** Tools geben Fehler als lesbares Ergebnis zurück, statt Exceptions zu werfen. Der Agent kann darauf reagieren, etwa mit einem anderen Routing-Anbieter, einer Luftlinien-Schätzung als letztem Ausweg oder einem Hinweis im Plan.
5. **Gesprächsverlauf:** Der Verlauf wird pro Abenteuer gespeichert (`agent_history`). Folgenachrichten wie „Mach daraus 4 Tage“ passen deshalb den bestehenden Plan an.
6. **Streaming:** `POST /api/chat/{id}` streamt die Arbeit als Server-Sent Events (`token`, `tool_call`, `tool_result`, `question`, `answer`, `plan`, `error`, `done`). Das Frontend zeigt die Tool-Aufrufe live an.
7. **Robuste Ausgabe:** Die Ausgaben laufen im strict-Modus mit einem Tokenlimit pro Anfrage. Ohne den strict-Modus hängt gpt-5-mini gelegentlich zehntausende Leerzeichen an die JSON-Argumente an und braucht dafür Minuten. Jede Modellanfrage hat außerdem ein Zeitlimit von 120 s (beim Streaming für die Pause zwischen zwei Datenpaketen), sodass eine hängende Verbindung den Durchlauf nicht blockiert.

## Wie die Wissensbasis durchsucht wird

Die Suche übernimmt ein **Recherche-Agent** (`backend/app/agent/research.py`, Tool `research_knowledge`). Bei einer neuen Tour startet ihn der Graph schon in der Vorab-Phase, parallel zum Geocoding; der Planer kann ihn zusätzlich selbst aufrufen. Der Recherche-Agent sucht zu Region, Ausrüstung und Sicherheit, Übernachtung und einem Zusatzthema und gibt dem Planer eine kurze Zusammenfassung samt Dokumenttiteln zurück, statt aller Fundstellen. Warum nur die Recherche ein eigener Agent ist: [docs/agentic-rag.md](docs/agentic-rag.md#der-recherche-agent-agent-als-tool).

`backend/app/rag/` – jede seiner Suchen mit `search_knowledge` durchläuft vier Schritte:

1. **Chunking beim Einlesen** (`ingest.py`): Dokumente werden an Markdown-Überschriften geteilt, Abschnitte haben höchstens 1.200 Zeichen. Jeder Abschnitt trägt seinen Überschriftenpfad und bettet ihn mit ein.
2. **Vektorsuche** (`retrieve.py`): Die Suchanfrage wird eingebettet. pgvector liefert die 4 ähnlichsten Abschnitte (Kosinus-Ähnlichkeit).
3. **Mindestähnlichkeit 0,5:** Treffer darunter fallen weg.
4. **Relevanzprüfung** (`relevance.py`): Ein kleines LLM (`RELEVANCE_MODEL`) bewertet jede Fundstelle. Die parallelen Suchen einer Recherche werden dafür kurz gesammelt und in einem gemeinsamen Aufruf geprüft, eine Recherche kostet so meist nur eine Anfrage: Beantwortet sie die Anfrage, oder ist sie nur thematisch ähnlich? Nur relevante Abschnitte erreichen den Agenten. Bleibt nichts übrig, erfährt der Agent, dass die Wissensbasis dazu nichts enthält. Fällt die Prüfung aus (Zeitlimit 10 s, z. B. bei einem Ratenlimit), gehen die Treffer ungeprüft weiter.

Schwelle und Relevanzprüfung sind mit der Evaluation unten begründet. 

## Fernwege

Soll eine Tour einem ausgeschilderten Fernweg folgen (z. B. „auf dem Ostseeküsten-Radweg“ oder „entlang der Nordseeküste“), übergibt der Agent dessen Namen an `plan_route`. Das Tool routet entlang des Verlaufs aus OpenStreetMap und liefert Kilometer-Marken auf dem Fernweg, an denen der Agent die Etappenorte wählt. Das funktioniert für Rad-, MTB- und Wanderrouten. Den Verlauf sucht das Tool in dieser Reihenfolge:

1. **Katalog:** 21 Fernwege aus `backend/app/seed/long_distance_routes.json` (Name, weitere Namen wie „Ostseeradweg“, OSM-Relationen, optional der Verlauf in Kurzform wie „Flensburg – … – Krynica Morska“), vorab in die Datenbank importiert und sofort verfügbar. Ihre Namen stehen mit dem Verlauf in den Anweisungen des Planers, damit er sie bevorzugt und bei Wünschen wie „Richtung Osten, 10 Tage“ weiß, wo der Fernweg endet. Fernwege, deren Verlauf vollständig im Katalog steht, haben dort unter `ends` zusätzlich geprüfte Endpunkte mit Koordinaten (bei Flüssen von der Quelle zur Mündung). „Von der Quelle bis zur Mündung“ braucht so kein Geocoding; die Angabe wird direkt aus der Datei gelesen, ein neuer Import ist nicht nötig.
2. **Dynamische Suche über [Waymarked Trails](https://waymarkedtrails.org):** Jeden anderen Fernweg sucht das Tool live. Es fragt die ausgeschilderten Routen im Umkreis von Start, Ziel und bis zu vier Zwischenpunkten ab, nimmt die mit passendem Namen bzw. Kürzel (z. B. „EV10“) und lädt deren Verlauf. Das dauert meist nur Sekunden. Passt kein Name, nennt die Fehlermeldung die Routen in der Nähe, und der Agent versucht es mit einem davon.
3. **Overpass API als Ersatz**, wenn Waymarked Trails nicht erreichbar ist. Das dauert oft ein bis zwei Minuten, weil die öffentlichen Server häufig überlastet sind.

Live gefundene Verläufe bleiben 6 Stunden im Speicher, damit weitere Aufrufe derselben Tour (z. B. mit den gewählten Unterkünften als Wegpunkten) sofort antworten. Welche Quelle den Verlauf geliefert hat, steht im Plan unter „Daten von“. Teilstücke, die nicht dem Fernweg folgen, meldet das Tool dem Agenten; liegt kein einziges am Fernweg, lehnt es die Route mit Entfernungen und Endpunkten ab. Je Lauf sind höchstens 8 Routen möglich. Häufig genutzte Fernwege lohnen sich im Katalog, weil das Tool sie dort ohne Abfrage findet und auch Namen wie „Ostseeradweg“ erkennt, die in OSM anders lauten.

```bash
docker compose exec backend python -m app.seed.long_distance_routes --list                 # Katalog und Importstand
docker compose exec backend python -m app.seed.long_distance_routes "Elberadweg"           # einzelne importieren
docker compose exec backend python -m app.seed.long_distance_routes --force                # neu importieren (aktueller OSM-Stand)
```

Neue Fernwege: Eintrag mit der Relations-ID (bei mehrteiligen Fernwegen die Superroute, zu finden z. B. auf openstreetmap.org) in die JSON-Datei aufnehmen und importieren. Die Daten stehen unter der ODbL; nutzt ein Plan den Verlauf, erscheint er unter „Daten von“ mit „© OpenStreetMap-Mitwirkende“ und Lizenz.

## Wissensbasis erweitern

- **Upload:** Als Admin unter *Wissensbasis* `.md`-, `.txt`- oder `.pdf`-Dateien hochladen. Gleicher Dateiname ersetzt die vorhandene Version.
- **Als Datei:** `.md` nach `backend/app/seed/documents/` legen und mit `python -m app.seed` einlesen (`--force` liest alle neu ein).
- **Wikivoyage-Import:** Artikel werden abgerufen, in Markdown umgewandelt (mit Quelle, Versionsdatum und Lizenzhinweis) und als `wikivoyage-<titel>.md` gespeichert sowie eingelesen.

```bash
docker compose exec backend python -m app.seed.wikivoyage --search "Radweg Bayern"   # Titel finden
docker compose exec backend python -m app.seed.wikivoyage "Bodensee-Radweg" "Europäischer Fernwanderweg E5"
docker compose exec backend python -m app.seed.wikivoyage --no-ingest "Donauradweg"  # nur speichern, später einlesen
docker compose exec backend python -m app.seed.wikivoyage --dry-run "Allgäu"         # nur anzeigen
```

Wikivoyage-Inhalte stehen unter CC BY-SA 4.0: Bei Weitergabe (z. B. in einem öffentlichen Repository) müssen Quelle und Lizenz genannt bleiben, Bearbeitungen stehen unter derselben Lizenz. Der Kopf jeder importierten Datei enthält die nötigen Angaben. Nutzt der Agent einen solchen Artikel für einen Plan, landet die vollständige Quellenangabe (Artikel, Version, Autoren über die Versionsgeschichte, Lizenz, Hinweis auf Bearbeitung) automatisch im Plan, in der Planansicht, im PDF und in den GPX-Metadaten. Ermittelt wird das aus dem Agent-Verlauf (`backend/app/rag/attribution.py`), nicht aus der Freitext-Quellenliste des LLM. Für ältere Pläne ergänzt `python -m app.seed` die Angaben.

Das Einlesen erzeugt Embeddings über `EMBEDDING_MODEL`. Ist der Anbieter nicht erreichbar, wird die Datei trotzdem gespeichert und kann später mit `python -m app.seed` eingelesen werden. Neue Dokumente sollten Testfragen in der Evaluation bekommen.

## Retrieval-Qualität messen

`backend/app/evaluation/retrieval_cases.json` enthält Testfragen mit den Abschnitten der Wissensbasis, die sie beantworten, sowie Fragen, die die Wissensbasis nicht beantworten kann. Die Auswertung fragt jede Frage gegen die aktuelle Wissensbasis ab (kostet je Frage ein Embedding, mit `--grade` zusätzlich einen Aufruf von `RELEVANCE_MODEL`):

```bash
docker compose exec backend python -m app.evaluation.retrieval                          # Kennzahlen ausgeben
docker compose exec backend python -m app.evaluation.retrieval --output /app/report.json  # zusätzlich als JSON
docker compose exec backend python -m app.evaluation.retrieval --grade                  # inkl. Relevanzprüfung (LLM)
```

Kennzahlen: **Hit@1/Hit@4** (relevanter Abschnitt auf Platz 1 bzw. unter den ersten 4, so viele bekommt der Agent), **MRR** (mittlerer Kehrwert des Rangs), **Recall wie im Agenten** (Top 4 und über der Mindestähnlichkeit), **Fehlkontext** (nicht beantwortbare Fragen, für die trotzdem Abschnitte geliefert werden) und ein **Schwellen-Sweep** über die Mindestähnlichkeit. Mit `--grade` kommen Recall und Fehlkontext nach der Relevanzprüfung hinzu. Fehlgeschlagene Bewertungen (z. B. Ratenlimit) wiederholt die Auswertung nach einer Pause.

Stand 21.10.2026 (35 beantwortbare, 6 nicht beantwortbare Fragen; 10 Dokumente, 133 Abschnitte). Hit@1 liegt bei 91 %, Hit@4 bei 100 %, der MRR bei 0,95.

| Stufe | Recall | Fehlkontext |
|---|---|---|
| Mindestähnlichkeit 0,25 (ursprünglich) | 100 % | 100 % |
| Mindestähnlichkeit 0,5 | 100 % | 50 % |
| Mindestähnlichkeit 0,5 + Relevanzprüfung | 100 % | 17 % |

Die Testfragen wurden mit Kenntnis der Dokumente geschrieben und die Wissensbasis ist klein. Die Trefferwerte sind daher eher optimistisch. Bei nur 6 Fragen ohne Antwort entspricht eine einzelne Frage knapp 17 Prozentpunkten Fehlkontext.

## Planer messen

`backend/app/evaluation/planner_cases.json` enthält feste Anfragen an den Planungs-Agenten (Rad-Tagestour, mehrtägige Hüttenwanderung, Radtour mit Zug-Anreise, Rundtour mit anderem Rückweg, Umrundung eines Sees, Wanderung mit ÖPNV-Anreise, Wanderung mit Bahnanreise am Vortag, Bahnauskunft, mit dem Rad zum Bahnhof, unvollständige Anfrage). Die Auswertung schickt jede Anfrage wie im Chat durch den LangGraph-Graphen (Intake, Vorab-Phase, Planer), mit echten Modellen und echten Tools:

```bash
docker compose exec backend python -m app.evaluation.planner                                   # alle Fälle, je 2 Läufe
docker compose exec backend python -m app.evaluation.planner --case bahnauskunft --repeat 1    # einzelner Fall
docker compose exec -e LLM_REASONING_EFFORT=low backend python -m app.evaluation.planner --label low --output /app/low.json
```

Der Bericht nennt Git-Commit und Hash je Prompt (`config.git_commit`, `config.prompt_hashes`), damit klar ist, welche Fassung gemessen wurde. Prompt-Änderungen am besten einzeln committen und davor und danach messen.

Gemessen werden Laufzeit (davon Wartezeit auf Tools), die Phasen des Graphen (Intake, Vorab-Phase, Planer), Dauer je Tool, Modellaufrufe (auch je Modell), Eingabe-, Cache-, Ausgabe- und Reasoning-Tokens, Kosten und Wiederholungen durch die Selbstprüfung. Die Qualitätsprüfungen je Fall: erwarteter Ausgabetyp, beide Pflichtsuchen des Recherche-Agenten in der Wissensbasis, Packliste und Sicherheitshinweise, Quellen, Routen-IDs aus `plan_route`, Unterkünfte nur aus `find_accommodation` bzw. `plan_hut_tour`, An- und Rückreise bzw. Weg zum Bahnhof, wo verlangt, bei Fernweg-Touren eine Route ohne Teilstücke abseits des Fernwegs, bei Fällen mit `named_routes` alle dort genannten Fernwege in der Route, bei Fällen mit `distance_km` eine Routenlänge in diesem Bereich und bei Rundtouren mit `max_doubled_share` höchstens dieser Anteil doppelt gefahrener Strecke. Ein Durchlauf (alle Fälle, je 2 Läufe) kostet etwa 0,17-0,21 $ und dauert rund 20-30 Minuten. Er belegt dasselbe Ratenlimit wie die App; währenddessen die App nicht nutzen, sonst scheitern Anfragen mit „Anfragelimit erreicht“.

Stand 02.11.2026 (gpt-5-mini als Planer, Standard-Reasoning; 9 Fälle mit je 2 Läufen, Mittel je Anfrage). Vorher: Planer als einzelner PydanticAI-Agent. Nachher: LangGraph mit Intake (gpt-4o-mini), Geocoding und Recherche als parallele Vorab-Knoten und gebündelter Relevanzprüfung.

| | vorher | nachher |
|---|---|---|
| Laufzeit | 87 s | 75 s |
| Modellaufrufe gesamt | 5,7 | 5,9 |
| davon Planer (gpt-5-mini) | 4,1 | 2,4 (−41 %) |
| Eingabe-Tokens | 41.300 | 29.000 (−30 %) |
| Ausgabe-Tokens | 4.280 | 3.490 |
| Kosten je Durchlauf | 0,21 $ | 0,17 $ |
| Qualitätsprüfungen bestanden | 17/18 | 17/18 |

Die Vorab-Phase ist im Mittel nach 10 s fertig; der Planer startet dann mit Koordinaten und Rechercheergebnis und braucht weniger eigene Runden. Teurere gpt-5-mini-Aufrufe werden durch günstige kleine Modelle ersetzt. Die eine nicht bestandene Prüfung war eine Rückfrage zum Startdatum bei der Rad-Tagestour („in acht Tagen“). Seitdem löst das Intake relative Datumsangaben auf und gibt das Startdatum als Hinweis an den Planer; danach bestand der Fall 5 von 5 Läufen.

Stand 04.11.2026, Hüttenwanderungen (beide Hütten-Fälle mit je 4 Läufen, gpt-5-mini, Standard-Reasoning). Vorher:
Gehzeit nur über `estimate_hiking_time`, Wetter ohne Hinweis auf den gemeinsamen Schritt, Recherche-Agent ohne
Suchgrenze. Nachher: `plan_route` bzw. `plan_hut_tour` liefern beim Wandern die Gehzeit nach DAV-Formel je Etappe,
`get_weather` im selben Schritt wie `plan_hut_tour`, Recherche-Agent höchstens 5 Suchen.

| | vorher | nachher |
|---|---|---|
| Tool-Aufrufe je Lauf | 5 (8/8) | 6 (7/8), 5 (1/8) |
| Planer-Runden (gpt-5-mini) | 2,0 | 2,0 |
| Plan mit Wetter | 0/8 | 7/8 |
| Gehzeit Garmisch → Mittenwald, Tag 2 (10,7 km, 1583 Hm) | 5,0 h (Router) | 8,1 h (DAV) |
| Laufzeit | 61 s | 59 s |
| Kosten je Lauf | 0,011 $ | 0,011 $ |
| Qualitätsprüfungen bestanden | 8/8 | 8/8 |

Seit LangGraph streut die Zahl der Planer-Aufrufe kaum noch; er sparte sich aber Wetter und Gehzeit und übernahm die
Dauer des Routers, die Höhenmeter kaum berücksichtigt. Größte Streuung war der Recherche-Agent der Vorab-Phase: In 2 von
17 Läufen ohne Suchgrenze formulierte er immer weiter um (bis zu rund 50 Anfragen, 2,2 Mio. Eingabe-Tokens und
20 Minuten), einmal bis das Anfragelimit die Recherche abbrach. Seit der Suchgrenze blendet er `search_knowledge` nach
5 Suchen aus und muss zusammenfassen. Die realistischen Gehzeiten zeigen auch, dass `plan_hut_tour` Etappen nur nach
Strecke wählt: Garmisch → Innsbruck kommt auf 9,5-11,5 h Gehzeit je Tag.

Stand 23.10.2026 (vor LangGraph; gpt-5-mini, Standard-Reasoning; je Fall 2 bzw. 4 Läufe, Mittel je Anfrage). Vorher: Anweisungen ohne Hinweis auf gemeinsame Tool-Aufrufe. Nachher: mit diesem Hinweis und gedrosselt auf 5 Anfragen pro Minute.

| | vorher | nachher |
|---|---|---|
| Modellaufrufe | 5,1 | 3,8 (−25 %) |
| Eingabe-Tokens (davon ~80 % aus dem Cache) | 40.800 | 32.300 (−21 %) |
| Ausgabe-Tokens (davon ~70 % Reasoning) | 3.530 | 3.800 |
| Laufzeit | 67 s | 45 s |
| Kosten | 0,010 $ | 0,010 $ |
| Qualitätsprüfungen bestanden | 12/12 | 22/23 |

Am meisten bringt der Hinweis bei vielen unabhängigen Tools: Hüttenwanderung 12,5 → 8,3 Aufrufe, Rad zum Bahnhof 5,0 → 3,5. Die Werte streuen stark (Hüttenwanderung zwischen 6 und 12 Aufrufen). Die eine nicht bestandene Prüfung war eine berechtigte Rückfrage (die Anfrage nannte „nächsten Samstag“ an einem Freitag); der Fall ist inzwischen eindeutig formuliert.

Nicht übernommen: `LLM_REASONING_EFFORT=low` senkte die Ausgabe-Tokens auf etwa ein Viertel, ließ den Planer bei der Radtour mit Zug-Anreise aber in beiden Läufen nach Uhrzeiten fragen statt planen. Eine um ein Viertel gekürzte Fassung der Anweisungen sparte kaum (die Anweisungen kommen fast immer aus dem Prompt-Cache) und machte aus derselben Anfrage eine reine Bahnauskunft.

## Exporte

- `GET /api/adventures/{id}/pdf`: Druckversion mit Überblick, Karte (OpenStreetMap-Hintergrund, falls `MAP_TILE_URL` gesetzt), Höhenprofil, Etappen, An- und Abreise, Wetter, Packliste, Sicherheit und Quellen.
- `GET /api/adventures/{id}/gpx`: Track mit Höhen und Wegpunkten für Start, Etappenenden und Unterkünfte. Ohne berechnete Route enthält die Datei nur die Wegpunkte.

Beide Downloads gibt es als Schaltflächen in der Planansicht.

## Tracing mit Langfuse

`backend/app/observability.py` – optional. Mit `LANGFUSE_PUBLIC_KEY` und `LANGFUSE_SECRET_KEY` in der `.env` (Projekt anlegen auf [cloud.langfuse.com](https://cloud.langfuse.com), Keys unter *Settings → API Keys*) und einem Neustart des Backends (`docker compose up -d backend`) landet jede Chat-Nachricht als Trace in Langfuse:

- **Ein Trace je Nachricht** mit der Wurzel `chat-turn`: Eingabe ist die Nutzernachricht, Ausgabe die Antwort bzw. der Plantext, Metadaten enthalten das Ergebnis (`plan`, `question`, `answer`, `error`) und die Zahl der Tool-Aufrufe. Fehlgeschlagene Läufe sind als `ERROR` markiert.
- **Darunter:** der Intake-Agent `intake`, bei einer neuen Tour der Recherche-Agent aus der Vorab-Phase, dann der Agent `adventure-planner` mit jedem Modellaufruf als Generation (Modell, Tokens, Kosten, Reasoning-Zusammenfassung), die Tool-Aufrufe, darunter der Recherche-Agent `knowledge-researcher` mit der Wissenssuche `retrieve-knowledge` (Anfrage, Treffer mit Ähnlichkeit, Embedding) und die Relevanzprüfung `relevance-grader`.
- **Prompt- und Codestand:** `prompt_planner`, `prompt_intake`, `prompt_research` und `prompt_relevance` (kurzer Hash der jeweiligen `INSTRUCTIONS`) sowie `git_commit` stehen in den Metadaten jeder Nachricht, auch an den Beobachtungen darunter (`app/versions.py`). So lassen sich z. B. Validator-Retries vor und nach einer Prompt-Änderung vergleichen. Den Commit liest das Backend aus dem nur lesend eingebundenen `.git`. Er deckt auch Tool-Docstrings und Feldbeschreibungen ab; nicht committete Änderungen daran sind nicht erkennbar.
- **Sessions und Nutzer:** Alle Nachrichten eines Abenteuers bilden die Session `adventure-<id>`; als Nutzer wird die numerische ID übertragen, nicht die E-Mail.
- **Maskierte Wohnadresse:** Straße und Hausnummer aus dem Profil werden vor dem Export durch `[Adresse]` bzw. `[Straße]` ersetzt (auch in Tool-Argumenten, Geocoding-Ergebnissen und Reasoning). Ort und Koordinaten bleiben sichtbar, abgekürzte Schreibweisen wie „Nelkenstr.“ werden nicht erkannt.

Tests senden nie Traces. Evaluation und Seed-Skripte werden nicht getraced.

## Konfiguration (`.env`)

Vorlage ist `.env.example`. Sie muss jede Einstellung aus `backend/app/config.py` enthalten und darf keine unbekannten Variablen enthalten, außerdem müssen sich ihre Werte einlesen lassen. Das prüft GitHub Actions, sobald sich eine dieser Dateien ändert (`.github/workflows/config.yml`). Lokal geht das mit:

```bash
cd backend && python -m app.check_config
```

Wer eine Einstellung in `config.py` ergänzt, trägt sie also auch in `.env.example` ein. Variablen, die nicht über `config.py` gelesen werden (z. B. `OPENAI_API_KEY`), stehen in `EXTERNAL_VARIABLES` in `app/check_config.py`.

| Variable | Bedeutung |
|---|---|
| `LLM_MODEL` | PydanticAI-Modellname, z. B. `openai:gpt-4.1-mini`, `anthropic:claude-sonnet-5-5`, `ollama:llama3.3` |
| `LLM_REQUESTS_PER_MINUTE` | Anfragelimit des API-Keys je Modell; Intake, Planer, Recherche-Agent und Relevanzprüfung senden höchstens so viele Modellaufrufe je Minute und Modell und warten sonst. 0 = nicht drosseln. |
| `LLM_REASONING_EFFORT` | Optional: Reasoning-Aufwand des Planers bei Reasoning-Modellen (`minimal`, `low`, `medium`, `high`). Leer = Standard des Modells; `low` spart Tokens, verschlechterte aber die Planung (siehe „Planer messen“). |
| `INTAKE_MODEL` | Kleines Modell im ersten Knoten des Graphen; bestimmt vorab Orte und Startdatum, die vor dem Planer nachgeschlagen bzw. aufgelöst werden (Standard `openai:gpt-4o-mini`). Leer = aus. |
| `RESEARCH_MODEL` | Modell des Recherche-Agenten, an den der Planer die Suche in der Wissensbasis delegiert (Standard `openai:gpt-4.1-mini`). |
| `RELEVANCE_MODEL` | Kleines Modell, das die Treffer von `search_knowledge` vor der Weitergabe an den Agenten auf Relevanz prüft (Standard `openai:gpt-4o-mini`, eine gebündelte Bewertung je Recherche). Leer = nur Mindestähnlichkeit. Bei einem Fehler gehen die Treffer ungeprüft weiter. |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | Bei einem Wechsel: `EMBEDDING_DIM` anpassen, Migration für die Vektorspalte erzeugen, `python -m app.seed --force` |
| `ORS_API_KEY` | Optional, kostenlos unter openrouteservice.org (Free-Tarif: 200 Routen/Tag). Routing-Kette: ORS → BRouter (ohne Key) → weitere ORS-Profile → Luftlinien-Schätzung. Ohne Key wird direkt BRouter genutzt. |
| `NOMINATIM_USER_AGENT` | User-Agent mit Kontaktangabe für Nominatim, OSM-Kacheln und Transitous; deren Nutzungsrichtlinien verlangen ihn |
| `OVERPASS_URLS` | Kommagetrennte Overpass-Instanzen; nur Ersatz, falls die Unterkunftssuche über Nominatim scheitert |
| `TRANSIT_API_URL` | Fahrplanauskunft für An- und Abreise mit Bahn/ÖPNV. Standard ist die offene MOTIS-Instanz von [Transitous](https://transitous.org) (ohne Key; verlangt einen aussagekräftigen User-Agent, dafür wird `NOMINATIM_USER_AGENT` mitgeschickt); jede andere MOTIS-Instanz funktioniert ebenso. Leer = aus. |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Optional, aktivieren das Tracing mit Langfuse (siehe oben). `LANGFUSE_TRACING_ENABLED=false` schaltet es trotz Keys ab. |
| `LANGFUSE_BASE_URL` / `LANGFUSE_TRACING_ENVIRONMENT` | Langfuse-Instanz (Standard EU-Cloud `https://cloud.langfuse.com`) und Umgebung der Traces, z. B. `development` oder `production` |
| `GIT_COMMIT` | Commit für Traces und Evaluationsberichte; nur nötig, wenn kein `.git`-Verzeichnis eingebunden ist (z. B. eigenständiges Image). |
| `MAP_TILE_URL` | Kartenkacheln für den PDF-Export (Standard: OpenStreetMap, Tile-Policy beachten). Leer = PDF ohne Kartenhintergrund. |

Hinweis zu OpenAI: Ein Projekt mit niedrigem Ratenlimit (z. B. 5 Anfragen pro Minute) bremst den Agenten spürbar, weil jeder Tool-Schritt eine LLM-Anfrage ist und jede Wissenssuche eine weitere für die Relevanzprüfung kostet.

## Projektstruktur

```
backend/app/
  agent/       graph.py (LangGraph-Ablauf), intake.py (Intake), planner.py (Planer-Agent),
               research.py (Recherche-Agent), runner.py (Event-Streaming), data_sources.py (Datendienste),
               plan_schema.py, deps.py, models.py, rate_limit.py (Drosselung auf das Anfragelimit)
    tools/     geocode, routing (+ Gehzeit), weather, accommodation, huts, knowledge, research, sun, transit
  rag/         ingest.py (Chunking), embeddings.py, retrieve.py (pgvector-Suche), relevance.py (Relevanzprüfung),
               attribution.py + wikivoyage.py (Quellenangaben der Wissensbasis)
  evaluation/  retrieval.py + retrieval_cases.json (Messung der Suchqualität),
               planner.py + planner_cases.json (Aufwand und Ergebnisqualität des Planers)
  export/      pdf.py, gpx.py, basemap.py (OSM-Kartenhintergrund), filename.py
  api/         auth, users, adventures (inkl. PDF/GPX), chat (SSE), documents
  observability.py  Tracing mit Langfuse (inkl. Maskierung der Wohnadresse)
  versions.py       Prompt-Hashes und Git-Commit für Traces und Evaluationsberichte
  check_config.py   Prüft .env.example gegen config.py (läuft in GitHub Actions)
  seed/        Admin-Seed, Wikivoyage-Import, Fernweg-Import, Beispieldokumente (documents/*.md)
frontend/src/
  pages/       Login/Registrierung, Abenteuerliste, Planer, Profil, Admin (Nutzer, Wissensbasis)
  components/  PlanCard, RouteMap (Leaflet), ElevationProfile, JourneyCard, ToolCallBadge, ConfirmButton
docs/          agentic-rag.md (Agent und RAG im Detail)
```
