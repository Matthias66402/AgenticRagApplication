"""Prompt- und Codestand für Evaluationsberichte und Traces: Welche Fassung hat dieses Ergebnis erzeugt?

Der Hash je Prompt zeigt, ob sich die Anweisungen selbst geändert haben (auch ohne Commit). Der Git-Commit deckt den
Rest ab, der ebenfalls zum Prompt gehört: Tool-Docstrings, Feldbeschreibungen, Retry-Hinweise, dynamische Anweisungen.
Nicht committete Änderungen daran sind nicht erkennbar.
"""

import hashlib
import re
from pathlib import Path

from app.agent import intake, planner, research
from app.config import ROOT_DIR, get_settings
from app.rag import relevance

# Im Container bindet docker-compose.yml das Verzeichnis nur lesend unter demselben relativen Pfad ein
GIT_DIR = ROOT_DIR / ".git"
COMMIT = re.compile(r"[0-9a-f]{40,64}")
SHORT_COMMIT_CHARS = 12
HASH_CHARS = 8


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:HASH_CHARS]


def prompt_hashes() -> dict[str, str]:
    """Kurzer Hash der Anweisungen je Agent."""
    return {
        "planner": prompt_hash(planner.INSTRUCTIONS),
        "intake": prompt_hash(intake.INSTRUCTIONS),
        "research": prompt_hash(research.INSTRUCTIONS),
        "relevance": prompt_hash(relevance.INSTRUCTIONS),
    }


def read_commit(git_dir: Path) -> str | None:
    """Aktueller Commit aus den Git-Dateien (im Container gibt es kein `git`); None, wenn nicht ermittelbar."""
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):  # ausgecheckter Commit ohne Branch, z. B. in GitHub Actions
            return head if COMMIT.fullmatch(head) else None
        ref = head.removeprefix("ref: ")
        if (git_dir / ref).is_file():
            commit = (git_dir / ref).read_text(encoding="utf-8").strip()
            return commit if COMMIT.fullmatch(commit) else None
        # Nach `git gc` bzw. frischem Klon stehen Branches gesammelt in packed-refs: "<commit> <ref>" je Zeile
        for line in (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines():
            commit, _, name = line.partition(" ")
            if name == ref and COMMIT.fullmatch(commit):
                return commit
    except OSError:
        pass
    return None


def git_commit() -> str | None:
    """Gekürzter Commit; ohne .git-Verzeichnis aus GIT_COMMIT (z. B. eigenständiges Image).

    Bewusst ohne Cache: Nach einem Commit ohne weitere Dateiänderung lädt der Hot-Reload den Prozess nicht neu.
    """
    commit = read_commit(GIT_DIR) or get_settings().git_commit.strip()
    return commit[:SHORT_COMMIT_CHARS] or None


def version_metadata() -> dict[str, str]:
    """Flache Schlüssel zum Filtern der Traces in Langfuse, z. B. `prompt_planner`."""
    metadata = {f"prompt_{name}": value for name, value in prompt_hashes().items()}
    return metadata | {"git_commit": git_commit() or "unknown"}
