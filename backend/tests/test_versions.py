from pathlib import Path

import pytest

from app import versions
from app.agent import planner
from app.config import get_settings

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_commit_from_branch_file(tmp_path: Path) -> None:
    write(tmp_path / "HEAD", "ref: refs/heads/main\n")
    write(tmp_path / "refs/heads/main", f"{COMMIT}\n")
    assert versions.read_commit(tmp_path) == COMMIT


def test_commit_from_packed_refs(tmp_path: Path) -> None:
    write(tmp_path / "HEAD", "ref: refs/heads/main\n")
    write(
        tmp_path / "packed-refs",
        f"# pack-refs with: peeled fully-peeled sorted\n{'f' * 40} refs/heads/main-alt\n{COMMIT} refs/heads/main\n",
    )
    assert versions.read_commit(tmp_path) == COMMIT


def test_commit_from_detached_head(tmp_path: Path) -> None:
    write(tmp_path / "HEAD", f"{COMMIT}\n")
    assert versions.read_commit(tmp_path) == COMMIT


def test_commit_falls_back_to_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(versions, "GIT_DIR", tmp_path / "fehlt")
    monkeypatch.setattr(get_settings(), "git_commit", COMMIT)
    assert versions.git_commit() == COMMIT[:12]

    monkeypatch.setattr(get_settings(), "git_commit", "")
    assert versions.git_commit() is None
    assert versions.version_metadata()["git_commit"] == "unknown"


def test_only_the_changed_prompt_gets_a_new_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    before = versions.prompt_hashes()
    monkeypatch.setattr(planner, "INSTRUCTIONS", planner.INSTRUCTIONS + "Neu.")
    after = versions.prompt_hashes()
    assert {name for name in before if before[name] != after[name]} == {"planner"}
    assert versions.version_metadata()["prompt_planner"] == after["planner"]
