"""Shared test fixtures isolating tests from the host home directory."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point HOME to an empty temporary directory so tests never read host ~/.replux files."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.fixture
def permission_project(tmp_path: Path, _isolate_home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "project"
    project_config = root / ".replux"
    user_config = _isolate_home / ".replux"
    project_config.mkdir(parents=True)
    user_config.mkdir()
    (user_config / "permissions.yaml").write_text("allowed_paths: [../shared]\n", encoding="utf-8")
    (project_config / "permissions.yaml").write_text(
        "deny: [read_file(private.txt), read_file(guide.txt)]\nask: [read_file(review-*.txt)]\n", encoding="utf-8",
    )
    (project_config / "permissions.local.yaml").write_text(
        "mode: strict\nallow: [read_file(guide.txt)]\n", encoding="utf-8",
    )
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "reference.txt").write_text("Shared reference", encoding="utf-8")
    (root / "guide.txt").write_text("Project guide", encoding="utf-8")
    (root / "private.txt").write_text("Private draft", encoding="utf-8")
    monkeypatch.chdir(root)
    return root
