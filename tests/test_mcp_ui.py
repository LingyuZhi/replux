"""Local MCP commands and cancellation through the terminal UI."""

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.cli import create_app
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport
from tests.test_mcp_discovery import catalog, config_file, records, server, wait_blocked
from tests.test_permission_acceptance import text_response, tool_response
from tests.tui_support import screen_text


async def wait_for_cancellation(app: RepluxApp) -> None:
    try:
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
    except WorkerCancelled:
        pass


async def test_mcp_shows_loaded_tools_and_skipped_definitions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    schema = {"type": "object"}
    ping = {"name": "ping", "inputSchema": schema}
    docs = catalog(
        tmp_path / "docs.jsonl", ping, {"name": "bad"},
        {"name": "lookup", "inputSchema": schema}, {"name": "search", "inputSchema": schema},
    )
    docs["tool_aliases"] = {"lookup": "search"}
    archive = catalog(tmp_path / "archive.jsonl", ping, {"name": "search.v2", "inputSchema": schema})
    archive["tool_aliases"] = {"search.v2": "search"}
    path = config_file(tmp_path / "selected.yaml", {"docs": docs, "archive": archive})
    transport = RecordingTransport([
        tool_response("anthropic", ("load", "load_mcp_tools", ('{"tools":["docs/ping","archive/search.v2"]}',))),
        text_response("anthropic", "Loaded."),
    ])
    app = create_app(["--config", str(path)], transport=transport)
    async with app.run_test(size=(110, 36)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Load ping and archive search."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        for command in ("/mcp", "/mcp tools docs", "/mcp tools archive"):
            prompt.text = command
            await pilot.press("enter")
            await pilot.pause()
        text = screen_text(app)
        assert "docs (stdio) ready · 1 available, 1 loaded · 3 skipped" in text
        assert "archive (stdio) ready · 2 available, 1 loaded" in text
        assert "ping (loaded)" in text and "ping (not loaded)" in text and "search.v2 (loaded)" in text
        assert "bad: missing inputSchema" in text
        assert "docs/lookup" in text and "docs/search" in text
        assert "mcp__docs__search" in text and "tool_aliases" in text
    assert len(transport.requests) == 2


async def test_mcp_shows_only_the_selected_config_without_sending_a_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    skipped = tmp_path / "skipped"
    for directory in (Path.home(), tmp_path):
        settings = directory / ".replux"
        settings.mkdir()
        config_file(settings / "config.yaml", {"other": server(skipped)})
    log = tmp_path / "docs"
    path = config_file(tmp_path / "selected.yaml", {
        "docs": server(log, "pages", "gate"),
        "archive": server(skipped, enabled=False),
        "absent": {"command": "nonexistent-secret-command"},
    })
    transport = RecordingTransport(ControlledSSE())
    app = create_app(["--config", str(path)], transport=transport)
    async with app.run_test(size=(110, 36)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await wait_blocked(log)
        prompt.text = "/mcp"
        await pilot.press("enter")
        await pilot.pause()
        text = screen_text(app)
        assert "docs (stdio) starting" in text
        assert "archive (stdio) disabled" in text
        assert "absent (stdio) failed" in text and "not found" in text
        assert "secret-command" not in text and "other (stdio)" not in text
        assert not prompt.text and not app.query(".user-message")
        prompt.text = "/mcp tools docs"
        await pilot.press("enter")
        await pilot.pause()
        assert not transport.requests and "lookup" not in screen_text(app)
        log.with_suffix(".release").touch()
        prompt.text = "ask after discovery"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        for command in ("/mcp", "/mcp tools docs"):
            prompt.text = command
            await pilot.press("enter")
            await pilot.pause()
            assert not prompt.text
        text = screen_text(app)
        assert "docs (stdio) ready" in text and "2 available, 0 loaded" in text
        assert "lookup (not loaded)" in text and "browse (not loaded)" in text
        assert len(app.query(".user-message")) == 1
    request, = transport.requests
    assert b"/mcp" not in request.content and b"ask after discovery" in request.content
    assert not skipped.exists()
    assert records(log)[-1] == {"eof": True}


async def test_ctrl_c_only_cancels_the_waiting_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "docs"
    path = config_file(tmp_path / "selected.yaml", {"docs": server(log, "pages", "gate")})
    pending = ControlledSSE(gate_after=0)
    transport = RecordingTransport(pending)
    app = create_app(["--config", str(path)], transport=transport)
    async with app.run_test(size=(100, 30), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        status = app.query_one("#status", Static)
        prompt.text = "cancel this question"
        await pilot.press("enter")
        await wait_blocked(log)
        await pilot.pause()
        assert status.content == "Waiting for MCP…" and not transport.requests
        prompt.text = "/mcp"
        await pilot.press("enter")
        await pilot.pause()
        assert "Cancel the active Turn" in screen_text(app) and prompt.text == "/mcp"
        await pilot.press("ctrl+c")
        await wait_for_cancellation(app)
        await pilot.pause()
        assert "Cancelled after" in screen_text(app) and "cancel this question" in screen_text(app)
        assert prompt.text == "/mcp" and not transport.requests
        await pilot.press("enter")
        await pilot.pause()
        assert "docs (stdio) starting" in screen_text(app)

        prompt.text = "send this question"
        await pilot.press("enter")
        assert status.content == "Waiting for MCP…"
        log.with_suffix(".release").touch()
        await asyncio.wait_for(pending.blocked.wait(), timeout=3)
        await pilot.pause()
        assert status.content == "Working…"
        pending.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
    request, = transport.requests
    assert b"send this question" in request.content
    assert b"cancel this question" not in request.content and b"/mcp" not in request.content
    assert sum("pid" in record for record in records(log)) == 1


async def test_mcp_tools_stays_in_the_prompt_during_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = config_file(tmp_path / "selected.yaml", {"docs": server(tmp_path / "docs")})
    pending = ControlledSSE(gate_after=0)
    pending.release_close.clear()
    transport = RecordingTransport(pending)
    app = create_app(["--config", str(path)], transport=transport)
    async with app.run_test(size=(100, 30), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        try:
            prompt.text = "working"
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), timeout=3)
            await pilot.press("ctrl+c")
            await asyncio.wait_for(pending.closing.wait(), timeout=3)
            prompt.text = "/mcp tools docs"
            await pilot.press("enter")
            await pilot.pause()
            assert prompt.text == "/mcp tools docs" and "Cancel the active Turn" in screen_text(app)
            assert "lookup (not loaded)" not in screen_text(app)
        finally:
            pending.release_close.set()
        await wait_for_cancellation(app)
        await pilot.press("enter")
        await pilot.pause()
        assert not prompt.text and "lookup (not loaded)" in screen_text(app)
    assert len(transport.requests) == 1
