"""Local MCP commands and cancellation through the terminal UI."""

import asyncio
from pathlib import Path

import pytest
from textual.pilot import Pilot
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.cli import create_app
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport
from tests.test_mcp_discovery import catalog, config_file, records, server, wait_blocked
from tests.test_mcp_reconnect import assert_processes_reaped
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import text_response, tool_response
from tests.tui_support import screen_text


async def wait_for_cancellation(app: RepluxApp) -> None:
    try:
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=3)
    except WorkerCancelled:
        pass


async def wait_for_approval(app: RepluxApp, pilot: Pilot[None]) -> str:
    async with asyncio.timeout(4):
        while "Allow once" not in (panel := screen_text(app)):
            await pilot.pause()
        return panel


async def test_review_mcp_arguments_and_grant_access_from_the_keyboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "docs"
    docs = server(log, tool_aliases={"lookup": "search"}, env={"TOKEN": "server-secret"})
    path = config_file(tmp_path / "config.yaml", {"docs": docs})
    args = {
        "path": "notes.txt", "query": "begin-" + "x" * 75 + "-end",
        "filters": {"tag": "[bold]literal[/bold]"}, "topics": [*range(30), "last-topic", None],
        "limit": 12, "include": "last-field",
    }
    transport = RecordingTransport([
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("first", "mcp__docs__search", **args)),
        tool_response("anthropic", call("second", "mcp__docs__search", path="other.txt")),
        text_response("anthropic", "Searched both files."),
    ])
    app = create_app(["--config", str(path)], transport=transport)
    async with app.run_test(size=(96, 28)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Search both files."
        await pilot.press("enter")
        panel = await wait_for_approval(app, pilot)
        assert "Server: docs" in panel and "Tool: lookup" in panel
        assert 'path="notes.txt"' in panel and 'query="begin-' in panel and '…"' in panel
        assert "filters={…}" in panel and "topics=[…]" in panel and "2 more" in panel
        assert all(value not in panel for value in ("-end", "last-field", "literal", "last-topic", "server-secret"))
        assert "Session and permanent approvals allow mcp__docs__search with any arguments." in panel
        assert "E expand arguments" in panel
        assert all(option in panel for option in ("1. Allow once", "2. Allow for session", "3. Always allow", "4. Deny"))

        await pilot.press("e")
        expanded = screen_text(app)
        assert "E collapse arguments" in expanded and "-end" in expanded
        assert "[bold]literal[/bold]" in expanded and "server-secret" not in expanded
        await pilot.press("shift+tab", "end")
        await pilot.wait_for_scheduled_animations()
        bottom = screen_text(app)
        assert "last-topic" in bottom and "null" in bottom and "last-field" in bottom
        assert "server-secret" not in bottom
        assert not any(m.get("method") == "tools/call" for m in records(log))
        await pilot.press("tab", "e")
        assert "E expand arguments" in screen_text(app) and "last-field" not in screen_text(app)
        await pilot.press("down", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=4)
        assert app.focused is prompt and "Searched both files." in screen_text(app)
    assert [m["params"]["arguments"] for m in records(log) if m.get("method") == "tools/call"] == [
        args, {"path": "other.txt"},
    ]


async def test_strict_mcp_approval_shows_short_values_and_only_once_or_deny(tmp_path: Path) -> None:
    log = tmp_path / "docs"
    path = config_file(tmp_path / "config.yaml", {"docs": server(log)})
    transport = RecordingTransport([
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("query", "mcp__docs__lookup", count=2, exact=False, since=None)),
        text_response("anthropic", "Skipped the search."),
    ])
    app = create_app(["--config", str(path), "--permission-mode", "strict"], transport=transport)
    async with app.run_test(size=(80, 16)) as pilot:
        app.query_one("#prompt", TextArea).text = "Look this up."
        await pilot.press("enter")
        assert "Tool: load_mcp_tools" in await wait_for_approval(app, pilot)
        await pilot.press("1")
        await pilot.pause()
        panel = screen_text(app)
        assert "Tool: lookup" in panel and "1. Allow once" in panel and "2. Deny" in panel
        assert all(pair in panel for pair in ("count=2", "exact=false", "since=null"))
        assert all(label not in panel for label in ("expand arguments", "Allow for session", "Always allow", "any arguments"))
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=4)
        assert "Skipped the search." in screen_text(app)
    assert not any(m.get("method") == "tools/call" for m in records(log))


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


async def test_ctrl_c_keeps_the_draft_until_the_pending_mcp_call_is_cleaned_up(tmp_path: Path) -> None:
    log = tmp_path / "docs"
    path = config_file(
        tmp_path / "config.yaml", {"docs": server(log, "outcomes", "pause-input")}, context_window=256_000,
    )
    lookup = "mcp__docs__lookup"
    # A full stdin pipe holds the SDK's cancellation notification until the server resumes reading.
    transport = RecordingTransport([
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response(
            "anthropic", call("send", lookup, query="pending", text="x" * (512 * 1024)), call("later", lookup),
        ),
        tool_response("anthropic", call("check", lookup, query="status")),
        text_response("anthropic", "Checked the status."),
    ])
    app = create_app(["--config", str(path), "--permission-mode", "bypassPermissions"], transport=transport)
    async with app.run_test(size=(100, 36)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        status = app.query_one("#status", Static)
        try:
            prompt.text = "Send the query."
            await pilot.press("enter")
            async with asyncio.timeout(4):
                while lookup not in str(status.content):
                    await pilot.pause()
            await pilot.press("ctrl+c")
            prompt.text = "Check the status."
            await pilot.press("enter")
            assert status.content == "Cancelling…" and prompt.text == "Check the status."
            assert len(transport.requests) == 2
        finally:
            log.with_suffix(".release").touch()
        await wait_for_cancellation(app)
        await pilot.pause()
        text = screen_text(app)
        assert "Cancelled after" in text and "Outcome unknown." in text and "Skipped" in text
        assert status.content == "Ready" and prompt.text == "Check the status."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=4)
        await pilot.pause()
        assert not prompt.text and "Checked the status." in screen_text(app)
    messages = records(log)
    sent, check = [m for m in messages if m.get("method") == "tools/call"]
    assert [m["params"]["requestId"] for m in messages if m.get("method") == "notifications/cancelled"] == [sent["id"]]
    assert check["params"]["arguments"] == {"query": "status"}


async def test_manual_reconnect_after_initial_failure_is_local_and_idle_exit_reaps_both_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    docs, archive = tmp_path / "docs", tmp_path / "archive"
    docs.with_suffix(".offline").touch()
    path = config_file(tmp_path / "selected.yaml", {
        "docs": server(docs, "pages", "gate"), "archive": server(archive),
        "off": server(tmp_path / "disabled", enabled=False),
    })
    transport = RecordingTransport([text_response("anthropic", "First reply."), text_response("anthropic", "Done.")])
    app = create_app(["--config", str(path)], transport=transport)
    async with app.run_test(size=(110, 40)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "First question."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=4)
        for command in ("/mcp", "/mcp reconnect off", "/mcp reconnect missing"):
            prompt.text = command
            await pilot.press("enter")
        text = screen_text(app)
        assert "docs (stdio) failed" in text and "protocol error" in text
        assert "disabled: off" in text and "Unknown MCP server: missing" in text
        assert sum("pid" in entry for entry in records(docs)) == 1
        docs.with_suffix(".offline").unlink()
        prompt.text = "/mcp reconnect docs"
        await pilot.press("enter")
        await wait_blocked(docs)
        assert not prompt.text and len(transport.requests) == 1
        docs.with_suffix(".release").touch()
        prompt.text = "Second question."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=4)
        prompt.text = "/mcp tools docs"
        await pilot.press("enter")
        assert "browse (not loaded)" in screen_text(app)
        assert len(app.query(".user-message")) == 2
        await pilot.press("ctrl+c")
        assert not app.is_running
    assert transport.closed and not (tmp_path / "disabled").exists()
    first, second = transport.requests
    assert b"docs/lookup" not in first.content and b"docs/browse" in second.content
    assert b"First reply." in second.content and b"/mcp" not in second.content
    for log, count in ((docs, 2), (archive, 1)):
        assert records(log)[-1] == {"eof": True}
        assert_processes_reaped(log, starts=count)


@pytest.mark.parametrize("command", ["/mcp tools docs", "/mcp reconnect docs"])
async def test_mcp_command_stays_in_the_prompt_during_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str,
) -> None:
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
            prompt.text = command
            await pilot.press("enter")
            await pilot.pause()
            assert prompt.text == command and "Cancel the active Turn" in screen_text(app)
            assert "lookup (not loaded)" not in screen_text(app)
        finally:
            pending.release_close.set()
        await wait_for_cancellation(app)
        await pilot.press("enter")
        await pilot.pause()
        expected = "Reconnecting" if "reconnect" in command else "lookup (not loaded)"
        assert not prompt.text and expected in screen_text(app)
    assert len(transport.requests) == 1
