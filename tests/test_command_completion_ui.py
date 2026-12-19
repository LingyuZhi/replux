"""Command discovery and completion from the terminal prompt."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from textual.widgets import TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.commands import CommandContext, CommandRegistry, CommandResult, create_command_registry
from replux.config import load_config
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config
from tests.test_mcp_discovery import config_file, records, server
from tests.tui_support import screen_lines, screen_text, text_color, text_position, widget_rows


def recording_app() -> tuple[RepluxApp, list[str]]:
    dispatched: list[str] = []

    def record(context: CommandContext) -> CommandResult:
        dispatched.append(context.input.raw)
        return CommandResult("Done.")

    agent = create_agent(provider_config(), transport=RecordingTransport(ControlledSSE()))
    registry = CommandRegistry()
    for command in create_command_registry(agent.skills).complete():
        registry.register(replace(command, type="local", handler=record))
    return RepluxApp(agent, model="test", registry=registry), dispatched


@pytest.mark.parametrize("width", [56, 80, 120])
async def test_arrows_scroll_all_commands_and_click_only_fills_the_visible_row(width: int) -> None:
    app, dispatched = recording_app()
    async with app.run_test(size=(width, 24)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press("/")
        lines = widget_rows(app, "#command-candidates")
        for row, name in zip(lines, ["help", "status", "plan", "work", "review", "compact"], strict=True):
            assert f"/{name}" in row
        await pilot.press(*(["down"] * 12))
        lines = widget_rows(app, "#command-candidates")
        for row, name in zip(lines, ["memory", "model", "permission", "mcp", "clear", "exit"], strict=True):
            assert f"/{name}" in row
        assert "› /" in widget_rows(app, "#prompt")[0] and prompt.has_focus
        await pilot.click(offset=text_position(app, "/clear"))
        assert prompt.has_focus and prompt.text == "/clear" and dispatched == []
        await pilot.press("enter")
        assert dispatched == ["/clear"]


async def test_enter_on_a_single_prefix_completes_before_starting_a_new_session() -> None:
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(provider_config(), transport=transport)
    original = agent.session.meta.id
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press("/", "c", "l", "enter")
        assert prompt.has_focus and prompt.text == "/clear" and prompt.cursor_location == (0, 6)
        assert agent.session.meta.id == original
        await pilot.press("enter")
        assert agent.session.meta.id != original and not prompt.text
        assert not transport.requests


async def test_enter_distinguishes_initial_highlight_from_arrow_selection_and_tab() -> None:
    app, dispatched = recording_app()
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press("/", "s", "down", "tab")
        assert prompt.has_focus and prompt.text == "/session" and not dispatched
        await pilot.press("enter", "/", "s", "down", "enter")
        assert dispatched == ["/session", "/session"]
        await pilot.press("/", "s", "enter")
        assert prompt.text == "/status" and len(dispatched) == 2
        await pilot.press("enter", "/", "s", "down", "up", "enter")
        assert dispatched[2:] == ["/status", "/status"]
        await pilot.press("/", "c", "down", "l", "enter")
        assert prompt.text == "/clear" and len(dispatched) == 4
        await pilot.press("enter")
        assert dispatched[4:] == ["/clear"]


@pytest.mark.parametrize(("alias", "completion"), [
    ("H", "/help"), ("compress", "/compact "), ("sessions", "/session"),
    ("permissions", "/permission "), ("NeW", "/clear"), ("quit", "/exit"),
])
async def test_alias_has_one_canonical_candidate_but_enter_dispatches_the_original(
    alias: str, completion: str,
) -> None:
    app, dispatched = recording_app()
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = f"/{alias}"
        await pilot.pause()
        assert "Ready" in widget_rows(app, "#activity")[0]
        [row] = widget_rows(app, "#command-candidates")
        assert completion.rstrip() in row
        await pilot.press("tab")
        assert prompt.has_focus and prompt.text == completion and not dispatched
        prompt.text = f"/{alias}"
        await pilot.press("enter")
        assert dispatched == [f"/{alias}"]


async def test_free_text_shows_usage_and_keeps_multiline_editing_and_focus_navigation() -> None:
    app, dispatched = recording_app()
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press("/", "p", "l", "tab", "a", "ctrl+j", "space", "space", "/", "h")
        assert "/plan [task]" in screen_text(app) and "Add a task" in screen_text(app)
        await pilot.press("up")
        assert prompt.cursor_location[0] == 0
        await pilot.press("tab")
        assert not prompt.has_focus and prompt.text == "/plan a\n  /h" and not dispatched
        await pilot.press("shift+tab", "enter")
        assert dispatched == ["/plan a\n  /h"]


async def test_permission_candidates_insert_canonical_spelling_and_only_confirm_on_enter() -> None:
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press("/", "p", "e", "tab", "a")
        assert "acceptEdits" in screen_text(app) and "auto" in screen_text(app)
        await pilot.press("c", "c", "e", "p", "t", "e", "tab")
        assert prompt.text == "/permission acceptEdits" and prompt.has_focus
        assert str(agent.permission_mode) == "default"
        await pilot.press("enter")
        assert str(agent.permission_mode) == "acceptEdits" and not prompt.text
        prompt.text = "/permissions a"
        await pilot.press("down")
        assert "▸ auto" in screen_text(app)
        await pilot.press("enter")
        assert str(agent.permission_mode) == "auto" and not prompt.text and not transport.requests


async def test_mcp_completes_actions_then_exact_server_names_without_running_them(tmp_path: Path) -> None:
    docs, archive = tmp_path / "docs", tmp_path / "archive"
    config = load_config(config_file(tmp_path / "config.yaml", {
        " Team  Docs ": server(docs, "issues"), "API Archive": server(archive),
    }))
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(notifications=True) as pilot:
        await asyncio.wait_for(agent.wait_for_mcp(), 3)
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press("/", "m", "c", "tab")
        tools, reconnect = widget_rows(app, "#command-candidates")
        assert "tools" in tools and "reconnect" in reconnect
        await pilot.press("tab")
        assert prompt.text == "/mcp tools " and "Team  Docs" in screen_text(app)
        await pilot.click(offset=text_position(app, "Team  Docs"))
        assert prompt.text == "/mcp tools  Team  Docs " and prompt.has_focus
        assert "create_issue" not in screen_text(app)
        await pilot.press("enter")
        assert "create_issue" in screen_text(app)

        await pilot.press("/", "m", "c", "p", "space", "down", "enter")
        assert prompt.text == "/mcp reconnect " and "Usage:" not in screen_text(app)
        await pilot.press("a", "p", "tab")
        assert prompt.text == "/mcp reconnect API Archive"
        assert sum("pid" in row for row in records(archive)) == 1
        await pilot.press("enter")
        await asyncio.wait_for(agent.wait_for_mcp(), 3)
        assert sum("pid" in row for row in records(archive)) == 2
        assert not prompt.text and not transport.requests


async def test_each_mcp_server_has_one_click_target_even_for_a_multiline_name(tmp_path: Path) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "Team\nDocs": server(tmp_path / "docs", enabled=False),
    }))
    agent = create_agent(config, transport=RecordingTransport(ControlledSSE()))
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/mcp tools "
        await pilot.pause()
        assert r"Team\nDocs" in widget_rows(app, "#command-candidates")[0]
        await pilot.click(offset=text_position(app, "Docs"))
        assert prompt.text == "/mcp tools Team\nDocs" and prompt.has_focus
        await pilot.press("enter")
        assert "(disabled)" in screen_text(app) and not prompt.text


async def test_permission_menu_marks_the_current_mode_and_confirms_or_cancels() -> None:
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(56, 24), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press(*"/permission", "enter")
        screen = screen_text(app)
        assert "✓ default" in screen and "Confirm each" in screen and "Skip prompts" in screen
        for mode in ("strict", "default", "acceptEdits", "auto", "bypassPermissions"):
            assert mode in screen
        await pilot.press("up", "escape")
        assert prompt.has_focus and not prompt.text and str(agent.permission_mode) == "default"
        prompt.text = "/permissions"
        await pilot.press("enter", "down", "enter")
        assert prompt.has_focus and "acceptEdits" in screen_lines(app)[-1]
        prompt.text = "/permission"
        await pilot.press("enter")
        assert "✓ acceptEdits" in screen_text(app)
        await pilot.press("down", "down", "enter")
        assert str(agent.permission_mode) == "bypassPermissions"
        assert "Prompts are bypassed" in screen_text(app) and not transport.requests


async def test_busy_rows_explain_why_and_remain_inert_until_the_turn_finishes() -> None:
    stream = ControlledSSE(gate_after=0)
    transport = RecordingTransport(stream)
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(56, 24)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        try:
            await pilot.press("g", "o", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            await pilot.press("/")
            rows = widget_rows(app, "#command-candidates")
            assert "Ctrl+C to cancel" in widget_rows(app, "#activity")[0] and "Busy" in rows[2]
            assert "/review" in rows[4] and "Busy" in rows[4]
            assert "Busy" not in rows[1] and "Busy" not in rows[5]
            y = app.query_one("#command-candidates").region.y
            assert sum(text_color(app, "/plan", row=y + 2)) < sum(text_color(app, "/status", row=y + 1))
            await pilot.click(offset=text_position(app, "/plan [task]"))
            assert prompt.text == "/" and prompt.has_focus
            await pilot.press("down", "down", "enter", "tab")
            assert prompt.text == "/" and agent.mode == "work"
            await pilot.press("p", "l", "a", "n", "space", "a", "ctrl+j", "b", "up")
            assert prompt.cursor_location[0] == 0 and "/plan [task]" in widget_rows(app, "#command-candidates")[0]
            await pilot.press("tab")
            assert not prompt.has_focus and prompt.text == "/plan a\nb"
            await pilot.press("shift+tab")
            prompt.text = "/pl"
            await pilot.press("enter")
            assert prompt.text == "/pl" and "Busy" in widget_rows(app, "#command-candidates")[0]
        finally:
            stream.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert "Busy" not in widget_rows(app, "#command-candidates")[0] and prompt.has_focus
        await pilot.press("tab")
        assert prompt.text == "/plan " and len(transport.requests) == 1


async def test_cancellation_disables_queued_compaction_without_reopening_dismissed_candidates() -> None:
    stream = ControlledSSE(gate_after=0)
    stream.release_close.clear()
    transport = RecordingTransport(stream)
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        try:
            await pilot.press("g", "o", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            await pilot.press("/", "c", "o", "m", "ctrl+c")
            await asyncio.wait_for(stream.closing.wait(), 3)
            row = widget_rows(app, "#command-candidates")[0]
            assert "/compact" in row and "Wait for cleanup" in row
            await pilot.press("tab", "left", "escape")
            assert prompt.text == "/com" and prompt.cursor_location == (0, 3)
        finally:
            stream.release_close.set()
        with pytest.raises(WorkerCancelled):
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert "Ready" in widget_rows(app, "#activity")[0] and len(transport.requests) == 1
        await pilot.press("tab")
        assert not prompt.has_focus and prompt.text == "/com"


async def test_escape_dismisses_completions_then_cancels_streaming_without_losing_the_draft() -> None:
    stream = ControlledSSE(gate_after=2)
    transport = RecordingTransport(stream)
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model=provider_config().model)
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        try:
            await pilot.press("g", "o", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            await pilot.press("/", "m", "o", "escape")
            assert not app.query_one("#command-candidates").display and not stream.cancelled.is_set()
            assert prompt.text == "/mo"
            await pilot.press("escape")
            await asyncio.wait_for(stream.cancelled.wait(), 3)
            await agent.wait_idle()
            await pilot.pause()
            assert prompt.text == "/mo" and "Cancelled after" in screen_text(app)
            assert agent.session.read_turns()[0].reason == "cancelled"
        finally:
            stream.release.set()


async def test_turn_finishing_keeps_the_users_explicit_choice() -> None:
    stream = ControlledSSE(gate_after=0)
    agent = create_agent(provider_config(), transport=RecordingTransport(stream))
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        try:
            await pilot.press("g", "o", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            await pilot.press("/", "down")
        finally:
            stream.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.press("enter")
        assert "Session ID" in screen_text(app)


async def test_moving_over_a_disabled_command_does_not_select_a_future_argument() -> None:
    stream = ControlledSSE(gate_after=0)
    agent = create_agent(provider_config(), transport=RecordingTransport(stream))
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        try:
            await pilot.press("g", "o", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            prompt.text = "/permission b"
            await pilot.press("down")
            assert "Busy" in widget_rows(app, "#command-candidates")[0]
        finally:
            stream.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.press("enter")
        assert agent.permission_mode == "default" and prompt.text == "/permission bypassPermissions"
