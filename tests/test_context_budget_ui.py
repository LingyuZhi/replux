"""The statusline and the provider share one estimate throughout a Turn."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea

from replux.agent import create_agent
from replux.config import load_config
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_context_budget import budgets
from tests.test_mcp_discovery import catalog, config_file, server, wait_blocked
from tests.test_mcp_tool_calls import load
from tests.test_permission_acceptance import tool_response
from tests.test_tool_batch import batch_events, read_call
from tests.tui_support import screen_lines, screen_text, text_color, widget_rows


def displayed_input_tokens(status: Static) -> float:
    count = str(status.content).removeprefix("Context ~").split(" / ")[0]
    return float(count[:-1]) * 1000 if count.endswith("k") else float(count)


@pytest.mark.parametrize("width", [56, 80, 120, 140])
async def test_statusline_keeps_mode_and_both_warnings_visible_as_the_draft_grows(
    width: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    config = replace(provider_config(), model="nova-code", context_window=16_000)
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(config, transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(width, 24)) as pilot:
        line = screen_lines(app)[-1]
        assert "Work Mode" in line and "bypassPermissions" in line and " / 16k" in line
        status = widget_rows(app, "#statusline")
        assert len(status) == (1 if width >= 128 else 2)
        assert "nova-code · auto · ~/workspace" in status[0]
        assert ("/ commands" in line) == (width >= 80)
        assert "░" not in line and "█" not in line
        assert ("%" in line) == (width >= 80)
        red, green, blue = text_color(app, "Work Mode")
        assert green > max(red, blue)
        normal = text_color(app, "Context")
        await pilot.press(*"/plan", "enter")
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "文" * 13_000
        await pilot.pause()
        line = screen_lines(app)[-1]
        assert "Plan Mode" in line and "bypassPermissions" in line and "High" in line and "16k" in line
        red, green, blue = text_color(app, "Plan Mode")
        assert blue > red > green
        warning = text_color(app, "High")
        assert warning != normal and warning == text_color(app, "bypassPermissions")
        if width >= 80:
            percent = 100 * agent.context_budget(prompt.text).input_tokens // config.context_window
            assert percent > 100 and f"({percent}%)" in line
            assert text_color(app, f"({percent}%)") == warning
        prompt.text = "/status"
        await pilot.pause()
        assert "High" not in screen_lines(app)[-1] and not transport.requests


async def test_resizing_keeps_both_warnings_and_the_complete_context_window() -> None:
    events = reply_events()
    events[0]["message"]["usage"].update(input_tokens=105_000, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    config = replace(provider_config(), context_window=131_072, model="deepseek-v4.1-flash-1017")
    agent = create_agent(config, transport=RecordingTransport(ControlledSSE(events)), permission_mode="bypassPermissions")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.press("h", "i", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        for width in (56, 74, 80, 120, 128, 140):
            await pilot.resize_terminal(width, 24)
            await pilot.pause()
            line = screen_lines(app)[-1]
            for item in ("Work Mode", "bypassPermissions", "High", "~105.", "131.1k"):
                assert item in line
            model_row = widget_rows(app, "#statusline")[0]
            assert config.model in model_row and "workspace" in model_row
            assert ("(80%)" in line) == (width >= 80)
            assert ("/ commands" in line) == (width not in {56, 128})


async def test_statusline_keeps_the_end_of_a_long_path_and_restores_it_after_resize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = Path.cwd() / "projects" / "a-long-directory-name" / "工作区" / "replux"
    path.mkdir(parents=True)
    monkeypatch.chdir(path)
    config = replace(provider_config(), model="deepseek-v4.1-flash-1017", thinking_effort="high")
    agent = create_agent(config, transport=RecordingTransport(ControlledSSE()))
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(56, 24)) as pilot:
        await pilot.pause()
        top, bottom = widget_rows(app, "#statusline")
        assert f"{config.model} · high · …/工作区/replux" in top
        assert "Work Mode" in bottom and "Context ~" in bottom
        await pilot.resize_terminal(180, 30)
        await pilot.pause()
        [row] = widget_rows(app, "#statusline")
        assert f"{config.model} · high · ~/workspace/projects/a-long-directory-name/工作区/replux" in row
        assert "Work Mode" in row and "Context ~" in row


@pytest.mark.parametrize("protocol,width", [("anthropic", 80), ("openai", 120)])
async def test_statusline_tracks_drafts_steps_and_mode_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, width: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("文" * 6000, encoding="utf-8")
    read = batch_events(protocol, (read_call("read", "notes"),))
    response = read[0]["message"] if protocol == "anthropic" else read[-1]["response"]
    del response["usage"]
    first = ControlledSSE(read, gate_after=0)
    second = ControlledSSE(reply_events(protocol), gate_after=0)
    transport = RecordingTransport([first, second])
    config = replace(provider_config(protocol), context_window=64_000)
    agent = create_agent(config, transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(width, 26)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        status = app.query_one("#context-budget", Static)
        empty = str(status.content)
        assert empty.startswith("Context ~") and empty.endswith(" / 64k")
        assert empty in screen_text(app)
        prompt.text = "read notes " + "文" * 3000
        await pilot.pause()
        draft = str(status.content)
        assert draft != empty and not transport.requests
        try:
            await pilot.press("enter")
            await asyncio.wait_for(first.blocked.wait(), 2)
            await pilot.pause()
            assert status.content == draft
            prompt.text = "next " + "字" * 3000
            await pilot.pause()
            assert status.content == draft
            first.release.set()
            await asyncio.wait_for(second.blocked.wait(), 3)
            async with asyncio.timeout(2):
                while status.content == draft:
                    await pilot.pause()
            used, window = budgets(json.loads(transport.requests[-1].content))[-1]
            assert window == 64_000 and status.content != draft
            assert abs(displayed_input_tokens(status) - used) <= 50
            for label in (str(status.content), "Work Mode", "bypassPermissions", "Ctrl+C to cancel"):
                assert label in screen_text(app)
        finally:
            first.release.set()
            second.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert prompt.text.startswith("next ") and str(status.content) in screen_text(app)
        prompt.clear()
        await pilot.pause()
        idle = str(status.content)
        assert " / 64k" in idle and idle != empty
        prompt.text = "/plan"
        await pilot.press("enter")
        await pilot.pause()
        assert str(status.content) != idle and "Plan Mode" in screen_text(app)
        assert len(transport.requests) == 2
        assert "<context-budget>" not in screen_text(app)


async def test_first_draft_includes_the_mcp_catalog_as_soon_as_discovery_finishes(tmp_path: Path) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "pages", "gate")}))
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(90, 30)) as pilot:
        await wait_blocked(log)
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "What tools are available?"
        await pilot.pause()
        status = app.query_one("#context-budget", Static)
        before = displayed_input_tokens(status)
        log.with_suffix(".release").touch()
        async with asyncio.timeout(3):
            while agent.mcp_servers["docs"].state == "starting":
                await pilot.pause()
        await pilot.pause()
        ready = displayed_input_tokens(status)
        assert ready > before and not transport.requests
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        body = json.loads(transport.requests[0].content)
        assert "docs/lookup" in body["tools"][-1]["description"]
        assert abs(ready - budgets(body)[0][0]) <= 50


async def test_statusline_includes_newly_loaded_mcp_tools_without_reported_usage(tmp_path: Path) -> None:
    docs = catalog(tmp_path / "docs", {
        "name": "search", "inputSchema": {"type": "object", "description": "文" * 6000},
    })
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    reply = reply_events(text="Loaded.")
    del reply[0]["message"]["usage"]
    waiting = ControlledSSE(reply, gate_after=0)
    transport = RecordingTransport([tool_response("anthropic", load("load", "docs/search")), waiting])
    app = RepluxApp(create_agent(config, transport=transport), model=config.model)
    async with app.run_test(size=(90, 30)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        status = app.query_one("#context-budget", Static)
        try:
            prompt.text = "Load search."
            await pilot.press("enter")
            await asyncio.wait_for(waiting.blocked.wait(), 3)
            await pilot.pause(0.15)
            initial, current = budgets(json.loads(transport.requests[1].content))
            assert current[0] > initial[0] + 6000
            assert abs(displayed_input_tokens(status) - current[0]) <= 50
        finally:
            waiting.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert str(status.content) in screen_text(app) and " / 128k" in str(status.content)
        assert displayed_input_tokens(status) > current[0]
