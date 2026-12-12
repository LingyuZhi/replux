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
from tests.test_mcp_discovery import catalog, config_file
from tests.test_mcp_tool_calls import load
from tests.test_permission_acceptance import tool_response
from tests.test_tool_batch import batch_events, read_call
from tests.tui_support import screen_text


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
            await pilot.pause(0.15)
            used, window = budgets(json.loads(transport.requests[-1].content))[-1]
            assert window == 64_000 and status.content != draft
            assert abs(float(str(status.content).split("~")[1].split("k")[0]) * 1000 - used) <= 50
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
            assert abs(float(str(status.content).split("~")[1].split("k")[0]) * 1000 - current[0]) <= 50
        finally:
            waiting.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert str(status.content) in screen_text(app) and " / 128k" in str(status.content)
        assert float(str(status.content).split("~")[1].split("k")[0]) * 1000 > current[0]
