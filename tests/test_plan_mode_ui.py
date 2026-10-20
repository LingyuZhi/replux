"""Mode commands and continued clarification in the real application."""

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.tui import RepluxApp, ToolCallView
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_tool_batch import batch_events, result_pairs
from tests.test_tool_ui import statuses, visible_text
from tests.test_run_command import command_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_plan_explores_refuses_writes_and_continues_clarification_before_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("TODO\n", encoding="utf-8")
    write = ("write", "write_file", ('{"path":"saved.txt","content":"implemented"}',))
    question = "Which file should change?"
    plan = "<plan>Update notes.txt and verify the result.</plan> /work"
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call("read", "pwd && grep -n TODO notes.txt"),))),
        ControlledSSE(batch_events(protocol, (write,))),
        ControlledSSE(reply_events(protocol, text=question)),
        ControlledSSE(reply_events(protocol, text=plan)),
        ControlledSSE(batch_events(protocol, (write,))),
        ControlledSSE(reply_events(protocol, text="Implemented.")),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(90, 50)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        assert "Work Mode" in screen_text(app)
        prompt.text = "/plan"
        await pilot.press("enter")
        await pilot.pause()
        assert "Plan Mode" in screen_text(app)
        assert not transport.requests and not app.query(".user-message")
        assert not prompt.text

        prompt.text = "explore and ask before implementation"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert statuses(app) == ["Success", "Failed"]
        views = list(app.query(ToolCallView).results(ToolCallView))
        assert "1:TODO" in str(views[0].query_one(".tool-output", Static).content)
        assert "plan_mode_denied" in str(views[1].query_one(".tool-metadata", Static).content)
        assert "Duration:" not in str(views[1].query_one(".tool-metadata", Static).content)
        assert visible_text(app).count(question) == 1
        assert len(transport.requests) == 3 and not (tmp_path / "saved.txt").exists()
        assert app.query_one("#mode", Static).content == "Plan Mode"

        prompt.text = "only notes.txt"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert agent.mode == "plan" and len(transport.requests) == 4
        assert len(app.query(".user-message")) == 2
        assert not (tmp_path / "saved.txt").exists()
        prompt.text = " /work "
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one("#mode", Static).content == "Work Mode"
        assert len(transport.requests) == 4 and len(app.query(".user-message")) == 2
        assert not (tmp_path / "saved.txt").exists() and not prompt.text

        prompt.text = "implement the plan"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert (tmp_path / "saved.txt").read_text(encoding="utf-8") == "implemented"
        assert len(app.query(".user-message")) == 3 and statuses(app) == ["Success", "Failed", "Success"]
        assert visible_text(app).count("Implemented.") == 1
        assert question in transport.requests[4].content.decode()
        assert app.query_one("#status", Static).content == "Ready"
    assert result_pairs(protocol, transport.requests[2])[-1][1]["error_code"] == "plan_mode_denied"
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_refuses_mode_switch_during_running_and_cleanup_without_queueing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    pending = ControlledSSE(reply_events(protocol), gate_after=0)
    pending.release_close.clear()
    transport = RecordingTransport([pending])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(90, 30)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan"
        await pilot.press("enter")
        prompt.text = "explore"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            prompt.text = "/work"
            await pilot.press("enter")
            assert agent.mode == "plan" and prompt.text == "/work"
            await pilot.press("ctrl+c")
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            await pilot.press("enter")
            assert agent.mode == "plan" and not agent.is_idle
            assert app.query_one("#status", Static).content == "Cancelling…"
            pending.release_close.set()
            try:
                await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            except WorkerCancelled:
                pass
            await pilot.pause()
            assert agent.mode == "plan" and agent.is_idle and len(transport.requests) == 1
            assert app.query_one("#mode", Static).content == "Plan Mode"
            assert app.query_one("#status", Static).content == "Ready"
            assert prompt.text == "/work"
            await pilot.press("enter")
            assert app.query_one("#mode", Static).content == "Work Mode" and len(transport.requests) == 1
        finally:
            pending.release_close.set()
