"""Submit manual compaction while the terminal is showing a real command."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import (
    ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages, turn_input, unfinished_events,
)
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_tool_calls import call
from tests.test_model_and_auto_compaction import decision_batch
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_run_command import command_call, wait_for_text
from tests.test_sessions_ui import submit
from tests.test_tool_batch import read_call, result_pairs
from tests.tui_support import screen_text


@pytest.mark.parametrize("source", ["manual", "model", "auto"])
async def test_transcript_shows_one_compaction_with_the_highest_priority_source(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("Ready.")
    tool = read_call("read", "notes") if source == "auto" else call("model", "compact_context", focus="Keep tests.")
    pending = ControlledSSE(decision_batch("anthropic", 9_600, tool), gate_after=0)
    transport = RecordingTransport([
        text_response("anthropic", OLD_REPLY), pending,
        text_response("anthropic", RESPONSE), text_response("anthropic", "Continued."),
    ])
    config = replace(provider_config(), context_window=12_000)
    app = RepluxApp(create_agent(config, transport=transport), model="test")
    async with app.run_test(size=(110, 45)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Review."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        prompt.text = "Continue."
        try:
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), 3)
            if source == "manual":
                prompt.text = "/compact Keep paths."
                await pilot.press("enter")
        finally:
            pending.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        screen = screen_text(app)
        assert screen.count("Context compacted") == 1 and f"Context compacted ({source})" in screen
        assert "private draft" not in screen and screen.count("Continued.") == 1
        assert len(transport.requests) == 4


@pytest.mark.parametrize("cancel", [False, True])
async def test_compact_during_command_preserves_draft_transcript_and_one_reply(
    cancel: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    command = "printf started > log; while [ ! -f release ]; do sleep 0.05; done; printf finished >> log"
    summary = ControlledSSE(reply_events(text=RESPONSE), gate_after=3)
    answer = ControlledSSE(reply_events(text="Command finished."), gate_after=0)
    transport = RecordingTransport([
        text_response("anthropic", "Earlier reply. " * 60), tool_response("anthropic", command_call("run", command)),
        *([] if cancel else [summary, answer]),
        text_response("anthropic", "Follow-up answer."),
    ])
    agent = create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(125, 55), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Review the API."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        prompt.text = "Run a check."
        await pilot.press("enter")
        worker = next(iter(app.workers))
        try:
            assert await wait_for_text(tmp_path / "log") == "started"
            prompt.text = "/compact  Keep  exit codes"
            await pilot.press("enter")
            await pilot.pause()
            assert not prompt.text and "Compaction queued" in screen_text(app)
            assert "Ctrl+C to cancel" in screen_text(app) and len(transport.requests) == 2
            if cancel:
                prompt.text = "Next question."
                await pilot.press("ctrl+c")
                with pytest.raises(WorkerCancelled):
                    await asyncio.wait_for(worker.wait(), 3)
            else:
                (tmp_path / "release").touch()
                await asyncio.wait_for(summary.blocked.wait(), 3)
                await pilot.pause()
                assert "Compacting context…" in screen_text(app)
                assert (tmp_path / "log").read_text() == "startedfinished"
                prompt.text = "/compact duplicate"
                await pilot.press("enter")
                await pilot.pause()
                assert not prompt.text and "Compaction already in progress" in screen_text(app)
                assert len(transport.requests) == 3 and b"Keep  exit codes" in transport.requests[-1].content
                summary.release.set()
                await asyncio.wait_for(answer.blocked.wait(), 3)
                await pilot.pause()
                prompt.text = "/compress Another focus"
                await pilot.press("enter")
                await pilot.pause()
                assert "Compaction already requested for this Turn" in screen_text(app)
                prompt.text = "Next question."
                answer.release.set()
                await asyncio.wait_for(worker.wait(), 3)
        finally:
            (tmp_path / "release").touch()
            summary.release.set()
            answer.release.set()
        await pilot.pause()
        screen = screen_text(app)
        assert agent.is_idle and prompt.text == "Next question."
        assert app.query_one("#status", Static).content == "Ready"
        assert len(app.query(".user-message")) == 2 and "Earlier reply." in screen
        assert "private draft" not in screen and "Next Step" not in screen
        assert screen.count("Compaction cancelled." if cancel else "Context compacted (manual)") == 1
        assert screen.count("Command finished.") == (0 if cancel else 1)
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert screen_text(app).count("Follow-up answer.") == 1
        assert len(transport.requests) == (3 if cancel else 5)
        [(_, result)] = result_pairs("anthropic", transport.requests[-1])
        assert result["status"] == ("cancelled" if cancel else "success")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("reason", ["cancelled", "failed"])
async def test_interrupted_turn_discards_queued_compaction(protocol: str, reason: str) -> None:
    pending = ControlledSSE(unfinished_events(protocol, "eof"), gate_after=0)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), pending, text_response(protocol, "Continued."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 38), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await submit(app, pilot, "Review.")
        prompt.text = "/plan Check."
        try:
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), 3)
            prompt.text = "/compress Keep names"
            await pilot.press("enter")
            assert "Compaction queued" in screen_text(app)
            if reason == "cancelled":
                pending.release_close.clear()
                await pilot.press("ctrl+c")
                await asyncio.wait_for(pending.closing.wait(), 3)
                prompt.text = "/compact Retry"
                await pilot.press("enter")
                await pilot.pause()
                assert prompt.text == "/compact Retry" and "Wait for cleanup" in screen_text(app)
                pending.release_close.set()
                with pytest.raises(WorkerCancelled):
                    await asyncio.wait_for(app.workers.wait_for_complete(), 3)
            else:
                pending.release.set()
                await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        finally:
            pending.release.set()
            pending.release_close.set()
        await pilot.pause()
        assert screen_text(app).count("Compaction cancelled.") == 1 and len(transport.requests) == 2
        await submit(app, pilot, "Continue.")
        assert len(transport.requests) == 3 and "Continued." in screen_text(app)
        assert [t.reason for t in agent.session.read_turns()] == ["completed", reason, "completed"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_compaction_after_a_reply_has_its_own_outcome(protocol: str, cancel: bool) -> None:
    answer = ControlledSSE(reply_events(protocol, text="Ready for review."), gate_after=3)
    summary = ControlledSSE(reply_events(protocol, text=RESPONSE), gate_after=2)
    transport = RecordingTransport([
        text_response(protocol, "Earlier. " * 100), answer, summary, text_response(protocol, "Continued."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 38), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await submit(app, pilot, "Review.")
        prompt.text = "Check."
        try:
            await pilot.press("enter")
            await asyncio.wait_for(answer.blocked.wait(), 3)
            prompt.text = "/compact Keep ApiV2"
            await pilot.press("enter")
            assert "Compaction queued" in screen_text(app)
            prompt.text = "/compress Duplicate"
            await pilot.press("enter")
            await pilot.pause()
            assert "Compaction already queued" in screen_text(app) and len(transport.requests) == 2
            answer.release.set()
            await asyncio.wait_for(summary.blocked.wait(), 3)
            await pilot.pause()
            screen = screen_text(app)
            assert "Compacting context…" in screen and screen.count("Finished in") == 2
            instructions = request_messages(protocol, transport.requests[-1])[-1]["content"]
            assert "Focus: Keep ApiV2" in instructions and "Duplicate" not in instructions
            prompt.text = "/compress"
            await pilot.press("enter")
            await pilot.pause()
            assert "Compaction already in progress" in screen_text(app)
            for draft in ("Next task", "/plan Continue."):
                prompt.text = draft
                await pilot.press("enter")
                assert prompt.text == draft and agent.mode == "work" and not agent.is_idle
            if cancel:
                await pilot.press("ctrl+c")
            else:
                summary.release.set()
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        finally:
            answer.release.set()
            summary.release.set()
        await pilot.pause()
        screen = screen_text(app)
        assert screen.count("Ready for review.") == 1 and screen.count("Finished in") == 2
        assert screen.count("Compaction cancelled." if cancel else "Context compacted (manual)") == 1
        assert "Cancelled after" not in screen and prompt.text == "/plan Continue."
        assert agent.is_idle and len(transport.requests) == 3
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        assert len(transport.requests) == 4 and "Continued." in screen_text(app)
        history = request_messages(protocol, transport.requests[-1])
        assert history[-3:] == turn_input("Continue.", "plan")
        assert (SUMMARY in [item.get("content") for item in history]) == (not cancel)
        assert ("Earlier." in str(history)) == cancel
        assert [(t.user_input, len(t.steps)) for t in agent.session.read_turns()] == [
            ("Review.", 1), ("Check.", 1), ("Continue.", 1),
        ]
