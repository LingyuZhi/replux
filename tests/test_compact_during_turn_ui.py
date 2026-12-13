"""Submit manual compaction while the terminal is showing a real command."""

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_manual_compaction import RESPONSE
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_run_command import command_call, wait_for_text
from tests.test_tool_batch import result_pairs
from tests.tui_support import screen_text


@pytest.mark.parametrize("cancel", [False, True])
async def test_compact_during_command_preserves_draft_transcript_and_one_reply(
    cancel: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    command = "printf started > log; while [ ! -f release ]; do sleep 0.05; done; printf finished >> log"
    summary = ControlledSSE(reply_events(text=RESPONSE), gate_after=3)
    transport = RecordingTransport([
        text_response("anthropic", "Earlier reply. " * 60), tool_response("anthropic", command_call("run", command)),
        *([] if cancel else [summary, text_response("anthropic", "Command finished.")]),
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
                prompt.text = "Next question."
                summary.release.set()
                await asyncio.wait_for(worker.wait(), 3)
        finally:
            (tmp_path / "release").touch()
            summary.release.set()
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


async def test_compaction_after_a_reply_has_its_own_outcome() -> None:
    answer = ControlledSSE(reply_events("openai", text="Ready for review."), gate_after=3)
    summary = ControlledSSE(reply_events("openai", text=RESPONSE), gate_after=2)
    transport = RecordingTransport([text_response("openai", "Earlier. " * 100), answer, summary])
    agent = create_agent(provider_config("openai"), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 38)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Review."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        prompt.text = "Check."
        await pilot.press("enter")
        try:
            await asyncio.wait_for(answer.blocked.wait(), 3)
            prompt.text = "/compact"
            await pilot.press("enter")
            assert "Compaction queued" in screen_text(app)
            answer.release.set()
            await asyncio.wait_for(summary.blocked.wait(), 3)
            await pilot.pause()
            screen = screen_text(app)
            assert "Compacting context…" in screen and screen.count("Finished in") == 2
            await pilot.press("ctrl+c")
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        finally:
            answer.release.set()
            summary.release.set()
        await pilot.pause()
        screen = screen_text(app)
        assert screen.count("Ready for review.") == 1 and screen.count("Finished in") == 2
        assert "Compaction cancelled." in screen and "Cancelled after" not in screen
        assert len(transport.requests) == 3
