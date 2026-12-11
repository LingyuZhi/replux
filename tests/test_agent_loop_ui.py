"""AgentEvent integration with the actual application display."""

import asyncio
from collections.abc import AsyncGenerator
import json
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled, WorkerFailed

from replux.agent import create_agent
from replux.events import (
    AgentEvent, AgentFailed, ReplyCompleted, TextDelta, TurnFinished, TurnReason, UserMessageAccepted,
)
from replux.llm import LLMError
from replux.reply import ReplyMessage
from replux.tui import RepluxApp, ToolCallView
from replux.tools import create_default_registry
from replux.tools.commit import CommitHold
from replux.tools.write_file import WriteFileTool
from tests.support import (
    EXPECTED_STEP_LIMIT, SESSION_ENVIRONMENT, ScriptedAgent, ControlledSSE, RecordingTransport,
    native_reply, provider_config, reply_events, turn_input,
)
from tests.test_tool_batch import batch_events, open_client, read_call, result_pairs
from tests.test_tool_ui import visible_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_each_step_keeps_its_text_and_reused_call_id_in_separate_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    (tmp_path / "notes.txt").write_text("read once\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (read_call("reused", "notes.txt"),))),
        ControlledSSE(batch_events(protocol, (("reused", "unknown", ('{}',)),))),
        ControlledSSE(reply_events(protocol)),
    ])
    app = RepluxApp(create_agent(provider_config(protocol), transport=transport), model="test-model")
    async with app.run_test(size=(90, 50)) as pilot:
        app.query_one("#prompt", TextArea).text = "read and finish"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        views = list(app.query(ToolCallView).results(ToolCallView))
        assert len(views) == 2
        assert [view.query_one(".tool-status", Static).content for view in views] == ["Success", "Failed"]
        assert len(app.query(".user-message")) == 1
        assert len(app.query(".reply")) == 3
        assert visible_text(app).count("你好，世界") == 1
        assert app.query_one("#status", Static).content == "Ready"
        assert str(app.query_one(".turn-outcome", Static).content).startswith("Finished in ")
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_paused_display_does_not_block_cancellation_cleanup_or_context_submission(
    tmp_path: Path, protocol: str,
) -> None:
    hold = CommitHold("during")
    registry = create_default_registry(tmp_path)
    writer = WriteFileTool(tmp_path, hold=hold)
    writer.name = "held_write"
    registry.register(writer)
    calls = (
        ("write", "held_write", ('{"path":"saved.txt","content":"saved"}',)),
        ("later", "write_file", ('{"path":"later.txt","content":"no"}',)),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
    ])
    agent = open_client(protocol, transport, registry)
    app = RepluxApp(agent, model="test-model")
    display_entered, release_display = asyncio.Event(), asyncio.Event()
    async with app.run_test(size=(90, 40)) as pilot:
        transcript = app.query_one("#transcript-content")
        mount = transcript.mount

        async def pause_first_tool(*children: object, **kwargs: object) -> None:
            await mount(*children, **kwargs)  # type: ignore[arg-type]
            if not display_entered.is_set() and any(isinstance(child, ToolCallView) for child in children):
                display_entered.set()
                await release_display.wait()

        transcript.mount = pause_first_tool  # type: ignore[assignment]
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "save"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(display_entered.wait(), timeout=2)
            assert await asyncio.to_thread(hold.entered.wait, 2)
            worker = next(iter(app.workers))
            app.action_cancel_or_quit()
            app.action_cancel_or_quit()
            assert not agent.is_idle
            assert app.query_one("#status", Static).content == "Cancelling…"
            hold.release.set()
            await asyncio.wait_for(agent.wait_idle(), timeout=2)
            assert agent.is_idle and (tmp_path / "saved.txt").read_text(encoding="utf-8") == "saved"
            assert not (tmp_path / "later.txt").exists()
            assert app.query_one("#status", Static).content == "Cancelling…"
            assert not app.query(".turn-outcome")
            prompt.text = "follow-up"
            app.action_submit_prompt()
            assert prompt.text == "follow-up" and len(transport.requests) == 1
            release_display.set()
            with pytest.raises(WorkerCancelled):
                await asyncio.wait_for(worker.wait(), timeout=2)
            assert [view.query_one(".tool-status", Static).content for view in app.query(ToolCallView)] == ["Success", "Skipped"]
            assert app.query_one("#status", Static).content == "Ready"
            app.action_submit_prompt()
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=2)
        finally:
            hold.release.set()
            release_display.set()
    assert [result["status"] for _, result in result_pairs(protocol, transport.requests[1])] == ["success", "skipped"]
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelling_while_rendering_a_complete_reply_preserves_the_agents_terminal_reason(protocol: str) -> None:
    events = reply_events(protocol)
    if protocol == "anthropic":
        events = [event for event in events if event["type"] != "content_block_delta"]
        for event in events:
            if event["type"] == "content_block_start":
                event["content_block"]["text"] = "你好，世界\n"
    else:
        events = [event for event in events if event["type"] != "response.output_text.delta"]
    transport = RecordingTransport([ControlledSSE(events), ControlledSSE(reply_events(protocol))])
    app = RepluxApp(create_agent(provider_config(protocol), transport=transport), model="test-model")
    async with app.run_test(size=(90, 40)) as pilot:
        transcript = app.query_one("#transcript-content")
        mount = transcript.mount
        cancelled = False

        async def cancel_when_reply_mounts(*children: object, **kwargs: object) -> None:
            nonlocal cancelled
            await mount(*children, **kwargs)  # type: ignore[arg-type]
            if not cancelled and any(isinstance(child, ReplyMessage) for child in children):
                cancelled = True
                app.action_cancel_or_quit()

        transcript.mount = cancel_when_reply_mounts  # type: ignore[assignment]
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "first"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=2)
        await pilot.pause()
        assert cancelled
        assert str(app.query_one(".turn-outcome", Static).content).startswith("Finished in ")
        assert visible_text(app).count("你好，世界") == 1
        assert len(app.query(".reply")) == 1
        assert app.query_one("#status", Static).content == "Ready"
        prompt.text = "follow-up"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=2)
    field = "messages" if protocol == "anthropic" else "input"
    assert json.loads(transport.requests[1].content)[field] == [
        SESSION_ENVIRONMENT, *turn_input("first"), *native_reply(protocol), *turn_input("follow-up"),
    ]
    assert transport.closed


async def test_an_exception_from_the_agent_is_not_relabelled_as_a_known_request_failure() -> None:
    class DefectiveClient(ScriptedAgent):
        def __init__(self) -> None:
            self.closed = False

        async def scripted_reply(self, user_input: str) -> AsyncGenerator[AgentEvent, None]:
            yield UserMessageAccepted(user_input, turn_id=1)
            raise LLMError("internal defect")

        async def aclose(self) -> None:
            self.closed = True

    client = DefectiveClient()
    app = RepluxApp(client, model="test-model")
    with pytest.raises(WorkerFailed, match="internal defect"):
        async with app.run_test() as pilot:
            app.query_one("#prompt", TextArea).text = "run"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
    assert client.closed
    assert app.return_code == 1


@pytest.mark.parametrize(
    "reason,outcome,notice",
    [
        ("completed", "Finished in ", None),
        ("step_limit", "Stopped after ", "Step limit reached"),
        ("cancelled", "Cancelled after ", None),
        ("failed", "Failed after ", "Request failed: test request failed"),
    ],
)
async def test_terminal_events_show_one_english_outcome_without_repeating_messages(
    reason: TurnReason, outcome: str, notice: str | None,
) -> None:
    class ResultClient(ScriptedAgent):
        async def scripted_reply(self, user_input: str) -> AsyncGenerator[AgentEvent, None]:
            yield UserMessageAccepted(user_input, turn_id=1)
            yield TextDelta("Visible reply", turn_id=1, step=EXPECTED_STEP_LIMIT)
            if reason == "completed":
                yield ReplyCompleted("completed", None, None, "Visible reply", turn_id=1, step=EXPECTED_STEP_LIMIT)
            elif reason == "failed":
                yield AgentFailed(LLMError("test request failed"), turn_id=1, step=EXPECTED_STEP_LIMIT)
            yield TurnFinished(reason, turn_id=1, step=EXPECTED_STEP_LIMIT)

        async def aclose(self) -> None:
            pass

    app = RepluxApp(ResultClient(), model="test-model")
    async with app.run_test(size=(90, 40)) as pilot:
        app.query_one("#prompt", TextArea).text = "one user message"
        await pilot.press("enter")
        if reason == "cancelled":
            for worker in list(app.workers):
                with pytest.raises(WorkerCancelled):
                    await worker.wait()
        else:
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=2)
        await pilot.pause()
        assert len(app.query(".user-message")) == 1
        assert len(app.query(".reply")) == 1
        assert str(app.query_one(".turn-outcome", Static).content).startswith(outcome)
        notices = [str(widget.content) for widget in app.query(".turn-status").results(Static)]
        assert notices == ([] if notice is None else [notice])
        assert visible_text(app).count("Visible reply") == 1
        assert app.query_one("#status", Static).content == "Ready"
