"""AgentEvent integration with the actual application display."""

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled, WorkerFailed

from replux.agent import create_agent
from replux.events import (
    AgentEvent, AgentFailed, ReplyCompleted, TextDelta, TurnFinished, TurnReason, UserMessageAccepted,
)
from replux.llm import LLMClient, LLMError
from replux.tui import RepluxApp, ToolCallView
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_tool_batch import batch_events, read_call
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


async def test_an_exception_from_the_agent_is_not_relabelled_as_a_known_request_failure() -> None:
    class DefectiveClient(LLMClient):
        def __init__(self) -> None:
            self.closed = False

        async def stream_reply(self, user_input: str) -> AsyncGenerator[AgentEvent, None]:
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
    class ResultClient(LLMClient):
        async def stream_reply(self, user_input: str) -> AsyncGenerator[AgentEvent, None]:
            yield UserMessageAccepted(user_input, turn_id=1)
            yield TextDelta("Visible reply", turn_id=1, step=50)
            if reason == "completed":
                yield ReplyCompleted("completed", None, None, "Visible reply", turn_id=1, step=50)
            elif reason == "failed":
                yield AgentFailed(LLMError("test request failed"), turn_id=1, step=50)
            yield TurnFinished(reason, turn_id=1, step=50)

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
