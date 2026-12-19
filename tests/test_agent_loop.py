"""Multi-Step Turns through the Agent and actual protocol requests."""

import asyncio
from contextlib import aclosing
import json
from pathlib import Path

import pytest
import httpx2 as httpx

from replux.agent import create_agent
from replux.events import AgentEvent, AgentFailed, ReplyCompleted, ToolFinished, ToolStarted, TurnFinished, UserMessageAccepted
from replux.llm import LLMError
from replux.tools import Tool, ToolParams, ToolResult, create_default_registry
from tests.support import (
    EXPECTED_STEP_LIMIT, SESSION_ENVIRONMENT, ControlledSSE, RecordingTransport,
    provider_config, reply_events, turn_input,
)
from tests.test_tool_batch import GatedRead, batch_events, open_client, read_call, result_pairs


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_turn_corrects_a_missing_path_and_replays_each_step_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    (tmp_path / "notes.txt").write_text("found it\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    streams = [
        ControlledSSE(batch_events(protocol, (read_call("call_read", "missing.txt"),))),
        ControlledSSE(batch_events(protocol, (read_call("call_read", "notes.txt"),))),
        ControlledSSE(reply_events(protocol)),
        ControlledSSE(reply_events(protocol)),
    ]
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        received = [event async for event in agent.stream_reply("find the notes")]
        assert len(transport.requests) == 3
        results = [event.result for event in received if isinstance(event, ToolFinished)]
        assert [result.status for result in results] == ["error", "success"]
        assert results[1].output == "1\tfound it"
        assert any(isinstance(event, ReplyCompleted) for event in received)
        _ = [event async for event in agent.stream_reply("follow-up")]

    assert [result["status"] for _, result in result_pairs(protocol, transport.requests[2])] == ["error", "success"]
    assert [result["status"] for _, result in result_pairs(protocol, transport.requests[3])] == ["error", "success"]
    field = "messages" if protocol == "anthropic" else "input"
    initial = [SESSION_ENVIRONMENT, *turn_input("find the notes")]
    for request in transport.requests:
        body = json.loads(request.content)
        assert body[field][:len(initial)] == initial
        assert body[field].count({"role": "user", "content": "find the notes"}) == 1
        assert "tool_choice" not in body
    assert all(stream.closed for stream in streams)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("final_tools", [False, True])
async def test_last_response_finishes_or_keeps_its_tools_without_a_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, final_tools: bool,
) -> None:
    (tmp_path / "notes.txt").write_text("kept\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    batch = batch_events(protocol, (read_call("same_id", "notes.txt"),))
    streams = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT - 1)]
    streams.append(ControlledSSE(batch if final_tools else reply_events(protocol)))
    streams.append(ControlledSSE(reply_events(protocol)))
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        received = [event async for event in agent.stream_reply("keep reading")]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT
        assert isinstance(received[0], UserMessageAccepted)
        assert received[0].user_input == "keep reading"
        [ended] = [event for event in received if isinstance(event, TurnFinished)]
        assert ended is received[-1]
        assert ended.reason == ("step_limit" if final_tools else "completed")
        assert ended.step == EXPECTED_STEP_LIMIT
        assert all(event.turn_id == ended.turn_id for event in received)
        results = [event for event in received if isinstance(event, ToolFinished)]
        assert len(results) == (EXPECTED_STEP_LIMIT if final_tools else EXPECTED_STEP_LIMIT - 1)
        assert [event.step for event in results] == list(range(1, len(results) + 1))
        assert len([event for event in received if isinstance(event, ReplyCompleted)]) == (0 if final_tools else 1)
        assert not any(isinstance(event, AgentFailed) for event in received)
        follow_up = [event async for event in agent.stream_reply("what happened?")]
    assert follow_up[0].turn_id != ended.turn_id
    [follow_up_request] = transport.requests[EXPECTED_STEP_LIMIT:]
    pairs = result_pairs(protocol, follow_up_request)
    assert len(pairs) == len(results)
    assert all(result["output"] == "1\tkept" for _, result in pairs)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("failure", ["unknown_tool", "invalid_arguments"])
async def test_rejected_calls_have_no_start_or_duration_and_skip_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, failure: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    rejected = (
        ("bad", "missing_tool", ('{}',)) if failure == "unknown_tool"
        else ("bad", "read_file", ('{"path": 123}',))
    )
    later = ("later", "write_file", ('{"path":"should-not-exist","content":"no"}',))
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (rejected, later))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        received = [event async for event in agent.stream_reply("try it")]
    assert not any(isinstance(event, ToolStarted) for event in received)
    results = [event for event in received if isinstance(event, ToolFinished)]
    assert [event.result.status for event in results] == ["error", "skipped"]
    assert results[0].result.error_code == failure
    assert all(event.duration_seconds is None for event in results)
    assert not (tmp_path / "should-not-exist").exists()
    assert [result["status"] for _, result in result_pairs(protocol, transport.requests[1])] == ["error", "skipped"]
    assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["request_error", "incomplete", "duplicate_id"])
async def test_failure_on_the_last_step_is_reported_once_and_preserves_earlier_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, ending: str,
) -> None:
    (tmp_path / "notes.txt").write_text("fact\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    batch = batch_events(protocol, (read_call("read", "notes.txt"),))
    if ending == "duplicate_id":
        final = batch_events(protocol, (read_call("duplicate", "notes.txt"), read_call("duplicate", "notes.txt")))
    else:
        final = reply_events(protocol)[:3 if protocol == "anthropic" else 5]
    broken = ControlledSSE(final, read_error=httpx.ReadTimeout("interrupted") if ending == "request_error" else None)
    streams = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT - 1)]
    streams.extend([broken, ControlledSSE(reply_events(protocol))])
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        received = [event async for event in agent.stream_reply("collect facts")]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT
        assert isinstance(received[-1], TurnFinished) and received[-1].reason == "failed"
        assert received[-1].step == EXPECTED_STEP_LIMIT
        [failure] = [event for event in received if isinstance(event, AgentFailed)]
        assert failure is received[-2] and failure.step == EXPECTED_STEP_LIMIT
        assert not any(isinstance(event, ReplyCompleted) for event in received)
        assert len([event for event in received if isinstance(event, ToolFinished)]) == EXPECTED_STEP_LIMIT - 1
        _ = [event async for event in agent.stream_reply("follow-up")]
    [follow_up_request] = transport.requests[EXPECTED_STEP_LIMIT:]
    assert len(result_pairs(protocol, follow_up_request)) == EXPECTED_STEP_LIMIT - 1
    assert "你好" not in follow_up_request.content.decode()
    assert all(stream.closed for stream in streams)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelled_last_request_waits_for_cleanup_and_does_not_hit_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    (tmp_path / "notes.txt").write_text("fact\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    batch = batch_events(protocol, (read_call("read", "notes.txt"),))
    pending = ControlledSSE(reply_events(protocol), gate_after=0)
    pending.release_close.clear()
    streams = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT - 1)]
    transport = RecordingTransport([*streams, pending, ControlledSSE(reply_events(protocol))])
    received: list[AgentEvent] = []
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        async def consume() -> None:
            async with aclosing(agent.stream_reply("collect facts")) as events:
                async for event in events:
                    received.append(event)

        consuming = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(pending.blocked.wait(), timeout=15)
            agent.cancel()
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            agent.cancel()
            assert not any(isinstance(event, TurnFinished) for event in received)
            with pytest.raises(RuntimeError, match="in progress"):
                await anext(agent.stream_reply("too soon"))
            assert len(transport.requests) == EXPECTED_STEP_LIMIT
        finally:
            pending.release.set()
            pending.release_close.set()
            await asyncio.wait_for(consuming, timeout=2)
        assert pending.closed
        assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"
        assert received[-1].step == EXPECTED_STEP_LIMIT
        assert not any(isinstance(event, (AgentFailed, ReplyCompleted)) for event in received)
        _ = [event async for event in agent.stream_reply("follow-up")]
    [follow_up_request] = transport.requests[EXPECTED_STEP_LIMIT:]
    assert len(result_pairs(protocol, follow_up_request)) == EXPECTED_STEP_LIMIT - 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelled_last_tool_batch_cleans_up_and_commits_cancelled_and_skipped_results(
    tmp_path: Path, protocol: str,
) -> None:
    (tmp_path / "notes.txt").write_text("fact\n", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    tool = GatedRead(tmp_path / "should-not-exist")
    tool.name = "wait"
    registry.register(tool)
    batch = batch_events(protocol, (read_call("read", "notes.txt"),))
    last = batch_events(protocol, (("blocked", "wait", ('{"path":"notes.txt"}',)), read_call("later", "notes.txt")))
    streams = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT - 1)]
    transport = RecordingTransport([*streams, ControlledSSE(last), ControlledSSE(reply_events(protocol))])
    received: list[AgentEvent] = []
    async with open_client(protocol, transport, registry) as agent:
        async def consume() -> None:
            async with aclosing(agent.stream_reply("collect facts")) as events:
                async for event in events:
                    received.append(event)

        consuming = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(tool.entered.wait(), timeout=15)
            agent.cancel()
            agent.cancel()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(consuming), timeout=0.1)
            assert not any(isinstance(event, TurnFinished) for event in received)
        finally:
            tool.release.set()
            await asyncio.wait_for(consuming, timeout=2)
        assert tool.stopped.is_set()
        assert not tool.side_effect.exists()
        assert len(transport.requests) == EXPECTED_STEP_LIMIT
        assert isinstance(received[-1], TurnFinished) and received[-1].reason == "cancelled"
        last_step = [event for event in received if event.step == EXPECTED_STEP_LIMIT]
        assert [event.result.status for event in last_step if isinstance(event, ToolFinished)] == ["cancelled", "skipped"]
        assert [event.call_id for event in last_step if isinstance(event, ToolStarted)] == ["blocked"]
        _ = [event async for event in agent.stream_reply("follow-up")]
    [follow_up_request] = transport.requests[EXPECTED_STEP_LIMIT:]
    assert [result["status"] for _, result in result_pairs(protocol, follow_up_request)[-2:]] == ["cancelled", "skipped"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tool_start_means_execution_entered_and_closing_waits_for_it(tmp_path: Path, protocol: str) -> None:
    tool = GatedRead(tmp_path / "should-not-exist")
    registry = create_default_registry(tmp_path)
    tool.name = "wait"
    registry.register(tool)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (("blocked", "wait", ('{"path":"notes.txt"}',)),))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with open_client(protocol, transport, registry) as agent:
        source = agent.stream_reply("wait")
        try:
            while not isinstance(await anext(source), ToolStarted):
                pass
            assert tool.entered.is_set()
            closing = asyncio.create_task(source.aclose())
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(closing), timeout=0.1)
            tool.release.set()
            await asyncio.wait_for(closing, timeout=2)
            assert tool.stopped.is_set()
            assert not tool.side_effect.exists()
            _ = [event async for event in agent.stream_reply("follow-up")]
        finally:
            tool.release.set()
            await source.aclose()
    assert [result["status"] for _, result in result_pairs(protocol, transport.requests[1])] == ["cancelled"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_complete_reply_includes_native_text_even_without_text_deltas(protocol: str) -> None:
    events = reply_events(protocol)
    if protocol == "anthropic":
        events = [event for event in events if event["type"] != "content_block_delta"]
        for event in events:
            if event["type"] == "content_block_start":
                event["content_block"]["text"] = "你好，世界\n"
    else:
        events = [event for event in events if event["type"] != "response.output_text.delta"]
    transport = RecordingTransport([ControlledSSE(events), ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        received = [event async for event in agent.stream_reply("hello")]
        [reply] = [event for event in received if isinstance(event, ReplyCompleted)]
        assert reply.text == "你好，世界\n"
        assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"
        _ = [event async for event in agent.stream_reply("follow-up")]
    assert "你好" in transport.requests[1].content.decode()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_repeated_unknown_tools_use_the_full_budget_and_keep_the_last_feedback(protocol: str) -> None:
    batch = batch_events(protocol, (("same_id", "unknown", ('{}',)),))
    streams = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT)]
    transport = RecordingTransport([*streams, ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        received = [event async for event in agent.stream_reply("try a tool")]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT
        assert isinstance(received[-1], TurnFinished) and received[-1].reason == "step_limit"
        assert not any(isinstance(event, (ToolStarted, AgentFailed, ReplyCompleted)) for event in received)
        results = [event for event in received if isinstance(event, ToolFinished)]
        assert len(results) == EXPECTED_STEP_LIMIT and results[-1].step == EXPECTED_STEP_LIMIT
        assert all(event.result.error_code == "unknown_tool" and event.duration_seconds is None for event in results)
        _ = [event async for event in agent.stream_reply("follow-up")]
    [follow_up_request] = transport.requests[EXPECTED_STEP_LIMIT:]
    assert len(result_pairs(protocol, follow_up_request)) == EXPECTED_STEP_LIMIT


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_only_model_request_errors_become_failed_events(tmp_path: Path, protocol: str) -> None:
    class DefectiveTool(Tool[ToolParams]):
        name = "broken"
        description = "Expose an internal error."
        params_model = ToolParams
        category = "read"

        async def execute(self, params: ToolParams) -> ToolResult:
            raise LLMError("internal tool defect")

    registry = create_default_registry(tmp_path)
    registry.register(DefectiveTool())
    stream = ControlledSSE(batch_events(protocol, (("call", "broken", ('{}',)),)))
    transport = RecordingTransport(stream)
    received: list[AgentEvent] = []
    async with open_client(protocol, transport, registry) as agent:
        with pytest.raises(LLMError, match="internal tool defect"):
            async with aclosing(agent.stream_reply("run")) as events:
                async for event in events:
                    received.append(event)
    assert stream.closed and transport.closed
    assert not any(isinstance(event, (ToolFinished, AgentFailed, TurnFinished)) for event in received)
