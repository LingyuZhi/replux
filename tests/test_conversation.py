import asyncio
import json
from typing import Any

import pytest
import httpx2 as httpx

from replux.agent import create_agent
from replux.llm import IncompleteReplyError, LLMError, ReplyCompleted, StreamEvent, TextDelta, ThinkingDelta
from tests.support import (
    SESSION_ENVIRONMENT, ControlledSSE, RecordingTransport, native_reply, provider_config, reply_content,
    reply_events, thinking_events, turn_input, unfinished_events,
)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("refusal", [False, True], ids=["text", "refusal"])
async def test_next_request_replays_each_completed_turn(protocol: str, refusal: bool) -> None:
    streams = [ControlledSSE(reply_events(protocol, refusal=refusal)) for _ in range(3)]
    transport = RecordingTransport(streams)
    expected: list[dict[str, Any]] = [SESSION_ENVIRONMENT]
    async with create_agent(provider_config(protocol), transport=transport) as client:
        assert client.mode == "work"
        for user_input in ["  第一问  ", "为什么？", "再说明一次"]:
            received = [event async for event in reply_content(client, user_input)]
            expected.extend(turn_input(user_input))
            field = "messages" if protocol == "anthropic" else "input"
            request = json.loads(transport.requests[-1].content)
            assert request[field] == expected
            assert set(request) == (
                {"model", "messages", "max_tokens", "tools", "stream", "system"} if protocol == "anthropic"
                else {"model", "input", "tools", "stream", "store", "instructions"}
            )
            assert "<system-reminder>" in request["system" if protocol == "anthropic" else "instructions"]
            stop_reason = ("refusal" if refusal else "end_turn") if protocol == "anthropic" else "completed"
            chunks = ["抱歉，", "无法回答。\n"] if refusal else ["你好", "，世界\n"]
            assert received == [TextDelta(chunks[0]), TextDelta(chunks[1]), ReplyCompleted(stop_reason, 11, 5)]
            expected.extend(native_reply(protocol, refusal=refusal))
    assert len(transport.requests) == 3
    assert all(stream.closed for stream in streams)
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("cleanup_failure", [False, True], ids=["closed", "cleanup-failed"])
async def test_turn_commit_requires_final_success_and_finished_cleanup(
    protocol: str, cleanup_failure: bool,
) -> None:
    events = reply_events(protocol)
    pending = ControlledSSE(
        events, gate_after=len(events) - 2,
        close_error=httpx.ReadError("offline cleanup failure") if cleanup_failure else None,
    )
    pending.release_close.clear()
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol)), pending, ControlledSSE(reply_events(protocol)),
    ])
    received: list[StreamEvent] = []
    async with create_agent(provider_config(protocol), transport=transport) as client:
        _ = [event async for event in reply_content(client, "first")]

        async def consume() -> None:
            async for event in reply_content(client, "pending"):
                received.append(event)

        consuming = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            assert received == [TextDelta("你好"), TextDelta("，世界\n")]
            assert not consuming.done()
            pending.release.set()
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            assert received == [TextDelta("你好"), TextDelta("，世界\n")]
            assert not consuming.done()
            with pytest.raises(RuntimeError, match="in progress"):
                await anext(reply_content(client, "too soon"))
            assert len(transport.requests) == 2
        finally:
            pending.release.set()
            pending.release_close.set()
            if cleanup_failure:
                with pytest.raises(LLMError):
                    await asyncio.wait_for(consuming, timeout=2)
            else:
                await asyncio.wait_for(consuming, timeout=2)
        assert pending.closed
        completions = [event for event in received if isinstance(event, ReplyCompleted)]
        assert len(completions) == (0 if cleanup_failure else 1)
        _ = [event async for event in reply_content(client, "after cleanup")]
    expected = [SESSION_ENVIRONMENT, *turn_input("first"), *native_reply(protocol)]
    if not cleanup_failure:
        expected.extend([*turn_input("pending"), *native_reply(protocol)])
    expected.extend(turn_input("after cleanup"))
    field = "messages" if protocol == "anthropic" else "input"
    assert json.loads(transport.requests[2].content)[field] == expected
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_abandoned_reply_closes_stream_and_stays_out_of_next_request(protocol: str) -> None:
    events = reply_events(protocol)
    abandoned = ControlledSSE(events, gate_after=len(events) - 2)
    transport = RecordingTransport([ControlledSSE(reply_events(protocol)), abandoned, ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as client:
        _ = [event async for event in reply_content(client, "first")]
        client.switch_mode("plan")
        reply = reply_content(client, "abandoned")
        assert await anext(reply) == TextDelta("你好")
        assert await anext(reply) == TextDelta("，世界\n")
        await asyncio.wait_for(reply.aclose(), timeout=2)
        assert abandoned.closed
        assert [event async for event in reply] == []
        client.switch_mode("work")
        _ = [event async for event in reply_content(client, "follow-up")]
    field = "messages" if protocol == "anthropic" else "input"
    assert json.loads(transport.requests[2].content)[field] == [
        SESSION_ENVIRONMENT, *turn_input("first"), *native_reply(protocol),
        *turn_input("follow-up"),
    ]
    assert transport.closed


@pytest.mark.parametrize(("protocol", "ending"), [
    *[(protocol, ending) for protocol in ["anthropic", "openai"] for ending in ["eof", "content_end", "output_limit", "incomplete"]],
    ("anthropic", "tool_terminal"), ("openai", "tool_request"), ("openai", "tool_terminal"),
])
async def test_unfinished_turn_preserves_previously_completed_history(protocol: str, ending: str) -> None:
    streams = [
        ControlledSSE(reply_events(protocol)),
        ControlledSSE(unfinished_events(protocol, ending)),
        ControlledSSE(reply_events(protocol)),
    ]
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(protocol), transport=transport) as client:
        _ = [event async for event in reply_content(client, "first")]
        client.switch_mode("plan")
        received: list[StreamEvent] = []
        with pytest.raises(IncompleteReplyError) as caught:
            async for event in reply_content(client, "unfinished"):
                received.append(event)
        if ending == "tool_terminal" and protocol == "anthropic":
            assert "tool request is incomplete" in str(caught.value)
        elif ending == "tool_request":
            assert "final completion signal is missing" in str(caught.value)
        elif ending == "tool_terminal":
            assert "tool request is unfinished" in str(caught.value)
        assert received == [TextDelta("你好"), TextDelta("，世界\n")]
        client.switch_mode("work")
        _ = [event async for event in reply_content(client, "follow-up")]
    field = "messages" if protocol == "anthropic" else "input"
    assert len(transport.requests) == 3
    assert json.loads(transport.requests[2].content)[field] == [
        SESSION_ENVIRONMENT, *turn_input("first"), *native_reply(protocol),
        *turn_input("follow-up"),
    ]
    assert all(stream.closed for stream in streams)
    assert transport.closed


async def test_anthropic_replays_native_thinking_signature_redacted_and_citations() -> None:
    events = thinking_events()
    citation = {
        "type": "char_location", "cited_text": "世界", "document_index": 0,
        "document_title": "Reference", "start_char_index": 0, "end_char_index": 2,
    }
    events.insert(-3, {"type": "content_block_delta", "index": 2, "delta": {"type": "citations_delta", "citation": citation}})
    streams = [ControlledSSE(events), ControlledSSE()]
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(), transport=transport) as client:
        received = [event async for event in reply_content(client, "first")]
        assert received == [
            ThinkingDelta("先分析\n"), ThinkingDelta("再回答"),
            TextDelta("你好"), TextDelta("，世界\n"), ReplyCompleted("end_turn", 11, 5),
        ]
        _ = [event async for event in reply_content(client, "follow-up")]
    assert json.loads(transport.requests[1].content)["messages"] == [
        SESSION_ENVIRONMENT, *turn_input("first"),
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "先分析\n再回答", "signature": "opaque-signature+/="},
            {"type": "redacted_thinking", "data": "opaque-redacted+/="},
            {"type": "text", "text": "你好，世界\n", "citations": [citation]},
        ]},
        *turn_input("follow-up"),
    ]
    assert all(stream.closed for stream in streams)
    assert transport.closed
