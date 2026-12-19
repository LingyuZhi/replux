"""Compaction failures and input overflow through public Agent operations."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.events import (
    AgentFailed, CompactionFinished, CompactionStarted, CompactionUsage, ReplyCompleted, StepCacheUsage,
    TextDelta, ToolFinished, ToolStarted, TurnFinished,
)
from tests.support import EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_context_budget import budgets
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_tool_calls import call, native_calls
from tests.test_model_and_auto_compaction import decision_batch
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import read_call, result_pairs, text_gate
from tests.test_write_file import write_call


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_three_failed_summaries_pause_model_and_auto_until_manual_success(protocol: str) -> None:
    config = replace(provider_config(protocol), context_window=16_000)
    model = call("compact", "compact_context", focus="Keep test results.")
    combined = ControlledSSE(decision_batch(protocol, 12_800, model), gate_after=0)
    cancelled = ControlledSSE(reply_events(protocol, text=RESPONSE), gate_after=0)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY * 2), combined, text_response(protocol, "Missing sections."),
        text_response(protocol, "Continued."), cancelled, text_response(protocol, ""),
        text_response(protocol, "Normal reply."), tool_response(protocol, model),
        ControlledSSE(reply_events(protocol, refusal=True)), text_response(protocol, "Still working."),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(5):
        await complete_turn(agent, "Review.")
        stream = agent.stream_reply("Check.")
        await combined.blocked.wait()
        assert agent.queue_compaction("Preserve paths.")
        combined.release.set()
        events = [e async for e in stream]
        [first] = [e for e in events if isinstance(e, CompactionFinished)]
        assert first.source == "manual" and first.reason == "failed" and "paused" not in first.detail

        [skipped] = [e async for e in agent.compact("文" * 16_000) if isinstance(e, CompactionFinished)]
        assert skipped.reason == "skipped"
        stream = agent.compact()
        await cancelled.blocked.wait()
        agent.cancel()
        assert [e.reason async for e in stream if isinstance(e, CompactionFinished)] == ["cancelled"]
        [second] = [e async for e in agent.compact() if isinstance(e, CompactionFinished)]
        assert second.reason == "failed" and "paused" not in second.detail
        await complete_turn(agent, "Continue.")
        events = await complete_turn(agent, "Review again.")
        [third] = [e for e in events if isinstance(e, CompactionFinished)]
        assert third.source == "model" and third.reason == "failed"
        assert "paused" in third.detail and "/compact" in third.detail

        transport.enqueue(
            text_response(protocol, "Invalid."), ControlledSSE(decision_batch(protocol, 12_800, model)),
            text_response(protocol, "Kept the original."), text_response(protocol, RESPONSE),
        )
        [failed] = [e async for e in agent.compact() if isinstance(e, CompactionFinished)]
        assert failed.reason == "failed" and "paused" in failed.detail
        events = await complete_turn(agent, "Keep working.")
        assert not any(isinstance(e, CompactionUsage) for e in events)
        assert OLD_REPLY.encode() in transport.requests[-1].content and b"paused" in transport.requests[-1].content
        [success] = [e async for e in agent.compact() if isinstance(e, CompactionFinished)]
        assert success.reason == "completed"

        long_reply = reply_events(protocol, text=OLD_REPLY * 2)
        del (long_reply[0]["message"] if protocol == "anthropic" else long_reply[-1]["response"])["usage"]
        transport.enqueue(
            tool_response(protocol, model), text_response(protocol, RESPONSE), ControlledSSE(long_reply),
            text_response(protocol, RESPONSE), text_response(protocol, "Done."),
        )
        events = await complete_turn(agent, "Request a summary.")
        assert [e.source for e in events if isinstance(e, CompactionFinished)] == ["model"]
        assert any(isinstance(e, CompactionUsage) for e in events)
        draft = "文" * (13_000 - agent.context_budget().input_tokens)
        events = await complete_turn(agent, draft)
        assert [e.source for e in events if isinstance(e, CompactionFinished)] == ["auto"]
        assert any(isinstance(e, CompactionUsage) for e in events)


def overflow(protocol: str) -> httpx.Response:
    error = {"type": "invalid_request_error", "message": "prompt is too long: 17000 tokens > 16000 maximum"}
    if protocol == "openai":
        error.update(code="context_length_exceeded", message="Your input exceeds the context window of this model.")
    return httpx.Response(400, json={"error": error})


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_rejection_without_older_steps_explains_why_the_queued_manual_request_was_skipped(protocol: str) -> None:
    transport = RecordingTransport([overflow(protocol)])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        stream = agent.stream_reply("Review.")
        assert agent.queue_compaction("Preserve paths.")
        events = [e async for e in stream]
    assert events[-1] == TurnFinished("failed", turn_id=1, step=1)
    [result] = [e for e in events if isinstance(e, CompactionFinished)]
    assert result.source == "manual" and result.reason == "skipped" and "older Steps" in result.detail


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_recovery_retries_only_the_rejected_decision_after_a_write(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    prompt = "Save the verified report."
    write = write_call("save", "report.txt", "Verified.")
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), tool_response(protocol, write), overflow(protocol),
        text_response(protocol, RESPONSE), text_response(protocol, "Saved."), text_response(protocol, "Continued."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Review.")
        events = await complete_turn(agent, prompt)
        assert events[-1] == TurnFinished("completed", turn_id=2, step=3)
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == [1, 2, 3]
        assert [e.step for e in events if isinstance(e, CompactionUsage)] == [2]
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["save"]
        assert [e.result.status for e in events if isinstance(e, ToolFinished)] == ["success"]
        assert [e.text for e in events if isinstance(e, ReplyCompleted)] == ["Saved."]
        [result] = [e for e in events if isinstance(e, CompactionFinished)]
        assert result.source == "recovery" and result.reason == "completed"
        assert result.before_tokens is not None and result.after_tokens is not None
        assert result.before_tokens > result.after_tokens
        await complete_turn(agent, "Follow up.")

    assert (tmp_path / "report.txt").read_text() == "Verified."
    _, _, rejected, summary, retry, following = transport.requests
    assert OLD_REPLY.encode() in summary.content and prompt.encode() not in summary.content
    assert budgets(json.loads(retry.content))[-1][0] == result.after_tokens
    assert len(budgets(json.loads(retry.content))) == 2
    for request in (retry, following):
        body = json.loads(request.content)
        items = body["messages" if protocol == "anthropic" else "input"]
        assert OLD_REPLY not in str(body) and items[1]["content"] == SUMMARY
        assert request.content.count(prompt.encode()) == 1
        assert native_calls(body) == native_calls(json.loads(rejected.content))
        assert result_pairs(protocol, request) == result_pairs(protocol, rejected)
        [(key, saved)] = result_pairs(protocol, request)
        assert key == "save" and saved["status"] == "success"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("partial", [False, True])
async def test_stream_overflow_can_recover_a_pending_request_only_before_reply_text(
    protocol: str, partial: bool,
) -> None:
    reply = reply_events(protocol, text="Partial answer.")
    stream = reply[:text_gate(protocol) + int(partial)]
    if protocol == "anthropic":
        stream.append({"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long"}})
    else:
        failure = reply[-1]
        failure["type"] = "response.failed"
        failure["response"].update(status="failed", output=[], error={"code": "context_length_exceeded", "message": ""})
        stream.append(failure)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent."), ControlledSSE(stream),
        *([] if partial else [text_response(protocol, RESPONSE), text_response(protocol, "Complete.")]),
        text_response(protocol, "Next."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Check.")
        events = [e async for e in agent.stream_reply("Pending request.")]
        if partial:
            assert events[-1] == TurnFinished("failed", turn_id=3, step=1)
            assert not any(isinstance(e, (CompactionStarted, CompactionUsage, CompactionFinished)) for e in events)
        else:
            assert events[-1] == TurnFinished("completed", turn_id=3, step=2)
            assert [e.source for e in events if isinstance(e, CompactionFinished)] == ["recovery"]
            assert b"Pending request." not in transport.requests[-2].content
            retry = json.loads(transport.requests[-1].content)
            assert len(budgets(retry)) == 2 and transport.requests[-1].content.count(b"Pending request.") == 1
        assert "".join(e.text for e in events if isinstance(e, TextDelta)) == (
            "Partial answer." if partial else "Complete."
        )
        await complete_turn(agent, "Continue.")
    following = transport.requests[-1].content
    assert following.count(b"Pending request.") == (0 if partial else 1)
    assert b"Partial answer." not in following and (OLD_REPLY.encode() in following) == partial


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("failure, hint, summaries, decisions", [
    ("no-prefix", "older", [], [1, 2]),
    ("summary-rejected", "recovery", [2], [1, 2]),
    ("retry-rejected", "after compaction", [2], [1, 2, 3]),
])
async def test_unsuccessful_recovery_stops_and_keeps_the_write_for_the_next_turn(
    protocol: str, failure: str, hint: str, summaries: list[int], decisions: list[int],
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    transport = RecordingTransport([])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        if failure != "no-prefix":
            transport.enqueue(text_response(protocol, OLD_REPLY))
            await complete_turn(agent, "Review.")
        transport.enqueue(tool_response(protocol, write_call("save", "report", "Ready.")), overflow(protocol))
        if failure == "summary-rejected":
            transport.enqueue(overflow(protocol))
        elif failure == "retry-rejected":
            transport.enqueue(text_response(protocol, RESPONSE), overflow(protocol))
        events = [e async for e in agent.stream_reply("Write once.")]
        [error] = [str(e.error) for e in events if isinstance(e, AgentFailed)]
        assert hint in error and "shorter" in error
        assert [e.step for e in events if isinstance(e, CompactionStarted)] == summaries
        assert [e.step for e in events if isinstance(e, CompactionUsage)] == summaries
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == decisions
        transport.enqueue(text_response(protocol, "Continued."))
        await complete_turn(agent, "Inspect the report.")
    following = transport.requests[-1]
    assert following.content.count(b"Write once.") == 1 and (tmp_path / "report").read_text() == "Ready."
    assert (OLD_REPLY.encode() in following.content) == (failure == "summary-rejected")
    [(key, result)] = result_pairs(protocol, following)
    assert key == "save" and result["status"] == "success"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("rejected", [EXPECTED_STEP_LIMIT - 1, EXPECTED_STEP_LIMIT])
async def test_a_retry_can_use_the_last_step_but_not_create_an_extra_step(
    protocol: str, rejected: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("Verified.")
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY),
        *(tool_response(protocol, read_call(str(i), "notes")) for i in range(1, rejected)),
        overflow(protocol),
    ])
    if rejected == EXPECTED_STEP_LIMIT - 1:
        transport.enqueue(text_response(protocol, RESPONSE), tool_response(protocol, read_call("last", "notes")))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Review.")
        events = [e async for e in agent.stream_reply("Check notes.")]
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == list(range(1, EXPECTED_STEP_LIMIT + 1))
        assert [e.step for e in events if isinstance(e, CompactionUsage)] == (
            [EXPECTED_STEP_LIMIT - 1] if rejected == EXPECTED_STEP_LIMIT - 1 else []
        )
        assert events[-1] == TurnFinished(
            "step_limit" if rejected == EXPECTED_STEP_LIMIT - 1 else "failed", turn_id=2, step=EXPECTED_STEP_LIMIT,
        )
        transport.enqueue(text_response(protocol, "Next."))
        await complete_turn(agent, "Continue.")
    last, result = result_pairs(protocol, transport.requests[-1])[-1]
    assert last == ("last" if rejected == EXPECTED_STEP_LIMIT - 1 else str(EXPECTED_STEP_LIMIT - 1)) and result["output"] == "1\tVerified."


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_request_that_cannot_fit_on_its_own_leaves_older_steps_untouched(protocol: str) -> None:
    config = replace(provider_config(protocol), context_window=16_000)
    transport = RecordingTransport([text_response(protocol, OLD_REPLY * 2), text_response(protocol, "Recent.")])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Check.")
        events = [e async for e in agent.stream_reply("文" * 16_000)]
        assert events[-1] == TurnFinished("failed", turn_id=3, step=0)
        assert not any(isinstance(e, (CompactionStarted, CompactionUsage)) for e in events)
        assert any(isinstance(e, AgentFailed) and "shorter" in str(e.error) for e in events)
        transport.enqueue(text_response(protocol, "Continued."))
        await complete_turn(agent, "Retry.")
    assert OLD_REPLY.encode() in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_pause_blocks_auto_and_recovery_only_in_the_failing_session(protocol: str) -> None:
    config = replace(provider_config(protocol), context_window=16_000)
    for paused in (True, False):
        transport = RecordingTransport([text_response(protocol, OLD_REPLY * 2), text_response(protocol, "Recent.")])
        async with create_agent(config, transport=transport) as agent:
            await complete_turn(agent, "Review.")
            await complete_turn(agent, "Check.")
            if paused:
                for _ in range(3):
                    transport.enqueue(overflow(protocol))
                    [result] = [e async for e in agent.compact() if isinstance(e, CompactionFinished)]
                    assert result.reason == "failed"
                full = "文" * (16_000 - agent.context_budget().input_tokens)
                stopped = [e async for e in agent.stream_reply(full)]
                assert stopped[-1] == TurnFinished("failed", turn_id=3, step=0)
                assert any(isinstance(e, AgentFailed) and "/compact" in str(e.error) for e in stopped)
            transport.enqueue(httpx.Response(400, json={"error": {
                "type": "invalid_request_error", "message": "context too long; test-secret-never-display",
            }}))
            if not paused:
                transport.enqueue(text_response(protocol, RESPONSE), text_response(protocol, "Recovered."))
            events = [e async for e in agent.stream_reply("Continue.")]
            assert "test-secret-never-display" not in str(events)
            assert [e.source for e in events if isinstance(e, CompactionFinished)] == ([] if paused else ["recovery"])
            assert [e.reason for e in events if isinstance(e, TurnFinished)] == (["failed"] if paused else ["completed"])


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("failure", [400, 401, 429, "network", "output"])
async def test_non_overflow_errors_never_compact_even_when_history_can_shrink(
    protocol: str, failure: int | str,
) -> None:
    if isinstance(failure, int):
        error = {"type": "invalid_request_error", "message": "max_tokens exceeds the allowed output limit"}
        rejected: httpx.Response | ControlledSSE = httpx.Response(failure, json={"error": error})
    elif failure == "network":
        rejected = ControlledSSE([], read_error=httpx.ReadError("prompt is too long"))
    else:
        reply = reply_events(protocol, text="")
        if protocol == "anthropic":
            reply[-2]["delta"]["stop_reason"] = "model_context_window_exceeded"
        else:
            reply[-1]["type"] = "response.incomplete"
            reply[-1]["response"].update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        rejected = ControlledSSE(reply)
    transport = RecordingTransport([text_response(protocol, OLD_REPLY), text_response(protocol, "Recent."), rejected])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Check.")
        events = [e async for e in agent.stream_reply("Continue.")]
    assert events[-1] == TurnFinished("failed", turn_id=3, step=1)
    assert not any(isinstance(e, (CompactionStarted, CompactionUsage, CompactionFinished)) for e in events)
    assert len(transport.requests) == 3


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("fits", [False, True])
async def test_recovery_uses_the_new_estimate_without_a_second_auto_summary(protocol: str, fits: bool) -> None:
    config = replace(provider_config(protocol), context_window=16_000)
    recent = reply_events(protocol, text="文" * 5000)
    if protocol == "anthropic":
        recent[0]["message"]["usage"].update(cache_read_input_tokens=0, cache_creation_input_tokens=0)
    transport = RecordingTransport([text_response(protocol, OLD_REPLY), ControlledSSE(recent)])
    async with create_agent(config, transport=transport) as agent:
        target = 13_000 if fits else 16_000
        draft = "问" * (target - 5_000 - agent.context_budget().input_tokens)
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Recent request.")
        assert agent.context_budget(draft).input_tokens < 12_800
        transport.enqueue(overflow(protocol), text_response(protocol, RESPONSE))
        if fits:
            transport.enqueue(text_response(protocol, "Recovered."))
        events = [e async for e in agent.stream_reply(draft)]
        [summary] = [e for e in events if isinstance(e, CompactionFinished)]
        assert summary.source == "recovery" and summary.reason == "completed"
        assert summary.after_tokens is not None and summary.after_tokens >= target
        if fits:
            assert events[-1] == TurnFinished("completed", turn_id=3, step=2)
            assert budgets(json.loads(transport.requests[-1].content))[-1] == (summary.after_tokens, 16_000)
        else:
            assert events[-1] == TurnFinished("failed", turn_id=3, step=1)
            assert len(transport.requests) == 4 and any(isinstance(e, AgentFailed) for e in events)
