"""Compaction triggers at decision boundaries through public Agent events and native requests."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import pytest

from replux.agent import create_agent
from replux.events import (
    AgentFailed, CompactionFinished, CompactionStarted, CompactionUsage, StepCacheUsage, ToolFinished, TurnFinished,
)
from replux.llm import AgentMode
from tests.support import EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_context_budget import budgets
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import ToolRequest, batch_events, read_call, result_pairs


def decision_batch(protocol: str, input_tokens: int, *calls: ToolRequest) -> list[dict[str, Any]]:
    events = batch_events(protocol, calls)
    if protocol == "anthropic":
        events[0]["message"]["usage"].update(
            input_tokens=input_tokens, cache_read_input_tokens=0, cache_creation_input_tokens=0,
        )
    else:
        events[-1]["response"]["usage"]["input_tokens"] = input_tokens
    return events


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", ["plan", "work"])
async def test_model_requests_compaction_below_threshold_after_the_whole_batch(
    protocol: str, mode: AgentMode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("Keep this result.")
    focus = "Preserve API constraints."
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY),
        tool_response(protocol, call("request", "compact_context", focus=focus), read_call("read", "notes")),
        text_response(protocol, RESPONSE), text_response(protocol, "Done."), text_response(protocol, "Next."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode(mode)
        await complete_turn(agent, "Review.")
        events = await complete_turn(agent, "Read and continue.")
        assert [type(e) for e in events if isinstance(e, (
            ToolFinished, CompactionStarted, CompactionUsage, CompactionFinished,
        ))] == [ToolFinished, ToolFinished, CompactionStarted, CompactionUsage, CompactionFinished]
        [result] = [e for e in events if isinstance(e, CompactionFinished)]
        assert result.source == "model" and result.reason == "completed"
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == [1, 2]
        assert events[-1] == TurnFinished("completed", turn_id=2, step=2)
        await complete_turn(agent, "Follow up.")

    first, decision, summary, resumed, following = [json.loads(r.content) for r in transport.requests]
    assert any(t["name"] == "compact_context" for t in first["tools"])
    assert first["tools"] == decision["tools"] == summary["tools"] == resumed["tools"]
    assert budgets(decision)[-1][0] < 102_400
    field = "messages" if protocol == "anthropic" else "input"
    assert focus in summary[field][-1]["content"] and summary[field][:-1] == decision[field][:-3]
    assert budgets(resumed)[-1][0] == result.after_tokens
    for body, request in zip((resumed, following), transport.requests[3:], strict=True):
        assert body[field][1]["content"] == SUMMARY and OLD_REPLY not in str(body)
        (key, registered), (_, read) = result_pairs(protocol, request)
        assert key == "request" and registered["status"] == "success" and "requested" in registered["output"]
        assert "Keep this result." in read["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_model_receives_a_skip_reason_when_there_is_only_one_step(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, call("request", "compact_context", focus="Keep the findings.")),
        text_response(protocol, "Continue."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Explore.")
    [result] = [e for e in events if isinstance(e, CompactionFinished)]
    assert result.reason == "skipped" and result.source == "model"
    assert not any(isinstance(e, (CompactionStarted, CompactionUsage)) for e in events)
    _, resumed = transport.requests
    assert dict(result_pairs(protocol, resumed))["request"]["status"] == "success"
    assert "No older Steps" in result.detail and result.detail.encode() in resumed.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("window,threshold", [(128_000, 102_400), (16_003, 12_802)])
@pytest.mark.parametrize("offset", [-1, 0, 1])
async def test_auto_compaction_counts_the_pending_turn_and_cached_input_at_the_threshold(
    protocol: str, window: int, threshold: int, offset: int,
) -> None:
    recent = reply_events(protocol, text="Recent.")
    cached = threshold - 2500
    if protocol == "anthropic":
        recent[0]["message"]["usage"].update(input_tokens=50, cache_read_input_tokens=cached, cache_creation_input_tokens=50)
    else:
        recent[-1]["response"]["usage"].update(input_tokens=cached + 100, input_tokens_details={"cached_tokens": cached})
    old = OLD_REPLY * (8 if window == 128_000 else 2)
    transport = RecordingTransport([text_response(protocol, old), ControlledSSE(recent)])
    config = replace(provider_config(protocol), context_window=window)
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Check.")
        draft = "Review def f(): return 42\n"
        draft += "文" * (threshold + offset - agent.context_budget(draft).input_tokens)
        assert agent.context_budget(draft).input_tokens == threshold + offset
        if offset >= 0:
            transport.enqueue(text_response(protocol, RESPONSE))
        transport.enqueue(text_response(protocol, "Done."))
        events = await complete_turn(agent, draft)
        assert events[-1] == TurnFinished("completed", turn_id=3, step=1)

    bodies = [json.loads(r.content) for r in transport.requests]
    field = "messages" if protocol == "anthropic" else "input"
    assert all(b["tools"] == bodies[0]["tools"] for b in bodies)
    assert bodies[-1][field].count({"role": "user", "content": draft}) == 1
    results = [e for e in events if isinstance(e, CompactionFinished)]
    if offset < 0:
        assert len(bodies) == 3 and not results and old in str(bodies[-1])
        assert budgets(bodies[-1])[-1] == (threshold - 1, window)
    else:
        assert len(bodies) == 4 and len(results) == 1
        assert results[0].source == "auto" and results[0].reason == "completed"
        assert old in str(bodies[2]) and draft not in str(bodies[2])
        assert bodies[-1][field][1]["content"] == SUMMARY
        assert budgets(bodies[-1])[-1] == (results[0].after_tokens, window)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_large_draft_does_not_evict_steps_within_the_retention_target(protocol: str) -> None:
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent."), text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "First.")
        await complete_turn(agent, "Second.")
        events = await complete_turn(agent, "文" * 103_000)
    assert not any(isinstance(e, (CompactionStarted, CompactionFinished, CompactionUsage)) for e in events)
    _, _, request = transport.requests
    assert OLD_REPLY.encode() in request.content and b"Recent." in request.content
    assert budgets(json.loads(request.content))[-1][0] > 102_400


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("excess", [-1, 0])
async def test_no_older_steps_are_silent_and_a_full_window_stops_before_sending(
    protocol: str, excess: int,
) -> None:
    config = replace(provider_config(protocol), context_window=16_000)
    transport = RecordingTransport([text_response(protocol, "Answered.")])
    async with create_agent(config, transport=transport) as agent:
        draft = "字" * 10_000
        draft += "文" * (16_000 + excess - agent.context_budget(draft).input_tokens)
        assert agent.context_budget(draft).input_tokens == 16_000 + excess
        events = [e async for e in agent.stream_reply(draft)]
        assert not any(isinstance(e, (CompactionStarted, CompactionUsage, CompactionFinished)) for e in events)
        if excess < 0:
            assert len(transport.requests) == 1 and events[-1] == TurnFinished("completed", turn_id=1, step=1)
        else:
            assert not transport.requests and events[-1] == TurnFinished("failed", turn_id=1, step=0)
            [failure] = [e for e in events if isinstance(e, AgentFailed)]
            assert "context window" in str(failure.error) and "shorter" in str(failure.error)
            await complete_turn(agent, "Try again.")
            assert draft.encode() not in transport.requests[0].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("manual", [True, False])
async def test_overlapping_triggers_share_one_summary_and_one_usage_record(protocol: str, manual: bool) -> None:
    calls = decision_batch(
        protocol, 102_400,
        call("first", "compact_context", focus="Keep the implementation details."),
        call("second", "compact_context", focus="Remember test failures."),
    )
    summary = reply_events(protocol, text=RESPONSE)
    if protocol == "anthropic":
        summary[0]["message"]["usage"].update(input_tokens=139, cache_read_input_tokens=0, cost=0)
    else:
        summary[-1]["response"]["usage"].update(input_tokens=139, input_tokens_details={"cached_tokens": 0}, cost=0.125)
    decision = ControlledSSE(calls, gate_after=0)
    compact = ControlledSSE(summary, gate_after=1)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), decision, compact, text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        await complete_turn(agent, "Review.")
        stream = agent.stream_reply("Continue.")
        await decision.blocked.wait()
        if manual:
            assert agent.queue_compaction("Omit implementation details.")
        decision.release.set()
        await compact.blocked.wait()
        assert not agent.queue_compaction("Duplicate")
        compact.release.set()
        events = [e async for e in stream]

    [result] = [e for e in events if isinstance(e, CompactionFinished)]
    assert result.source == ("manual" if manual else "model") and result.reason == "completed"
    assert [e for e in events if isinstance(e, CompactionUsage)] == [
        CompactionUsage(139, 5, 0, None, cost=0 if protocol == "anthropic" else 0.125, turn_id=2, step=1),
    ]
    assert events[-1] == TurnFinished("completed", turn_id=2, step=2)
    _, before, summary_request, resumed = [json.loads(r.content) for r in transport.requests]
    assert before["tools"] == summary_request["tools"] == resumed["tools"]
    prompt = summary_request["messages" if protocol == "anthropic" else "input"][-1]["content"]
    assert "Remember test failures." in prompt and "Keep the implementation details." in prompt
    if manual:
        assert prompt.index("Omit implementation details.") < prompt.index("Keep the implementation details.")
        assert "priority" in prompt and "conflict" in prompt


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("fits", [True, False])
async def test_summary_makes_room_for_focus_and_output_by_retaining_complete_steps(
    protocol: str, fits: bool,
) -> None:
    middle = "Second phase. " * (900 if fits else 1)
    focus = "focus " * (1500 if fits else 3600)
    # Leave room for the full tool catalog in both protocols before testing summary retention.
    config = replace(provider_config(protocol), context_window=16_400, max_output_tokens=3000)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, middle),
        tool_response(protocol, call("request", "compact_context", focus=focus)),
        *([text_response(protocol, RESPONSE)] if fits else []),
        text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "First.")
        await complete_turn(agent, "Second.")
        events = await complete_turn(agent, "Third.")

    [result] = [e for e in events if isinstance(e, CompactionFinished)]
    resumed = transport.requests[-1]
    assert middle.encode() in resumed.content
    assert [key for key, _ in result_pairs(protocol, resumed)] == ["request"]
    if fits:
        assert result.reason == "completed" and OLD_REPLY.encode() not in resumed.content
        summary = transport.requests[-2]
        assert OLD_REPLY.encode() in summary.content and middle.encode() not in summary.content
        assert focus in summary.content.decode() and b"Third." not in summary.content
    else:
        assert result.reason == "skipped" and "fit" in result.detail
        assert not any(isinstance(e, CompactionUsage) for e in events)
        assert len(transport.requests) == 4 and OLD_REPLY.encode() in resumed.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_auto_compaction_checks_the_batch_only_after_both_result_limits(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    sizes = {"huge": 9000, "large": 7000, "left": 6000, "right": 5000}
    for name, size in sizes.items():
        (tmp_path / name).write_text("文" * size)
    # Even after saving the single oversized result, 18k of other text would cross 102,400.
    batch = decision_batch(protocol, 86_000, *(read_call(name, name) for name in sizes))
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), ControlledSSE(batch), text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Explore.")
        events = await complete_turn(agent, "Read the four files.")
        assert not any(isinstance(e, (CompactionStarted, CompactionUsage, CompactionFinished)) for e in events)
        _, _, request = transport.requests
        assert 99_000 < budgets(json.loads(request.content))[-1][0] < 102_400
        results = result_pairs(protocol, request)
        assert [key for key, result in results if "result_path" in result["details"]] == ["huge", "large"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("reported", [102_400, 128_000])
async def test_failed_auto_compaction_preserves_the_decision_budget_and_allows_only_input_that_fits(
    protocol: str, reported: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("Unchanged.")
    batch = decision_batch(protocol, reported, read_call("read", "notes"))
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY * 8), ControlledSSE(batch), text_response(protocol, "Invalid summary."),
        text_response(protocol, "Continued."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Explore.")
        events = [e async for e in agent.stream_reply("Check notes.")]
        [result] = [e for e in events if isinstance(e, CompactionFinished)]
        assert result.reason == "failed" and result.source == "auto"
        [usage] = [e for e in events if isinstance(e, CompactionUsage)]
        assert usage.input_tokens == 11 and usage.cost is None
        if reported == 128_000:
            assert events[-1] == TurnFinished("failed", turn_id=2, step=1)
            assert len(transport.requests) == 3 and any(isinstance(e, AgentFailed) for e in events)
            agent.switch_mode("plan")
            await complete_turn(agent, "Inspect the earlier result.")
        else:
            assert events[-1] == TurnFinished("completed", turn_id=2, step=2)
            assert reported < budgets(json.loads(transport.requests[-1].content))[-1][0] < reported + 500
    _, _, _, resumed = transport.requests
    assert OLD_REPLY.encode() in resumed.content and b"Invalid summary." not in resumed.content
    assert dict(result_pairs(protocol, resumed))["read"]["output"] == "1\tUnchanged."


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_the_last_batch_finishes_without_a_model_or_auto_summary(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    notes = "Recorded. " * 80
    (tmp_path / "notes").write_text(notes)
    last = decision_batch(
        protocol, 102_400,
        call("last", "compact_context", focus="Last stage."), read_call("verify", "notes"),
    )
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), tool_response(protocol, call("early", "compact_context", focus="Keep tests.")),
        text_response(protocol, RESPONSE),
        *(tool_response(protocol, read_call(str(i), "notes")) for i in range(2, EXPECTED_STEP_LIMIT)),
        ControlledSSE(last),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Explore.")
        events = [e async for e in agent.stream_reply("Check the notes.")]
        assert events[-1] == TurnFinished("step_limit", turn_id=2, step=EXPECTED_STEP_LIMIT)
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == list(range(1, EXPECTED_STEP_LIMIT + 1))
        assert [e.step for e in events if isinstance(e, CompactionUsage)] == [1]
        assert [e.source for e in events if isinstance(e, CompactionFinished)] == ["model"]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT + 2
        transport.enqueue(text_response(protocol, RESPONSE), text_response(protocol, "Done."))
        following = await complete_turn(agent, "Continue.")
        assert [e.source for e in following if isinstance(e, CompactionFinished)] == ["auto"]
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["last"]["status"] == "success" and results["verify"]["output"] == "1\t" + notes
