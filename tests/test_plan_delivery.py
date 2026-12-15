"""Formal Plan delivery through Agent events and native protocol requests."""

import asyncio
from contextlib import aclosing
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.events import (
    AgentEvent, AgentFailed, AgentNotification, PlanCompleted, ReplyCompleted, TextDelta,
    ThinkingDelta, ToolFinished, TurnFinished, UserMessageAccepted,
)
from tests.support import (
    EXPECTED_PLAN_TOOLS, EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events,
    thinking_events,
)
from tests.test_permission_acceptance import complete_turn, text_response
from tests.test_tool_batch import batch_events, read_call, result_pairs


PLAN = "# Goal\nUpdate the notes.\n\n## Steps\n1. Edit notes.txt.\n\n## Validation\nRead the updated file."
PLAN_RESPONSE = f"Review this proposal:\n<plan>\n{PLAN}\n</plan>\nReady for review."


def fragmented_reply(protocol: str, chunks: tuple[str, ...]) -> list[dict[str, Any]]:
    """Split text at the transport boundary while retaining the native response."""
    events = reply_events(protocol, text="".join(chunks))
    kind = "content_block_delta" if protocol == "anthropic" else "response.output_text.delta"
    first = next(index for index, event in enumerate(events) if event["type"] == kind)
    template = events[first]
    deltas = [
        {**template, "delta": {"type": "text_delta", "text": chunk} if protocol == "anthropic" else chunk}
        for chunk in chunks
    ]
    events = events[:first] + deltas + [event for event in events[first:] if event["type"] != kind]
    if protocol == "openai":
        for number, event in enumerate(events):
            event["sequence_number"] = number
    return events


def plan_tool_events(protocol: str, *, text: str = "<plan>Intermediate proposal.</plan>") -> list[dict[str, Any]]:
    events = batch_events(protocol, (read_call("read", "notes.txt"),))
    for event in events:
        if event["type"] == "content_block_delta":
            delta = event["delta"]
            if delta["type"] == "text_delta":
                delta["text"] = text
            elif delta["type"] == "thinking_delta":
                delta["thinking"] = text
        elif event["type"] == "response.output_text.delta":
            event["delta"] = text
        elif event["type"] == "response.output_text.done":
            event["text"] = text
        elif event["type"] == "response.completed":
            event["response"]["output"][0]["summary"][0]["text"] = text
            event["response"]["output"][1]["content"][0]["text"] = text
    return events


def final_only_reply(protocol: str) -> list[dict[str, Any]]:
    events = reply_events(protocol, text=PLAN_RESPONSE)
    if protocol == "anthropic":
        events = [event for event in events if event["type"] != "content_block_delta"]
        events[1]["content_block"]["text"] = PLAN_RESPONSE
    else:
        events = [event for event in events if event["type"] != "response.output_text.delta"]
    return events


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_clarification_then_one_formal_plan_preserves_native_context(protocol: str) -> None:
    question = "Which file should the plan cover?"
    chunks = ("Review this proposal:\n<pl", "an>\n", PLAN, "\n</p", "lan>\nReady for review.")
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol, text=question)),
        ControlledSSE(fragmented_reply(protocol, chunks)),
        ControlledSSE(reply_events(protocol, text="Still in Plan Mode.")),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        clarification = [event async for event in agent.stream_reply("make a plan")]
        assert [event.text for event in clarification if isinstance(event, ReplyCompleted)] == [question]
        assert not any(isinstance(event, PlanCompleted) for event in clarification)
        received = [event async for event in agent.stream_reply("only notes.txt")]
        [plan] = [event for event in received if isinstance(event, PlanCompleted)]
        assert plan.text == PLAN and plan.response_text == PLAN_RESPONSE
        assert (plan.input_tokens, plan.output_tokens) == (11, 5)
        assert "".join(event.text for event in received if isinstance(event, TextDelta)) == PLAN_RESPONSE
        assert not any(isinstance(event, ReplyCompleted) for event in received)
        [accepted] = [event for event in received if isinstance(event, UserMessageAccepted)]
        [ended] = [event for event in received if isinstance(event, TurnFinished)]
        assert accepted.user_input == "only notes.txt" and accepted.turn_id == plan.turn_id == ended.turn_id
        assert plan.step == ended.step == 1
        assert ended is received[-1] and ended.reason == "completed"
        assert agent.mode == "plan" and len(transport.requests) == 2
        _ = [event async for event in agent.stream_reply("review the proposal")]

    body = json.loads(transport.requests[2].content)
    context = body["messages" if protocol == "anthropic" else "input"]
    assert context.count({"role": "user", "content": "only notes.txt"}) == 1
    assert json.dumps(context, ensure_ascii=False).count(PLAN_RESPONSE.replace("\n", "\\n")) == 1
    assert question in transport.requests[2].content.decode()
    reminder = context[-2]["content"]
    assert "<plan>" in reminder and "</plan>" in reminder and "Markdown" in reminder
    assert {tool["name"] for tool in body["tools"]} == EXPECTED_PLAN_TOOLS


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_only_a_completed_revision_replaces_the_plan_pending_review(protocol: str) -> None:
    revision = PLAN_RESPONSE.replace("notes.txt", "guide.txt")
    transport = RecordingTransport([
        text_response(protocol, PLAN_RESPONSE), text_response(protocol, "The file is local."),
        text_response(protocol, "<plan>Invalid.</plan><plan>Duplicate.</plan>"),
        text_response(protocol, revision), text_response(protocol, "Updated the guide."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        events = await complete_turn(agent, "Plan a notes update.")
        [original] = [e for e in events if isinstance(e, PlanCompleted)]
        assert agent.pending_plan == original
        agent.switch_mode("plan")
        await complete_turn(agent, "Where is the file?")
        assert agent.pending_plan == original
        await complete_turn(agent, "Revise the plan.")
        assert agent.pending_plan == original
        events = await complete_turn(agent, "Use guide.txt instead.")
        [updated] = [e for e in events if isinstance(e, PlanCompleted)]
        assert updated.text == PLAN.replace("notes.txt", "guide.txt")
        assert agent.pending_plan == updated

        agent.switch_mode("work")
        assert agent.pending_plan is None and len(transport.requests) == 4
        await complete_turn(agent, "Implement the revised plan.")
        assert agent.pending_plan is None
        agent.switch_mode("plan")
        assert agent.pending_plan is None and len(transport.requests) == 5


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("text", [
    "<plan>Keep this unfinished proposal.",
    "Before an empty plan.<plan> \n\t </plan>After the empty plan.",
    "<plan></plan>",
    "<plan>First proposal.</plan>Between.<plan>Second proposal.</plan>",
    "Orphan closing marker.</plan>",
    "<plan>Outer.<plan>Inner.</plan></plan>",
])
async def test_invalid_plan_keeps_reply_and_completes_without_retry(protocol: str, text: str) -> None:
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol, text=text)),
        ControlledSSE(reply_events(protocol, text="Continue reviewing.")),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("propose a plan")]
        assert [event.text for event in received if isinstance(event, ReplyCompleted)] == [text]
        assert not any(isinstance(event, PlanCompleted) for event in received)
        [notice] = [event for event in received if isinstance(event, AgentNotification)]
        assert "No formal Plan" in notice.message
        assert notice.turn_id == received[0].turn_id and notice.step == 1
        [ended] = [event for event in received if isinstance(event, TurnFinished)]
        assert ended is received[-1] and ended.reason == "completed"
        assert agent.mode == "plan" and len(transport.requests) == 1
        _ = [event async for event in agent.stream_reply("keep discussing")]
    body = json.loads(transport.requests[1].content)
    context = body["messages" if protocol == "anthropic" else "input"]
    assert text.replace("\n", "\\n").replace("\t", "\\t") in json.dumps(context, ensure_ascii=False)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode,text", [
    ("work", PLAN_RESPONSE), ("work", "<plan>Unclosed in Work Mode."),
    ("plan", "What scope should the plan cover?"), ("plan", "Literal suffix <pla"),
])
async def test_ordinary_replies_do_not_deliver_a_plan_or_format_notice(protocol: str, mode: str, text: str) -> None:
    transport = RecordingTransport(ControlledSSE(reply_events(protocol, text=text)))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        if mode == "plan":
            agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("discuss the change")]
        assert [event.text for event in received if isinstance(event, ReplyCompleted)] == [text]
        assert not any(isinstance(event, (PlanCompleted, AgentNotification)) for event in received)
        assert agent.mode == mode and len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("marker_text", ["<plan>Intermediate proposal.</plan>", "<plan>Unfinished intermediate proposal."])
async def test_thinking_tool_results_and_intermediate_responses_do_not_deliver_a_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, marker_text: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    content = "<plan>File content is not a formal Plan.</plan>"
    (tmp_path / "notes.txt").write_text(content, encoding="utf-8")
    question = "Which change should I plan?"
    transport = RecordingTransport([
        ControlledSSE(plan_tool_events(protocol, text=marker_text)),
        ControlledSSE(reply_events(protocol, text=question)),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("explore before planning")]
        assert not any(isinstance(event, (PlanCompleted, AgentNotification)) for event in received)
        assert [event.text for event in received if isinstance(event, ReplyCompleted)] == [question]
        [result] = [event.result for event in received if isinstance(event, ToolFinished)]
        assert result.status == "success" and result.output == f"1\t{content}"
        if protocol == "anthropic":
            assert [event.text for event in received if isinstance(event, ThinkingDelta)] == [marker_text]
        assert agent.mode == "plan" and len(transport.requests) == 2
    native = transport.requests[1].content.decode()
    assert marker_text in native
    assert ("tool-signature+/=" if protocol == "anthropic" else "opaque-offline-data") in native
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == f"1\t{content}"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_markers_in_final_thinking_are_not_a_formal_plan(protocol: str) -> None:
    if protocol == "anthropic":
        events = thinking_events(chunks=(PLAN_RESPONSE,))
    else:
        events = reply_events(protocol)
        reasoning = {
            "id": "rs_plan", "type": "reasoning", "status": "completed",
            "summary": [{"type": "summary_text", "text": PLAN_RESPONSE}],
            "encrypted_content": "opaque-plan-reasoning",
        }
        for event in events:
            if "output_index" in event:
                event["output_index"] += 1
        events[-1]["response"]["output"].insert(0, reasoning)
        events[2:2] = [
            {"type": "response.output_item.added", "output_index": 0, "item": {**reasoning, "status": "in_progress", "summary": []}},
            {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
        ]
        for number, event in enumerate(events):
            event["sequence_number"] = number
    transport = RecordingTransport([ControlledSSE(events), ControlledSSE(reply_events(protocol))])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("clarify the change")]
        assert [event.text for event in received if isinstance(event, ReplyCompleted)] == ["你好，世界\n"]
        assert not any(isinstance(event, (PlanCompleted, AgentNotification)) for event in received)
        _ = [event async for event in agent.stream_reply("continue the discussion")]
    native = transport.requests[1].content.decode()
    assert PLAN_RESPONSE.replace("\n", "\\n") in native
    assert ("opaque-signature+/=" if protocol == "anthropic" else "opaque-plan-reasoning") in native


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_waits_for_native_completion_and_stream_cleanup(protocol: str) -> None:
    pending = ControlledSSE(reply_events(protocol, text=PLAN_RESPONSE))
    pending.release_close.clear()
    transport = RecordingTransport(pending)
    received: list[AgentEvent] = []
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")

        async def consume() -> None:
            async with aclosing(agent.stream_reply("propose a plan")) as source:
                async for event in source:
                    received.append(event)

        consuming = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            assert not any(isinstance(event, (PlanCompleted, AgentNotification, TurnFinished)) for event in received)
        finally:
            pending.release_close.set()
            await asyncio.wait_for(consuming, timeout=2)
        assert pending.closed
        assert [event.text for event in received if isinstance(event, PlanCompleted)] == [PLAN]
        assert isinstance(received[-1], TurnFinished) and received[-1].reason == "completed"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_complete_native_plan_is_delivered_even_without_text_deltas(protocol: str) -> None:
    transport = RecordingTransport(ControlledSSE(final_only_reply(protocol)))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("make a plan")]
    assert [event.text for event in received if isinstance(event, PlanCompleted)] == [PLAN]
    assert not any(isinstance(event, TextDelta) for event in received)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_formal_plan_preserves_markdown_indentation_and_hard_line_breaks(protocol: str) -> None:
    markdown = "    retained_code_indent()\n\nParagraph with a hard line break.  "
    text = f"<plan>\n{markdown}\n</plan>"
    transport = RecordingTransport(ControlledSSE(reply_events(protocol, text=text)))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("plan with a code example")]
    [plan] = [event for event in received if isinstance(event, PlanCompleted)]
    assert plan.text == markdown
    assert plan.response_text == text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["request_error", "truncated", "close_error", "cancelled"])
@pytest.mark.parametrize("text", [PLAN_RESPONSE, "<plan>Unfinished proposal."])
async def test_interrupted_plan_is_not_delivered_or_treated_as_format_fallback(
    protocol: str, ending: str, text: str,
) -> None:
    events = reply_events(protocol, text=text)
    kind = "content_block_delta" if protocol == "anthropic" else "response.output_text.delta"
    last_delta = max(index for index, event in enumerate(events) if event["type"] == kind)
    pending = ControlledSSE(
        events if ending in {"close_error", "cancelled"} else events[:last_delta + 1],
        gate_after=last_delta if ending == "cancelled" else None,
        read_error=httpx.ReadTimeout("offline request failure") if ending == "request_error" else None,
        close_error=httpx.ReadError("offline cleanup failure") if ending == "close_error" else None,
    )
    transport = RecordingTransport([
        text_response(protocol, "<plan>Previous plan.</plan>"), pending, text_response(protocol, "Start a new proposal."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        events_before = await complete_turn(agent, "Plan the change.")
        [previous] = [e for e in events_before if isinstance(e, PlanCompleted)]
        source = agent.stream_reply("unfinished planning turn")
        try:
            if ending == "cancelled":
                await asyncio.wait_for(pending.blocked.wait(), timeout=2)
                agent.cancel()
            received = [event async for event in source]
        finally:
            pending.release.set()
            await source.aclose()
        assert "".join(event.text for event in received if isinstance(event, TextDelta)) == text
        assert not any(isinstance(event, (PlanCompleted, ReplyCompleted, AgentNotification)) for event in received)
        assert len([event for event in received if isinstance(event, AgentFailed)]) == (ending != "cancelled")
        [ended] = [event for event in received if isinstance(event, TurnFinished)]
        assert ended is received[-1] and ended.reason == ("cancelled" if ending == "cancelled" else "failed")
        assert agent.mode == "plan" and len(transport.requests) == 2 and pending.closed
        assert agent.pending_plan == previous
        _ = [event async for event in agent.stream_reply("try a fresh plan")]
    body = json.loads(transport.requests[2].content)
    context = body["messages" if protocol == "anthropic" else "input"]
    native = json.dumps(context, ensure_ascii=False)
    assert "unfinished planning turn" not in native and "proposal" not in native


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("final_tools", [False, True])
async def test_plan_on_the_last_step_requires_a_final_response_without_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, final_tools: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("<plan>Tool result.</plan>", encoding="utf-8")
    batch = plan_tool_events(protocol)
    streams = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT - 1)]
    streams.append(ControlledSSE(batch if final_tools else reply_events(protocol, text=PLAN_RESPONSE)))
    streams.append(ControlledSSE(reply_events(protocol, text="Review the recorded facts.")))
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("keep exploring")]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT and agent.mode == "plan"
        plans = [event for event in received if isinstance(event, PlanCompleted)]
        assert [plan.text for plan in plans] == ([] if final_tools else [PLAN])
        assert not any(isinstance(event, (ReplyCompleted, AgentNotification)) for event in received)
        [ended] = [event for event in received if isinstance(event, TurnFinished)]
        assert ended is received[-1] and ended.step == EXPECTED_STEP_LIMIT
        assert ended.reason == ("step_limit" if final_tools else "completed")
        assert all(event.step == EXPECTED_STEP_LIMIT and event.turn_id == ended.turn_id for event in plans)
        _ = [event async for event in agent.stream_reply("review the exploration")]
    [follow_up_request] = transport.requests[EXPECTED_STEP_LIMIT:]
    results = result_pairs(protocol, follow_up_request)
    assert len(results) == (EXPECTED_STEP_LIMIT if final_tools else EXPECTED_STEP_LIMIT - 1)
    assert all(result["output"] == "1\t<plan>Tool result.</plan>" for _, result in results)
