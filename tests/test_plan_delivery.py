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
    AgentEvent, AgentFailed, AgentNotification, PlanCompleted, PlanDelta, ReplyCompleted, TextDelta,
    ThinkingDelta, ToolFinished, ToolStarted, TurnFinished, UserMessageAccepted,
)
from replux.permissions import PermissionMode
from tests.support import (
    EXPECTED_PLAN_TOOLS, EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events,
    thinking_events,
)
from tests.test_mcp_tool_calls import call, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import ToolRequest, batch_events, read_call, result_pairs
from tests.test_write_file import write_call


PLAN = "# Goal\nUpdate the notes.\n\n## Steps\n1. Edit notes.txt.\n\n## Validation\nRead the updated file."
TAGGED_REPLY = f"Review this proposal:\n<plan>\n{PLAN}\n</plan>\nReady for review."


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


def tool_with_text(protocol: str, request: ToolRequest, text: str) -> list[dict[str, Any]]:
    events = batch_events(protocol, (request,))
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


def plan_events(protocol: str, plan: str = PLAN, *, text: str = "Review this proposal.") -> list[dict[str, Any]]:
    return tool_with_text(protocol, call("proposal", "request_plan_approval", plan=plan), text)


def plan_response(protocol: str, plan: str = PLAN) -> ControlledSSE:
    return ControlledSSE(plan_events(protocol, plan))


def final_only_plan(protocol: str) -> list[dict[str, Any]]:
    """No text, thinking, or argument deltas. Only the complete native call carries the Plan."""
    events = plan_events(protocol)
    if protocol == "anthropic":
        start = next(event for event in events if event.get("index") == 2)
        start["content_block"]["input"] = {"plan": PLAN}
        return [events[0], {**start, "index": 0}, {"type": "content_block_stop", "index": 0}, *events[-2:]]
    final = events[-1]
    final["response"]["output"] = final["response"]["output"][-1:]
    return [*events[:2], {**final, "sequence_number": 2}]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("permission", ["strict", "bypassPermissions"])
async def test_clarification_then_one_formal_plan_preserves_native_context(
    protocol: str, permission: PermissionMode,
) -> None:
    question = "Which file should the plan cover?"
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol, text=question)),
        plan_response(protocol),
        ControlledSSE(reply_events(protocol, text="Still in Plan Mode.")),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode=permission) as agent:
        agent.switch_mode("plan")
        clarification = [event async for event in agent.stream_reply("make a plan")]
        assert [event.text for event in clarification if isinstance(event, ReplyCompleted)] == [question]
        assert not any(isinstance(event, PlanCompleted) for event in clarification)
        received = await complete_turn(agent, "only notes.txt")
        [plan] = [event for event in received if isinstance(event, PlanCompleted)]
        assert plan.text == PLAN and plan.response_text == "Review this proposal."
        assert (plan.input_tokens, plan.output_tokens) == (11, 20 if protocol == "anthropic" else 5)
        assert "".join(event.text for event in received if isinstance(event, TextDelta)) == plan.response_text
        assert agent.pending_plan == plan and agent.is_idle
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
    assert native_calls(body) == [("proposal", "request_plan_approval", {"plan": PLAN})]
    [(key, result)] = result_pairs(protocol, transport.requests[2])
    assert key == "proposal" and result["status"] == "success"
    assert "delivered for review" in result["output"] and "approved" not in result["output"]
    assert question in transport.requests[2].content.decode()
    reminder = context[-2]["content"]
    assert "request_plan_approval" in reminder and "Markdown" in reminder and "<plan>" not in reminder
    assert {tool["name"] for tool in body["tools"]} == EXPECTED_PLAN_TOOLS
    tool = next(t for t in body["tools"] if t["name"] == "request_plan_approval")
    schema = tool["input_schema" if protocol == "anthropic" else "parameters"]
    assert schema["required"] == ["plan"] and schema["additionalProperties"] is False
    description = schema["properties"]["plan"]["description"]
    assert all(word in description for word in ("Markdown", "goal", "implementation steps", "validation"))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("batch", ["work", "mixed", "duplicate"])
async def test_only_a_single_plan_mode_submission_can_execute(protocol: str, batch: str) -> None:
    first = (("first", "request_plan_approval", ('{"plan":"First ', 'draft."}')) if batch == "duplicate"
             else write_call("first", "unapproved", "should not run"))
    proposal = call("proposal", "request_plan_approval", plan=PLAN)
    transport = RecordingTransport([
        tool_response(protocol, first, proposal), tool_response(protocol, proposal),
        text_response(protocol, "I need more information."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        if batch != "work":
            agent.switch_mode("plan")
        events = await complete_turn(agent, "Consider a change.")
        assert not Path("unapproved").exists()
        assert not any(isinstance(event, ToolStarted) and event.step == 1 for event in events)
        rejected = result_pairs(protocol, transport.requests[1])
        assert [key for key, _ in rejected] == ["first", "proposal"]
        assert all(item["error_code"] == "exclusive_tool_batch" and "alone" in item["output"] for _, item in rejected)
        deltas = [event for event in events if isinstance(event, PlanDelta)]
        if batch == "work":
            assert not deltas
            assert len(transport.requests) == 3 and agent.pending_plan is None
            assert "request_plan_approval" not in {t["name"] for t in json.loads(transport.requests[0].content)["tools"]}
            assert result_pairs(protocol, transport.requests[2])[-1][1]["error_code"] == "work_mode_denied"
        else:
            drafts: dict[tuple[int, str], str] = {}
            for delta in deltas:
                assert delta.turn_id == 1 and delta.step is not None
                key = delta.step, delta.call_id
                drafts[key] = drafts.get(key, "") + delta.text
            expected = {(1, "proposal"): PLAN, (2, "proposal"): PLAN}
            if batch == "duplicate":
                expected[1, "first"] = "First draft."
            assert drafts == expected
            assert len(transport.requests) == 2 and agent.pending_plan is not None
            assert agent.pending_plan.step == 2 and agent.pending_plan.text == PLAN


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("invalid", [{}, {"plan": " \n\t"}, {"plan": 7}, {"plan": PLAN, "approved": True}])
async def test_only_a_completed_revision_replaces_the_plan_pending_review(
    protocol: str, invalid: dict[str, object],
) -> None:
    revision = PLAN.replace("notes.txt", "guide.txt")
    transport = RecordingTransport([
        tool_response(protocol, call("first", "request_plan_approval", plan=PLAN)),
        text_response(protocol, "The file is local."),
        tool_response(protocol, call("invalid", "request_plan_approval", **invalid)),
        text_response(protocol, "<plan>Invalid.</plan><plan>Duplicate.</plan>"),
        tool_response(protocol, call("second", "request_plan_approval", plan=revision)),
        text_response(protocol, "Updated the guide."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        events = await complete_turn(agent, "Plan a notes update.")
        [original] = [e for e in events if isinstance(e, PlanCompleted)]
        assert agent.pending_plan == original
        agent.switch_mode("plan")
        await complete_turn(agent, "Where is the file?")
        assert agent.pending_plan == original
        rejected = await complete_turn(agent, "Revise the plan.")
        assert not any(isinstance(event, ToolStarted) for event in rejected)
        assert result_pairs(protocol, transport.requests[3])[-1][1]["error_code"] == "invalid_arguments"
        assert agent.pending_plan == original
        events = await complete_turn(agent, "Use guide.txt instead.")
        [updated] = [e for e in events if isinstance(e, PlanCompleted)]
        assert updated.text == PLAN.replace("notes.txt", "guide.txt")
        assert agent.pending_plan == updated

        agent.switch_mode("work")
        assert agent.pending_plan is None and len(transport.requests) == 5
        await complete_turn(agent, "Implement the revised plan.")
        assert agent.pending_plan is None
        agent.switch_mode("plan")
        assert agent.pending_plan is None and len(transport.requests) == 6


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_only_a_successful_submission_survives_as_a_formal_plan_on_resume(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, call("proposal", "request_plan_approval", plan=PLAN)),
        text_response(protocol, TAGGED_REPLY), text_response(protocol, "Check the original."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        await complete_turn(agent, "Propose a plan.")
        await complete_turn(agent, "Show literal tags.")
        formal, ordinary = agent.switch_session(agent.session.meta.id)
        assert formal.reason == "completed" and formal.committed and formal.plan.text == PLAN
        assert ordinary.reply == TAGGED_REPLY and ordinary.plan.text is None
        assert agent.mode == "work" and agent.pending_plan is None and len(transport.requests) == 2
        await complete_turn(agent, "Review the original.")
    request = transport.requests[2]
    assert native_calls(json.loads(request.content)) == [("proposal", "request_plan_approval", {"plan": PLAN})]
    [(key, result)] = result_pairs(protocol, request)
    assert key == "proposal" and result["status"] == "success"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode,text", [
    ("work", TAGGED_REPLY), ("work", "<plan>Unclosed in Work Mode."),
    ("plan", TAGGED_REPLY), ("plan", "<plan>Unfinished proposal."), ("plan", "<plan></plan>"),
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
        ControlledSSE(tool_with_text(protocol, read_call("read", "notes.txt"), marker_text)),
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
        events = thinking_events(chunks=(TAGGED_REPLY,))
    else:
        events = reply_events(protocol)
        reasoning = {
            "id": "rs_plan", "type": "reasoning", "status": "completed",
            "summary": [{"type": "summary_text", "text": TAGGED_REPLY}],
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
    assert TAGGED_REPLY.replace("\n", "\\n") in native
    assert ("opaque-signature+/=" if protocol == "anthropic" else "opaque-plan-reasoning") in native


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_waits_for_native_completion_and_stream_cleanup(protocol: str) -> None:
    pending = plan_response(protocol)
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
async def test_cancelling_event_delivery_after_a_successful_submission_keeps_the_plan(
    protocol: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The finished tool has saved its result while the consumer is still reading ToolStarted.
    monkeypatch.setattr("replux.event_stream.EVENT_QUEUE_CAPACITY", 1)
    transport = RecordingTransport([plan_response(protocol), text_response(protocol, "Discuss the plan.")])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        agent.switch_mode("plan")
        received = []
        async for event in agent.stream_reply("Plan the change."):
            received.append(event)
            if isinstance(event, ToolStarted):
                agent.cancel()
        finished, delivery, terminal = received[-3:]
        assert isinstance(finished, ToolFinished) and finished.result.status == "success"
        assert isinstance(delivery, PlanCompleted) and delivery == agent.pending_plan and delivery.text == PLAN
        assert terminal == TurnFinished("completed", turn_id=1, step=1)
        [saved] = agent.session.read_turns()
        assert saved.reason == "completed" and saved.plan.text == PLAN
        await complete_turn(agent, "What should I review?")
    [(key, result)] = result_pairs(protocol, transport.requests[1])
    assert key == "proposal" and result["status"] == "success"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_complete_native_plan_is_delivered_even_without_text_deltas(protocol: str) -> None:
    transport = RecordingTransport(ControlledSSE(final_only_plan(protocol)))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("make a plan")]
    assert [event.text for event in received if isinstance(event, PlanCompleted)] == [PLAN]
    assert not any(isinstance(event, (TextDelta, PlanDelta)) for event in received)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_formal_plan_preserves_markdown_indentation_and_hard_line_breaks(protocol: str) -> None:
    markdown = "    retained_code_indent()\n\nParagraph with a hard line break.  "
    transport = RecordingTransport(plan_response(protocol, markdown))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("plan with a code example")]
    [plan] = [event for event in received if isinstance(event, PlanCompleted)]
    assert plan.text == markdown
    assert plan.response_text == "Review this proposal."


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["request_error", "truncated", "close_error", "cancelled"])
async def test_interrupted_submission_keeps_the_previous_plan(protocol: str, ending: str) -> None:
    text = "Checking a revision."
    events = plan_events(protocol, PLAN.replace("notes.txt", "other.txt"), text=text)
    last_delta = next(index for index, event in enumerate(events)
                      if event["type"] == "response.function_call_arguments.delta"
                      or (event["type"] == "content_block_delta" and event["delta"]["type"] == "input_json_delta"))
    pending = ControlledSSE(
        events if ending in {"close_error", "cancelled"} else events[:last_delta + 1],
        gate_after=last_delta if ending == "cancelled" else None,
        read_error=httpx.ReadTimeout("offline request failure") if ending == "request_error" else None,
        close_error=httpx.ReadError("offline cleanup failure") if ending == "close_error" else None,
    )
    transport = RecordingTransport([
        plan_response(protocol), pending, text_response(protocol, "Start a new proposal."),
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
        original, interrupted = agent.session.read_turns()
        assert original.plan.text == PLAN and interrupted.plan.text is None and interrupted.reason == ended.reason
        _ = [event async for event in agent.stream_reply("try a fresh plan")]
    body = json.loads(transport.requests[2].content)
    context = body["messages" if protocol == "anthropic" else "input"]
    native = json.dumps(context, ensure_ascii=False)
    assert "unfinished planning turn" not in native and "other.txt" not in native


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ordinary_tool", [False, True])
async def test_last_step_completes_only_for_a_successful_plan_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, ordinary_tool: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("<plan>Tool result.</plan>", encoding="utf-8")
    batch = tool_with_text(protocol, read_call("read", "notes.txt"), "<plan>Intermediate proposal.</plan>")
    streams = [ControlledSSE(batch) for _ in range(EXPECTED_STEP_LIMIT - 1)]
    streams.append(ControlledSSE(batch if ordinary_tool else plan_events(protocol)))
    streams.append(ControlledSSE(reply_events(protocol, text="Review the recorded facts.")))
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        received = [event async for event in agent.stream_reply("keep exploring")]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT and agent.mode == "plan"
        plans = [event for event in received if isinstance(event, PlanCompleted)]
        assert [plan.text for plan in plans] == ([] if ordinary_tool else [PLAN])
        assert not any(isinstance(event, (ReplyCompleted, AgentNotification)) for event in received)
        [ended] = [event for event in received if isinstance(event, TurnFinished)]
        assert ended is received[-1] and ended.step == EXPECTED_STEP_LIMIT
        assert ended.reason == ("step_limit" if ordinary_tool else "completed")
        assert all(event.step == EXPECTED_STEP_LIMIT and event.turn_id == ended.turn_id for event in plans)
        [saved] = agent.session.read_turns()
        assert saved.reason == ended.reason and saved.plan.text == (None if ordinary_tool else PLAN)
        _ = [event async for event in agent.stream_reply("review the exploration")]
    [follow_up_request] = transport.requests[EXPECTED_STEP_LIMIT:]
    results = result_pairs(protocol, follow_up_request)
    assert len(results) == EXPECTED_STEP_LIMIT
    if not ordinary_tool:
        key, delivery = results.pop()
        assert key == "proposal" and delivery["status"] == "success"
    assert all(result["output"] == "1\t<plan>Tool result.</plan>" for _, result in results)
