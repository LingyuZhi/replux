"""Conversation usage and delegation origins observed through actual model requests."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import PermissionRequested, ToolFinished, ToolStarted, TurnFinished
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_background_tasks import background, start_pair
from tests.test_compaction_recovery import overflow
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_tool_calls import call
from tests.test_memories import extraction, metered_response
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_run_command import command_call
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_wait_in_another_turn_keeps_the_original_task_and_counts_cumulative_usage_once(protocol: str) -> None:
    install(Path(".replux/agents/audit.md"),
            "name: audit\ndescription: Audit data.\npermissionMode: readOnly\nmodel: inspector", "Check.")
    report = reply_events(protocol, text="Two columns.")
    if protocol == "anthropic":
        report[0]["message"]["usage"].update(cache_read_input_tokens=1, cache_creation_input_tokens=2)
        report[-2]["usage"].update(cache_read_input_tokens=3, cost=0)
    else:
        usage = report[-1]["response"]["usage"]
        usage["input_tokens_details"].update(cached_tokens=3, cache_write_tokens=2)
        usage["cost"] = 0
    worker = ControlledSSE(report, gate_after=0)
    transport = RecordingTransport([
        tool_response(protocol, background("columns", "audit")), worker, text_response(protocol, "Checking."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        events = await complete_turn(agent, "Start the audit.")
        [task_id] = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished)]
        assert isinstance(task_id, str)
        transport.enqueue(
            tool_response(protocol, call("join", "agent", action="wait", task_ids=[task_id])),
            text_response(protocol, "Done."),
        )
        async for event in agent.stream_reply("Wait."):
            if isinstance(event, ToolStarted) and event.call_id == "join":
                worker.release.set()
        traces = agent.tasks.traces
        trace = traces.tasks[task_id]
        assert (trace.turn_id, trace.call_id) == (1, "columns")
        [request] = trace.requests
        assert request.model == json.loads(transport.requests[1].content)["model"] == "inspector"
        assert request.purpose == "decision"
        child = trace.usage
        assert child == traces.subagents
        assert (child.requests, child.steps, child.tool_calls) == (1, 1, 0)
        assert child.input_tokens.value == (16 if protocol == "anthropic" else 11)
        assert child.output_tokens.value == 5
        assert (child.cache_read.value, child.cache_write.value) == (3, 2)
        assert child.cost.value == 0 and not child.cost.partial
        main = traces.main.usage
        assert (main.requests, main.steps, main.tool_calls) == (4, 4, 2)
        assert main.cost.value is None
        total = traces.overall
        assert total.requests == len(transport.requests) == 5
        assert total.input_tokens.value == (60 if protocol == "anthropic" else 55)
        assert total.cost.value == 0 and total.cost.partial
        agent.switch_session()
        assert not agent.tasks.traces.tasks and agent.tasks.traces.overall.requests == 0


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_worker_classifier_recovery_and_retry_match_actual_requests_and_step_budget(protocol: str) -> None:
    Path("old.txt").write_text(OLD_REPLY)
    config = replace(provider_config(protocol), classifier_model="reviewer")
    transport = RecordingTransport([
        tool_response(protocol, call("job", "agent", subagent_type="general-purpose", prompt="Read and check.")),
        tool_response(protocol, read_call("old", "old.txt")),
        tool_response(protocol, command_call("check", "printf checked")),
        text_response(protocol, '{"decision":"allow","reason":"Prints a short receipt."}'),
        overflow(protocol), text_response(protocol, RESPONSE), text_response(protocol, "Checked."),
        text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport, permission_mode="auto") as agent:
        await complete_turn(agent, "Check the file.")
        traces = agent.tasks.traces
        [trace] = traces.tasks.values()
        assert [r.model for r in trace.requests] == [
            json.loads(r.content)["model"] for r in transport.requests[1:-1]
        ]
        assert trace.requests[2].model == "reviewer"
        assert [r.purpose for r in trace.requests] == [
            "decision", "decision", "classifier", "decision", "recovery", "retry",
        ]
        assert traces.overall.requests == len(transport.requests) == 8
        usage = trace.usage
        assert (usage.steps, usage.requests, usage.tool_calls) == (4, 6, 2)
        assert usage.input_tokens.value == 55 and usage.input_tokens.partial
        assert usage.output_tokens.value == (55 if protocol == "anthropic" else 25)


@pytest.mark.parametrize("limit", [1, 100])
async def test_cancelling_a_foreground_task_withdraws_its_approval_and_keeps_earlier_writes(
    limit: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("replux.agent.MAX_STEPS", limit)
    job = call("job", "agent", subagent_type="general-purpose", prompt="Save both.")
    batch = (job,) if limit == 1 else (job, command_call("later", "printf pending"))
    transport = RecordingTransport([
        tool_response("anthropic", *batch),
        tool_response("anthropic", write_call("save", "first", "saved"), write_call("skip", "second", "pending")),
        text_response("anthropic", "The first file was saved."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        events = []
        async for event in agent.stream_reply("Save both files."):
            events.append(event)
            if isinstance(event, PermissionRequested):
                if event.call_id == "save":
                    agent.resolve_permission(event.request_id, "allow_once")
                else:
                    assert event.task is not None
                    task_id = event.task.task_id
                    agent.cancel_task(task_id)
                    with pytest.raises(ValueError, match="Unknown"):
                        agent.resolve_permission(event.request_id, "allow_once")
        assert events[-1] == TurnFinished("step_limit" if limit == 1 else "completed", turn_id=1, step=1)
        assert len(transport.requests) == 2
        result, *later = [e.result for e in events if isinstance(e, ToolFinished)]
        assert [r.status for r in later] == ([] if limit == 1 else ["skipped"])
        assert result.status == "cancelled" and "first" in result.output
        assert Path("first").read_text() == "saved" and not Path("second").exists()
        trace = agent.tasks.traces.tasks[task_id]
        assert [(t.call_id, t.status) for t in trace.tools] == [("save", "success"), ("skip", "skipped")]
        assert "first" in trace.tools[0].result and "permission" in trace.tools[1].result
        [archived] = agent.session.read_turns()
        assert not archived.damaged and archived.reason == events[-1].reason
        assert "first" in archived.steps[-1].results["job"].result.output
        await complete_turn(agent, "What changed?")
        saved = dict(result_pairs("anthropic", transport.requests[-1]))["job"]
        assert saved["status"] == "cancelled" and "first" in saved["output"]


async def test_single_stop_keeps_partial_usage_and_stays_active_until_network_cleanup() -> None:
    stream = reply_events(text="Not a final report.")
    stream[0]["message"]["usage"].update(cache_read_input_tokens=3, cache_creation_input_tokens=0, cost=0.02)
    worker = ControlledSSE(stream, gate_after=2)
    sibling = ControlledSSE(gate_after=0)
    transport = start_pair("anthropic", worker, sibling, text_response("anthropic", "Started."))
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        events = await complete_turn(agent, "Check both.")
        [task_id] = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished) and e.call_id == "formats"]
        assert isinstance(task_id, str)
        task = agent.tasks.all[task_id]
        await worker.blocked.wait()
        assert task.status == "running" and task.trace.usage.input_tokens.value == 14
        worker.release_close.clear()
        try:
            agent.cancel_task(task_id)
            await worker.closing.wait()
            assert task.status == "cancelling" and task.ended_at is None and len(agent.tasks.active) == 2
        finally:
            worker.release_close.set()
        while task.status != "cancelled":
            await asyncio.sleep(0)
        assert worker.closed and not sibling.closed and len(agent.tasks.active) == 1
        assert task.ended_at is not None and task.ended_at >= task.trace.started_at
        assert not task.result.result and task.trace.usage.cost.value == 0.02
        assert not agent.tasks.pending and len(transport.requests) == 4


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_closed_consumer_keeps_reported_usage_including_the_summary_and_partial_decision(protocol: str) -> None:
    partial = reply_events(protocol)
    if protocol == "anthropic":
        partial[0]["message"]["usage"].update(cache_read_input_tokens=2, cache_creation_input_tokens=0, cost=0.03)
    else:
        partial[1]["response"]["usage"] = {
            "input_tokens": 13, "input_tokens_details": {"cached_tokens": 2}, "output_tokens": 1, "cost": 0.03,
        }
    pending = ControlledSSE(partial, gate_after=2)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), tool_response(protocol, call("compact", "compact_context", focus="Keep notes.")),
        text_response(protocol, RESPONSE), pending,
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(6):
        await complete_turn(agent, "Review the history.")
        stream = agent.stream_reply("Compact then continue.")
        await pending.blocked.wait()
        await stream.aclose()
        main = agent.tasks.traces.main
        assert [req.purpose for req in main.requests] == ["decision", "decision", "summary", "decision"]
        assert (main.usage.requests, main.usage.steps, main.usage.tool_calls) == (4, 3, 1)
        assert main.usage.input_tokens.value == 46 and main.usage.cache_read.value == 2
        assert main.usage.cost.value == 0.03 and main.usage.cost.partial and pending.closed


async def test_anthropic_cache_only_usage_preserves_the_known_input_lower_bound() -> None:
    reply = reply_events()
    reply[0]["message"]["usage"] = {"cache_read_input_tokens": 6, "cache_creation_input_tokens": 2}
    transport = RecordingTransport(ControlledSSE(reply))
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Hello.")
        total = agent.tasks.traces.overall
        assert total.input_tokens.value == 8 and total.input_tokens.partial
        assert not total.cache_read.partial and not total.cache_write.partial


async def test_memory_requests_count_only_in_the_conversation_that_produced_them() -> None:
    config = replace(provider_config(), memory_model="notes")
    extracted = asyncio.Event()
    transport = RecordingTransport([
        metered_response("anthropic", "One.", 1), metered_response("anthropic", extraction(None, None), 0.125),
        text_response("anthropic", "Two."), metered_response("anthropic", extraction(None, None), 0.5),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(5):
        agent.start_memory_updates(lambda _: extracted.set())
        await complete_turn(agent, "Review.")
        await agent.extract_memories()
        traces = agent.tasks.traces
        assert [(r.purpose, r.model) for r in traces.main.requests] == [("decision", config.model), ("memory", "notes")]
        assert traces.overall.steps == 1 and traces.overall.cost.value == 1.125
        await complete_turn(agent, "Proceed.")
        agent.switch_session()
        await extracted.wait()
        assert len(transport.requests) == 4 and agent.tasks.traces.overall.requests == 0


async def test_stopping_the_only_task_in_a_wait_returns_its_result_without_a_new_decision() -> None:
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", background("formats")), worker, text_response("anthropic", "Started."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        events = await complete_turn(agent, "Inspect formats.")
        [task_id] = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished)]
        assert isinstance(task_id, str)
        transport.enqueue(tool_response("anthropic", call("join", "agent", action="wait", task_ids=[task_id])))
        results = []
        async for event in agent.stream_reply("Wait for formats."):
            if isinstance(event, ToolStarted) and event.call_id == "join":
                agent.cancel_task(task_id)
            if isinstance(event, ToolFinished):
                results.append(event.result)
        [waited] = results
        assert waited.status == "cancelled" and task_id in waited.output
        assert worker.closed and len(transport.requests) == 4 and not agent.tasks.pending
        _, archived = agent.switch_session(agent.session.meta.id)
        assert not archived.damaged and archived.reason == "completed"
        assert archived.steps[-1].results["join"].result.status == "cancelled"
