"""Manual compaction at Step boundaries through the Agent and native requests."""

import asyncio
from contextlib import aclosing
from dataclasses import replace
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import (
    CompactionFinished, CompactionStarted, CompactionUsage, PermissionRequested, PlanCompleted, ReplyCompleted,
    StepCacheUsage, ToolFinished, TurnFinished,
)
from replux.prompt import mode_reminder
from tests.support import EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_agent_events import BurstSSE
from tests.test_context_budget import budgets
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_discovery import config_file, server
from tests.test_mcp_tool_calls import load, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import PLAN, plan_events, plan_response
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_compaction_waits_for_all_parallel_reads_before_resuming_the_turn(
    protocol: str, permission_project: Path,
) -> None:
    (permission_project / "review-notes.txt").write_text("Notes.")
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY),
        tool_response(protocol, read_call("first", "review-notes.txt"), read_call("second", "guide.txt")),
        text_response(protocol, RESPONSE), text_response(protocol, "Compared."), text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="default") as agent:
        await complete_turn(agent, "Review the API.")
        async with asyncio.timeout(5), aclosing(agent.stream_reply("Compare the notes.")) as stream:
            permission = None
            read = False
            events = []
            async for event in stream:
                events.append(event)
                if isinstance(event, PermissionRequested):
                    permission = event
                if isinstance(event, ToolFinished) and event.call_id == "second":
                    read = True
                if permission and read:
                    assert agent.queue_compaction("Keep the API")
                    assert not agent.queue_compaction("Duplicate")
                    assert len(transport.requests) == 2
                    agent.resolve_permission(permission.request_id, "allow_once")
                    permission = None
        await complete_turn(agent, "Continue.")

    assert [type(e) for e in events if isinstance(e, (
        ToolFinished, CompactionStarted, CompactionUsage, CompactionFinished, ReplyCompleted,
    ))] == [ToolFinished, ToolFinished, CompactionStarted, CompactionUsage, CompactionFinished, ReplyCompleted]
    assert [e.step for e in events if isinstance(e, StepCacheUsage)] == [1, 2]
    assert events[-1] == TurnFinished("completed", turn_id=2, step=2)
    [result] = [e for e in events if isinstance(e, CompactionFinished)]
    assert result.reason == "completed"
    _, _, summary, resumed, following = transport.requests
    assert b"Keep the API" in summary.content and b"Duplicate" not in summary.content
    assert b"Compare the notes." not in summary.content
    assert budgets(json.loads(resumed.content))[-1][0] == result.after_tokens
    for request in (resumed, following):
        body = json.loads(request.content)
        assert [key for key, _, _ in native_calls(body)] == ["first", "second"]
        assert [(key, r["output"]) for key, r in result_pairs(protocol, request)] == [
            ("first", "1\tNotes."), ("second", "1\tProject guide"),
        ]
        assert request.content.count(b"Compare the notes.") == 1
        assert str(body).count("Primary Request and Intent") == 1 and OLD_REPLY not in str(body)
        assert SUMMARY in [item.get("content") for item in body["messages" if protocol == "anthropic" else "input"]]
        assert b"tool-signature" not in request.content and b"opaque-offline-data" not in request.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_two_compactions_merge_the_previous_summary_and_evicted_steps_after_plan_delivery(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(tmp_path / "log")}, protocol))
    (tmp_path / "notes.txt").write_text("Initial notes.")
    (tmp_path / "guide").write_text("Use metric units.")
    changes = "Updated notes. " * 100
    write = ControlledSSE(batch_events(protocol, (write_call("edit", "notes.txt", changes),)), gate_after=6)
    check = ControlledSSE(batch_events(protocol, (read_call("verify", "notes.txt"),)), gate_after=6)
    task = "Apply the reviewed plan."
    quoted = RESPONSE.replace("Translate <summary>Details</summary>.", task)
    transport = RecordingTransport([
        tool_response(protocol, load("load", "docs/lookup")), text_response(protocol, OLD_REPLY),
        plan_response(protocol), tool_response(protocol, read_call("inspect", "notes.txt")),
        write, text_response(protocol, quoted.replace("api.py", "first-summary")),
        tool_response(protocol, read_call("guide", "guide")), check,
        text_response(protocol, quoted.replace("api.py", "second-summary")),
        text_response(protocol, "Verified."), text_response(protocol, "Next."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Load references.")
        agent.switch_mode("plan")
        await complete_turn(agent, "Plan the update.")
        agent.switch_mode("work")
        async with asyncio.timeout(5), aclosing(agent.stream_reply(task)) as stream:
            for response in (write, check):
                await response.blocked.wait()
                assert agent.queue_compaction()
                response.release.set()
            events = [e async for e in stream]
        assert events[-1] == TurnFinished("completed", turn_id=3, step=5)
        assert [e.reason for e in events if isinstance(e, CompactionFinished)] == ["completed", "completed"]
        await complete_turn(agent, "Continue.")

    assert (tmp_path / "notes.txt").read_text() == changes
    _, _, plan, work, _, first, resumed, _, second, verified, following = transport.requests
    field = "messages" if protocol == "anthropic" else "input"
    environment = json.loads(work.content)[field][0]
    for name in ("write_file", "mcp__docs__lookup"):
        assert name not in [t["name"] for t in json.loads(plan.content)["tools"]]
        for request in (work, first, resumed, second, verified):
            assert name in [t["name"] for t in json.loads(request.content)["tools"]]
    assert [k for k, _ in result_pairs(protocol, first)] == ["load", "proposal", "inspect"]
    assert b"Initial notes." in first.content and b"Updated notes." not in first.content
    assert b"Do not quote it again." in first.content
    assert [k for k, _ in result_pairs(protocol, second)] == ["proposal", "edit", "guide"]
    assert b"Use metric units." in second.content and b"Initial notes." not in second.content
    assert second.content.count(b"first-summary") == 1 and b"second-summary" not in second.content
    for request, key in ((resumed, "edit"), (verified, "verify"), (following, "verify")):
        body = json.loads(request.content)
        items = body[field]
        assert items[0] == environment and items.count(environment) == 1
        assert items.count({"role": "user", "content": task}) == 1
        assert request.content.count(task.encode()) == 1
        assert items.count({"role": "user", "content": mode_reminder("work")}) == (2 if request is following else 1)
        assert request.content.count(b"first-summary") == (1 if request is resumed else 0)
        assert request.content.count(b"second-summary") == (0 if request is resumed else 1)
        proposal, recent = native_calls(body)
        assert proposal == ("proposal", "request_plan_approval", {"plan": PLAN}) and recent[0] == key
        assert [(k, r["status"]) for k, r in result_pairs(protocol, request)] == [
            ("proposal", "success"), (key, "success"),
        ]
        assert b"tool-signature" not in request.content and b"opaque-offline-data" not in request.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_new_planning_session_releases_the_prior_work_plan(protocol: str) -> None:
    transport = RecordingTransport([
        plan_response(protocol), text_response(protocol, OLD_REPLY),
        text_response(protocol, "Which endpoint?"), text_response(protocol, RESPONSE),
        text_response(protocol, "New proposal."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        await complete_turn(agent, "Plan a notes update.")
        agent.switch_mode("work")
        await complete_turn(agent, "Finish the notes.")
        agent.switch_mode("plan")
        await complete_turn(agent, "Start a new plan for an API change.")
        assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
        await complete_turn(agent, "The lookup endpoint.")
    assert b"Update the notes." in transport.requests[-2].content
    assert b"Update the notes." not in transport.requests[-1].content
    assert b"Which endpoint?" in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("cancel", [True, False])
async def test_rejected_step_counts_toward_the_budget_but_stays_pending(
    protocol: str, cancel: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    task = "Plan the pending edit. " * 150
    # The rejected option exceeds the single-result budget while the decision still fits.
    command = command_call("blocked", "ls --" + "invalid" * 500 + " notes")
    denied = ControlledSSE(batch_events(protocol, (command,)), gate_after=0)
    answer = ControlledSSE(reply_events(protocol, text="Need clarification."), gate_after=3)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent."), denied,
        text_response(protocol, RESPONSE), answer, text_response(protocol, "Next."),
    ])
    config = replace(provider_config(protocol), context_window=16_000)
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Review.")
        await complete_turn(agent, "Check.")
        agent.switch_mode("plan")
        async with asyncio.timeout(5), aclosing(agent.stream_reply(task)) as stream:
            await denied.blocked.wait()
            assert agent.queue_compaction()
            denied.release.set()
            await answer.blocked.wait()
            if cancel:
                agent.cancel()
            else:
                answer.release.set()
            events = [e async for e in stream]
        [result] = [e for e in events if isinstance(e, CompactionFinished)]
        assert result.reason == "completed"
        assert events[-1] == TurnFinished("cancelled" if cancel else "completed", turn_id=3, step=2)
        rejection = dict(result_pairs(protocol, transport.requests[-1]))["blocked"]
        saved = Path(rejection["details"]["result_path"])
        assert (agent.session.path / "results.jsonl").exists() == (not cancel)
        await complete_turn(agent, "Next task.")
    _, _, _, summary, resumed, following = transport.requests
    assert task.encode() not in summary.content and not result_pairs(protocol, summary)
    assert b"Plan Mode is active" not in summary.content and not (tmp_path / "notes").exists()
    assert b"results.jsonl" not in resumed.content
    assert budgets(json.loads(resumed.content))[-1][0] == result.after_tokens
    assert resumed.content.count(task.encode()) == resumed.content.count(b"Plan Mode is active") == 1
    assert b"tool-signature" not in resumed.content and b"opaque-offline-data" not in resumed.content
    assert dict(result_pairs(protocol, resumed))["blocked"]["error_code"] == "plan_mode_denied"
    assert (task.encode() in following.content) != cancel
    assert (b"Need clarification." in following.content) != cancel
    assert result_pairs(protocol, following) == ([] if cancel else result_pairs(protocol, resumed))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_queued_compaction_runs_after_plan_delivery_without_another_decision(protocol: str) -> None:
    delivery = ControlledSSE(plan_events(protocol), gate_after=0)
    summary = ControlledSSE(reply_events(protocol, text=RESPONSE), gate_after=2)
    transport = RecordingTransport([text_response(protocol, OLD_REPLY), delivery, summary])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        agent.switch_mode("plan")
        await complete_turn(agent, "Explore the project.")
        async with aclosing(agent.stream_reply("Propose the change.")) as stream:
            await delivery.blocked.wait()
            assert agent.queue_compaction("Keep the project findings.")
            delivery.release.set()
            async for event in stream:
                if isinstance(event, PlanCompleted):
                    assert stream.done and event.text == PLAN
                    break
            else:
                pytest.fail("Missing Plan delivery.")
            assert await anext(stream) == TurnFinished("completed", turn_id=2, step=1)
            assert await anext(stream) == CompactionStarted()
            await summary.blocked.wait()
            assert agent.mode == "plan" and not agent.is_idle
            assert len(transport.requests) == 3 and b"Keep the project findings." in transport.requests[-1].content
            summary.release.set()
            assert [e.reason async for e in stream if isinstance(e, CompactionFinished)] == ["completed"]
        assert agent.is_idle and agent.pending_plan == event


@pytest.mark.parametrize("protocol, limit", [("anthropic", False), ("openai", True)])
async def test_manual_request_runs_independently_after_the_last_decision(
    protocol: str, limit: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("Read it.")
    steps = EXPECTED_STEP_LIMIT if limit else 1
    final = (batch_events(protocol, (write_call("last", "saved", "Done."),)) if limit
             else reply_events(protocol, text="Finished."))
    last = ControlledSSE(final, gate_after=0)
    summary = ControlledSSE(reply_events(protocol, text=RESPONSE), gate_after=2)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY),
        *(tool_response(protocol, read_call(str(i), "notes")) for i in range(1, steps)),
        last, summary, text_response(protocol, "Next."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Earlier work.")

        async def submit() -> None:
            await last.blocked.wait()
            assert agent.queue_compaction("Remember the last decision")
            last.release.set()

        async with asyncio.timeout(30), aclosing(agent.stream_reply("Finish.")) as stream, asyncio.TaskGroup() as group:
            group.create_task(submit())
            events = []
            async for event in stream:
                events.append(event)
                if isinstance(event, TurnFinished):
                    assert stream.done
                if isinstance(event, CompactionStarted):
                    await summary.blocked.wait()
                    assert not agent.queue_compaction()
                    if limit:
                        summary.release.set()
                    else:
                        agent.cancel()
        assert len(transport.requests) == steps + 2
        assert b"Remember the last decision" in transport.requests[-1].content
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == list(range(1, steps + 1))
        assert len([e for e in events if isinstance(e, ReplyCompleted)]) == (0 if limit else 1)
        terminal, started, usage, result = events[-4:]
        assert terminal == TurnFinished("step_limit" if limit else "completed", turn_id=2, step=steps)
        assert started == CompactionStarted() and isinstance(usage, CompactionUsage) and usage.step is None
        assert isinstance(result, CompactionFinished) and result.reason == ("completed" if limit else "cancelled")
        await complete_turn(agent, "Continue.")
    following = transport.requests[-1]
    if limit:
        assert (tmp_path / "saved").read_text() == "Done."
        assert result_pairs(protocol, following)[-1][0] == "last"
    else:
        assert b"Finished." in following.content and OLD_REPLY.encode() in following.content


async def test_closing_a_finished_turn_does_not_cancel_the_separate_manual_request() -> None:
    summary = ControlledSSE(reply_events(text=RESPONSE), gate_after=2)
    transport = RecordingTransport([
        text_response("anthropic", OLD_REPLY), text_response("anthropic", "Finished."),
        summary, text_response("anthropic", "Next."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        await complete_turn(agent, "Before.")
        async with aclosing(agent.stream_reply("Finish.")) as stream:
            assert agent.queue_compaction()
            async for event in stream:
                if isinstance(event, TurnFinished):
                    break
        await summary.blocked.wait()
        assert not agent.is_idle and not summary.cancelled.is_set()
        summary.release.set()
        await agent.wait_idle()
        await complete_turn(agent, "Continue.")
    assert b"Primary Request and Intent" in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("during_summary", [False, True], ids=["full_queue", "streaming_summary"])
@pytest.mark.parametrize("close", [False, True], ids=["cancel", "close_consumer"])
async def test_cancellation_keeps_the_completed_batch_without_waiting_for_event_consumption(
    protocol: str, during_summary: bool, close: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    batch = ControlledSSE(batch_events(protocol, (
        write_call("saved", "notes", "Implemented."), read_call("missing", "absent"),
        write_call("skipped", "later", "Unexpected."),
    )), gate_after=0)
    burst = BurstSSE(protocol)
    summary = ControlledSSE(reply_events(protocol, text=RESPONSE), gate_after=3)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), batch, summary if during_summary else burst, text_response(protocol, "Next."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Review.")
        async with asyncio.timeout(5), aclosing(agent.stream_reply("Make the change.")) as stream:
            await batch.blocked.wait()
            if during_summary:
                assert agent.queue_compaction()
            batch.release.set()
            if during_summary:
                await summary.blocked.wait()
            else:
                async for prior in stream:
                    if isinstance(prior, ToolFinished) and prior.call_id == "skipped":
                        break
                await burst.overflow.wait()
                assert agent.queue_compaction()
            if close:
                await stream.aclose()
            else:
                agent.cancel()
                await agent.wait_idle()
            assert agent.is_idle and (summary if during_summary else burst).closed
            assert len(transport.requests) == 3
            events = [event async for event in stream]
            if close:
                assert not events
            else:
                assert events[-1] == TurnFinished("cancelled", turn_id=2, step=1 if during_summary else 2)
                assert [e.reason for e in events if isinstance(e, CompactionFinished)] == ["cancelled"]
        await complete_turn(agent, "Check the result.")
    assert (tmp_path / "notes").read_text() == "Implemented." and not (tmp_path / "later").exists()
    following = transport.requests[-1]
    assert [(key, r["status"]) for key, r in result_pairs(protocol, following)] == [
        ("saved", "success"), ("missing", "error"), ("skipped", "skipped"),
    ]
    assert OLD_REPLY.encode() in following.content and b"0,1,2," not in following.content
    assert b"private draft" not in following.content and b"Primary Request and Intent" not in following.content


async def test_cancellation_while_summary_usage_is_blocked_reports_the_committed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("replux.event_stream.EVENT_QUEUE_CAPACITY", 1)
    summary = ControlledSSE(reply_events(text=RESPONSE), gate_after=2)
    transport = RecordingTransport([
        text_response("anthropic", OLD_REPLY), tool_response("anthropic", write_call("save", "notes", "Done.")),
        summary, text_response("anthropic", "Next."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Before.")
        async with asyncio.timeout(5), aclosing(agent.stream_reply("Write.")) as stream:
            assert agent.queue_compaction()
            async for event in stream:
                if isinstance(event, ToolFinished):
                    break
            # CompactionStarted fills the queue. The summary can still finish and commit.
            await summary.blocked.wait()
            before = agent.context_budget().input_tokens
            summary.release.set()
            while agent.context_budget().input_tokens >= before:
                await asyncio.sleep(0)
            agent.cancel()
            await agent.wait_idle()
            remaining = [e async for e in stream]
            assert [type(e) for e in remaining] == [
                CompactionStarted, CompactionUsage, CompactionFinished, TurnFinished,
            ]
            assert isinstance(remaining[2], CompactionFinished) and remaining[2].reason == "completed"
            assert remaining[-1] == TurnFinished("cancelled", turn_id=2, step=1)
        await complete_turn(agent, "Continue.")
    assert b"Primary Request and Intent" in transport.requests[-1].content
