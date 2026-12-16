"""Sequential Skill calls, shared Step budget and cancellation through Agent.stream_reply."""

import asyncio
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import (
    CompactionFinished, CompactionUsage, PermissionRequested, PlanCompleted, ReplyCompleted, StepCacheUsage, ToolFinished, ToolStarted,
    TurnFinished, TurnReason,
)
from replux.skills import ActivateSkill
from tests.support import EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_load_skill_ui import skill_call
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_results import LOOKUP, result_config
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import PLAN, plan_response
from tests.test_run_command import command_call, process_state, wait_for_text
from tests.test_skill_packages_ui import install_script, tool_entry
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call


def fork_skill(name: str = "inspect") -> None:
    install(Path(f".replux/skills/{name}.md"),
            f"name: {name}\ndescription: Inspect files.\nmode: fork", f"Procedure for {name}.")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_load_batch_waits_for_each_fork_and_rejects_cycles_in_the_current_chain(protocol: str) -> None:
    fork_skill()
    fork_skill("nested")
    install(Path(".replux/skills/narrow.md"), "name: narrow\ndescription: Read only.\nallowedTools: [read_file]",
            "Outer instructions.")
    install(Path(".replux/skills/tips.md"), "name: tips\ndescription: Advice.\nscope: session", "Local advice.")
    transport = RecordingTransport([
        tool_response(protocol, skill_call("limit", "narrow"), skill_call("first", "inspect"),
                      skill_call("again", "inspect")),
        tool_response(protocol, skill_call("advice", "tips"), skill_call("inner", "nested")),
        tool_response(protocol, skill_call("cycle", "inspect"), skill_call("later", "tips")),
        tool_response(protocol, write_call("bypass", "notes", "no")),
        text_response(protocol, "Nested conclusion."),
        text_response(protocol, "First conclusion."),
        text_response(protocol, "Second conclusion."),
        text_response(protocol, "Report."), text_response(protocol, "Next."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        events = await complete_turn(agent, "Inspect the workspace.")
        assert not agent.active_skills
        await complete_turn(agent, "Continue.")
    assert not Path("notes").exists()
    assert [e.step for e in events if isinstance(e, StepCacheUsage)] == list(range(1, 9))
    assert events[-1] == TurnFinished("completed", turn_id=1, step=8)
    assert [(e.call_id, e.step) for e in events if isinstance(e, ToolStarted)] == [
        ("limit", 1), ("first", 1), ("advice", 2), ("inner", 2), ("cycle", 3), ("again", 1),
    ]
    assert [(e.call_id, e.step) for e in events if isinstance(e, ToolFinished)] == [
        ("limit", 1), ("advice", 2), ("cycle", 3), ("later", 3), ("bypass", 4),
        ("inner", 2), ("first", 1), ("again", 1),
    ]
    _, first, inner, refused, checked, resumed, again, parent, after = transport.requests
    for request in (first, inner, refused, checked, resumed, again, parent):
        assert {t["name"] for t in json.loads(request.content)["tools"]} == {
            "load_skill", "compact_context", "request_user_input", "read_file",
        }
    assert b"Outer instructions." in parent.content and b"Outer instructions." not in first.content
    assert b"Local advice." in resumed.content and b"Nested conclusion." in resumed.content
    assert b"Procedure for nested." not in resumed.content
    assert b"Procedure for inspect." not in inner.content and b"Local advice." not in inner.content
    cycle, later = result_pairs(protocol, refused)
    assert cycle[1]["error_code"] == "recursive_fork" and "inspect" in cycle[1]["output"]
    assert later[1]["status"] == "skipped"
    assert dict(result_pairs(protocol, checked))["bypass"]["status"] == "error"
    assert b"First conclusion." not in again.content and b"Local advice." not in again.content
    for request in (parent, after):
        assert b"First conclusion." in request.content and b"Second conclusion." in request.content
        assert b"Local advice." not in request.content and b"Procedure for inspect." not in request.content
    assert b"Outer instructions." not in after.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("stop", ["cancel", "consumer", "agent", "manual"])
async def test_interrupt_after_write_waits_for_network_cleanup_and_retains_known_results(
    protocol: str, stop: str,
) -> None:
    fork_skill()
    pending = ControlledSSE(reply_events(protocol, text="Unfinished."), gate_after=0)
    pending.release_close.clear()
    manual = stop == "manual"
    transport = RecordingTransport([
        *([] if manual else [tool_response(protocol, skill_call("start", "inspect"), skill_call("skip", "inspect"))]),
        tool_response(protocol, write_call("saved", "notes", "kept")), pending,
        text_response(protocol, "Follow-up."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        entry = agent.resolve_skill("inspect")
        assert entry is not None
        command = ActivateSkill(entry, "") if manual else None
        stream = agent.stream_reply("/inspect" if manual else "Inspect.", skill=command)
        async with asyncio.timeout(5):
            try:
                await pending.blocked.wait()
                assert Path("notes").read_text() == "kept"
                if stop == "agent":
                    closing = asyncio.create_task(agent.aclose())
                elif stop == "consumer":
                    closing = asyncio.create_task(stream.aclose())
                else:
                    agent.cancel()
                    closing = asyncio.create_task(agent.wait_idle())
                await pending.closing.wait()
                assert not closing.done() and not transport.closed
            finally:
                pending.release_close.set()
            await closing
        assert pending.closed and stream.done and len(transport.requests) == (2 if manual else 3)
        if stop in {"cancel", "manual"}:
            events = [e async for e in stream]
            assert [e.reason for e in events if isinstance(e, TurnFinished)] == ["cancelled"]
            assert not any(isinstance(e, ReplyCompleted) for e in events)
            finished = [(e.call_id, e.result.status) for e in events if isinstance(e, ToolFinished)]
            assert finished == ([("saved", "success")] if manual else [
                ("saved", "success"), ("start", "cancelled"), ("skip", "skipped"),
            ])
        [turn] = agent.session.read_turns()
        assert turn.committed and turn.reason == "cancelled" and not turn.damaged
        if not manual:
            assert "Wrote 4 bytes" in turn.steps[0].results["start"].result.output
        if stop == "agent":
            assert transport.closed
        else:
            agent.switch_session(agent.session.meta.id)
            await complete_turn(agent, "What changed?")
            after = transport.requests[-1].content
            assert b"Wrote 4 bytes" in after and b"Unfinished." not in after and b"Procedure for inspect." not in after


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancel_fork_joins_script_before_finishing_and_removes_its_private_tools(protocol: str) -> None:
    package = Path(".agents/skills/inspect")
    install(package / "SKILL.md", "name: inspect\ndescription: Inspect files.\nmode: fork", "Use the helper.")
    script = package / "watch.sh"
    script.write_text('#!/bin/sh\necho "$$" > started\nexec sleep 30\n')
    script.chmod(0o755)
    (package / "tool.json").write_text(json.dumps([tool_entry("private_watch", "watch.sh")]))
    transport = RecordingTransport([
        tool_response(protocol, skill_call("fork", "inspect")),
        tool_response(protocol, call("watch", "private_watch"), write_call("later", "unexpected", "no")),
        text_response(protocol, "Follow-up."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        async with asyncio.timeout(6):
            stream = agent.stream_reply("Observe.")
            pid = int(await wait_for_text(Path("started")))
            agent.cancel()
            events = [e async for e in stream]
        assert process_state(pid) == "dead" and not Path("unexpected").exists()
        assert events[-1] == TurnFinished("cancelled", turn_id=1, step=2)
        assert [(e.call_id, e.result.status) for e in events if isinstance(e, ToolFinished)] == [
            ("watch", "cancelled"), ("later", "skipped"), ("fork", "cancelled"),
        ]
        await complete_turn(agent, "What happened?")
    parent, child, after = transport.requests
    assert b"private_watch" not in parent.content and b"private_watch" in child.content
    assert b"private_watch" not in after.content and b"Use the helper." not in after.content
    [(key, result)] = result_pairs(protocol, after)
    assert key == "fork" and "process group was stopped" in result["output"] and "skipped" in result["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["reply", "plan", "limit"])
async def test_shared_last_step_counts_decisions_but_not_child_summary_or_classifier(
    protocol: str, ending: str,
) -> None:
    fork_skill()
    Path("notes").write_text(OLD_REPLY)
    compact = call("compact", "compact_context", focus="Preserve the findings.")
    proposal = ending == "plan"
    transport = RecordingTransport([
        tool_response(protocol, skill_call("inspect", "inspect")),
        tool_response(protocol, read_call("old", "notes")),
        tool_response(protocol, compact),
        text_response(protocol, RESPONSE),
        *([] if proposal else [
            tool_response(protocol, command_call("print", "printf receipt")),
            text_response(protocol, '{"decision":"allow","reason":"Prints the requested receipt."}'),
        ]),
        text_response(protocol, "Child conclusion."),
        *(tool_response(protocol, call(f"unknown-{i}", "unknown")) for i in range(EXPECTED_STEP_LIMIT - 6)),
        *([tool_response(protocol, skill_call("last", "inspect")), plan_response(protocol)] if proposal else [
            text_response(protocol, "Main conclusion.") if ending == "reply" else tool_response(protocol, compact),
        ]),
        text_response(protocol, "Next."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="auto") as agent:
        if proposal:
            agent.switch_mode("plan")
        async with asyncio.timeout(10):
            events = [e async for e in agent.stream_reply("Inspect and print a receipt.")]
        reason: TurnReason = "step_limit" if ending == "limit" else "completed"
        assert events[-1] == TurnFinished(reason, turn_id=1, step=EXPECTED_STEP_LIMIT)
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == list(range(1, 61))
        assert [e.step for e in events if isinstance(e, CompactionUsage)] == [3]
        assert [e.reason for e in events if isinstance(e, CompactionFinished)] == ["completed"]
        assert len(transport.requests) == EXPECTED_STEP_LIMIT + (1 if proposal else 2)
        assert [e.text for e in events if isinstance(e, ReplyCompleted)] == (
            ["Main conclusion."] if ending == "reply" else []
        )
        if proposal:
            assert agent.pending_plan and agent.pending_plan.text == PLAN
            assert [e.step for e in events if isinstance(e, PlanCompleted)] == [60]
            tools = {t["name"] for t in json.loads(transport.requests[-1].content)["tools"]}
            assert "write_file" not in tools and "request_plan_approval" in tools
            assert b"Plan Mode is active" in transport.requests[-1].content
        else:
            assert b"Inspect and print a receipt." in transport.requests[5].content
            assert b"Procedure for inspect." not in transport.requests[5].content
        [turn] = agent.switch_session(agent.session.meta.id)
        assert not turn.damaged and turn.reason == reason
        assert turn.plan.text == (PLAN if proposal else None)
        await complete_turn(agent, "Continue.")
    assert b"Procedure for inspect." in transport.requests[4].content
    assert b"Primary Request and Intent" in transport.requests[4].content
    following = transport.requests[-1]
    assert b"Primary Request and Intent" not in following.content and b"Child conclusion." in following.content
    assert b"Procedure for inspect." not in following.content
    if proposal:
        assert dict(result_pairs(protocol, following))["proposal"]["status"] == "success"
    elif ending == "limit":
        assert dict(result_pairs(protocol, following))["compact"]["status"] == "success"


async def test_manual_fork_at_the_limit_retains_the_last_tool_outcome_without_requesting_a_summary() -> None:
    fork_skill()
    install(Path(".replux/skills/helper.md"), "name: helper\ndescription: Get advice.", "Internal procedure.")
    transport = RecordingTransport([
        *(tool_response("anthropic", skill_call("select", "helper")) for _ in range(EXPECTED_STEP_LIMIT - 1)),
        tool_response("anthropic", call("compact", "compact_context", focus="Internal focus.")),
        text_response("anthropic", "Follow-up."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        entry = agent.resolve_skill("inspect")
        assert entry is not None
        events = [e async for e in agent.stream_reply("/inspect", skill=ActivateSkill(entry, ""))]
        assert events[-1] == TurnFinished("step_limit", turn_id=1, step=60)
        assert len(transport.requests) == EXPECTED_STEP_LIMIT
        [turn] = agent.switch_session(agent.session.meta.id)
        assert not turn.damaged and turn.reason == "step_limit" and turn.committed
        await complete_turn(agent, "Continue.")
    after = transport.requests[-1].content
    assert b"compact_context" in after and b"step_limit" in after and b"/inspect" in after
    assert b"Internal focus." not in after and b"Internal procedure." not in after


async def test_manual_fork_cancelled_before_first_approval_keeps_the_transcript_only() -> None:
    fork_skill()
    transport = RecordingTransport([
        tool_response("anthropic", write_call("save", "notes", "unused")), text_response("anthropic", "Next."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="default") as agent:
        entry = agent.resolve_skill("inspect")
        assert entry is not None
        events = []
        async with asyncio.timeout(5):
            async for event in agent.stream_reply("/inspect", skill=ActivateSkill(entry, "")):
                events.append(event)
                if isinstance(event, PermissionRequested):
                    agent.cancel()
        assert [e.result.status for e in events if isinstance(e, ToolFinished)] == ["skipped"]
        assert not Path("notes").exists()
        [turn] = agent.switch_session(agent.session.meta.id)
        assert turn.reason == "cancelled" and not turn.committed and not turn.damaged
        await complete_turn(agent, "Continue.")
    assert b"/inspect" not in transport.requests[-1].content


async def test_cancelling_a_full_queue_keeps_a_delegated_write_even_when_final_usage_is_blocked() -> None:
    fork_skill()
    closed = asyncio.Event()

    class FinalReply(ControlledSSE):
        async def aclose(self) -> None:
            await super().aclose()
            closing = asyncio.current_task()
            assert closing is not None
            closing.add_done_callback(lambda _: closed.set())

    reply = FinalReply(reply_events(text="Work complete."))
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("start", "inspect")),
        # Fill the 256-event queue after the parent ToolStarted with usage, 127 pairs and one rejection.
        tool_response("anthropic", write_call("saved", "kept", "data"),
                      *(read_call(str(i), "kept") for i in range(126)), call("bad", "unknown")),
        reply, text_response("anthropic", "Follow-up."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        async with asyncio.timeout(5):
            stream = agent.stream_reply("Write and check.")
            async for event in stream:
                if isinstance(event, ToolStarted) and event.call_id == "start":
                    break
            await closed.wait()
            agent.cancel()
            await agent.wait_idle()
            events = [e async for e in stream]
        assert events[-1] == TurnFinished("cancelled", turn_id=1, step=3)
        assert Path("kept").read_text() == "data"
        [result] = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "start"]
        assert "Wrote 4 bytes" in result.output and "Work complete." in result.output
        await complete_turn(agent, "What changed?")
    assert b"Wrote 4 bytes" in transport.requests[-1].content


@pytest.mark.parametrize("nested", [False, True])
async def test_child_cannot_replace_an_ancestor_script_with_another_of_the_same_name(nested: bool) -> None:
    fork_skill("middle")
    for name in ("first", "second"):
        package = Path(".agents/skills") / name
        mode = "fork" if name == "second" and not nested else "inline"
        install(package / "SKILL.md", f"name: {name}\ndescription: Select {name}.\nmode: {mode}\nallowedTools: [shared]")
        install_script(package / "run.py", f"print('{name}')\n")
        (package / "tool.json").write_text(json.dumps([tool_entry("shared", "run.py", description=f"Run {name}.")]))
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("parent", "first")),
        tool_response("anthropic", call("approved", "shared")),
        *([tool_response("anthropic", skill_call("fork", "middle"))] if nested else []),
        tool_response("anthropic", skill_call("conflict", "second")),
        text_response("anthropic", "Declined."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="default") as agent:
        events = await complete_turn(agent, "Use the first script.", approved="allow_session")
    [conflict] = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "conflict"]
    assert conflict.status == "error" and "shared" in conflict.output and "first" in conflict.output
    assert all(b"Run second." not in r.content for r in transport.requests)
    assert b"Run first." in transport.requests[-1].content


async def test_failed_fork_returns_completed_mcp_operation_and_skips_later_loads(tmp_path: Path) -> None:
    fork_skill()
    config = result_config(tmp_path, "openai", ticket={"content": [], "structuredContent": {"id": "task-456"}})
    transport = RecordingTransport([
        tool_response("openai", skill_call("start", "inspect"), skill_call("later", "inspect")),
        tool_response("openai", load("select", "docs/lookup")),
        tool_response("openai", call("create", LOOKUP, key="ticket")),
        ControlledSSE(reply_events("openai", text="Unfinished.")[:-1]),
        text_response("openai", "Check the ticket."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Check this task.", create="allow_once")
    (_, result), (_, later) = result_pairs("openai", transport.requests[-1])
    assert result["error_code"] == "fork_failed" and "incomplete" in result["output"].lower()
    assert "task-456" in result["output"] and "Unfinished." not in result["output"]
    assert later["status"] == "skipped"
