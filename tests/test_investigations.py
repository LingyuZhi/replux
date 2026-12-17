"""Read-only investigations through Agent.stream_reply and native provider requests."""

import asyncio
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import (
    AgentFailed, PermissionRequested, StepCacheUsage, TextDelta, ToolFinished, TurnFinished, UserInputRequested,
)
from replux.tools.request_user_input import Answer
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_load_skill_ui import assert_tool_pairs, skill_call
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_skills_ui import install
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call


FACT = call("inspect", "investigate", question="Which export format does the project use?")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_investigation_reads_in_a_fresh_context_within_the_parent_allowlist(protocol: str) -> None:
    Path("AGENTS.md").write_text("Check formats in defaults.txt.")
    Path("defaults.txt").write_text("export=csv")
    install(Path(".replux/skills/limited.md"),
            "name: limited\ndescription: Inspect defaults.\nallowedTools: [investigate, read_file, run_command]",
            "Parent procedure.")
    transport = RecordingTransport([
        tool_response(protocol, skill_call("narrow", "limited")),
        tool_response(protocol, FACT),
        tool_response(protocol, read_call("read", "defaults.txt")),
        text_response(protocol, "WAIT"),
        tool_response(protocol, command_call("command", "cat defaults.txt")),
        tool_response(protocol, call("hidden", "find_files", pattern="*")),
        tool_response(protocol, write_call("write", "out", "no")),
        tool_response(protocol, command_call("test", "pytest -q")),
        tool_response(protocol, call("pretend", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "Confirmed CSV in defaults.txt."),
        text_response(protocol, "Use CSV."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        events = await complete_turn(agent, "Private interview details.")
    assert events[-1] == TurnFinished("completed", turn_id=1, step=11)
    _, parent, first, waiting, *later, follow_up = transport.requests
    assert {tool["name"] for tool in json.loads(waiting.content)["tools"]} == {"request_user_input"}
    child = [first, *later]
    assert b"Parent procedure." in parent.content
    for request in child:
        assert {tool["name"] for tool in json.loads(request.content)["tools"]} == {"read_file", "run_command"}
        assert b"Which export format" in request.content and b"Check formats in defaults.txt." in request.content
        assert b"Private interview details." not in request.content and b"Parent procedure." not in request.content
    results = dict(result_pairs(protocol, child[-1]))
    assert all("export=csv" in results[key]["output"] for key in ("read", "command"))
    assert all(results[key]["status"] == "error" for key in ("hidden", "write", "test", "pretend"))
    assert not Path("out").exists()
    [report] = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "inspect"]
    assert "Confirmed CSV in defaults.txt." in report.output and "read_file" in report.output
    assert "Confirmed CSV in defaults.txt." in dict(result_pairs(protocol, follow_up))["inspect"]["output"]
    assert b"export=csv" not in follow_up.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("first", ["answer", "evidence"])
async def test_only_independent_questions_run_before_the_evidence_arrives(protocol: str, first: str) -> None:
    evidence = ControlledSSE(reply_events(protocol, text="CSV is the default."), gate_after=0)
    ask = call("format", "request_user_input", questions=[FORMAT])
    transport = RecordingTransport([
        tool_response(protocol, FACT),
        evidence,
        tool_response(protocol, ask),
        text_response(protocol, "Convert CSV to JSON."),
        text_response(protocol, "Follow-up."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        stream = agent.stream_reply("Plan an export.")
        events = []
        question = None
        async for event in stream:
            events.append(event)
            if isinstance(event, UserInputRequested):
                question = event.request
                assert any(isinstance(e, TextDelta) and e.step == event.step and e.text for e in events)
                assert evidence.blocked.is_set() and not evidence.closed
                if first == "answer":
                    question.submit([Answer("JSON")])
                else:
                    evidence.release.set()
            elif isinstance(event, ToolFinished) and event.call_id == "inspect":
                assert "CSV is the default." in event.result.output and question is not None
                if first == "evidence":
                    assert len(transport.requests) == 3
                    question.submit([Answer("JSON")])
            elif isinstance(event, ToolFinished) and event.call_id == "format" and first == "answer":
                assert not evidence.closed and len(transport.requests) == 3
                evidence.release.set()
        assert events[-1] == TurnFinished("completed", turn_id=1, step=4)
        assert sorted(e.step for e in events if isinstance(e, StepCacheUsage) and e.step) == [1, 2, 3, 4]
        [turn] = agent.switch_session(agent.session.meta.id)
        assert turn.committed and not turn.damaged
        await complete_turn(agent, "Which formats?")
    _, _, asking, decision, restored = transport.requests
    assert_tool_pairs(protocol, asking, [])
    assert b"Which export format" in asking.content and b"CSV is the default." not in asking.content
    assert {t["name"] for t in json.loads(asking.content)["tools"]} == {"request_user_input"}
    for request in (decision, restored):
        assert_tool_pairs(protocol, request, ["inspect", "format"])
        results = dict(result_pairs(protocol, request))
        assert "CSV is the default." in results["inspect"]["output"]
        assert results["format"]["details"]["data"]["answers"][0]["answer"] == "JSON"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_parent_cannot_dispatch_an_unlisted_investigation(protocol: str) -> None:
    install(Path(".replux/skills/limited.md"), "name: limited\ndescription: Read.\nallowedTools: [read_file]")
    transport = RecordingTransport([
        tool_response(protocol, skill_call("narrow", "limited")), tool_response(protocol, FACT),
        text_response(protocol, "No delegation."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        agent.switch_mode("plan")
        events = await complete_turn(agent, "Delegate this question.")
    initial, restricted, after = transport.requests
    assert "investigate" in {tool["name"] for tool in json.loads(initial.content)["tools"]}
    assert "investigate" not in {tool["name"] for tool in json.loads(restricted.content)["tools"]}
    assert dict(result_pairs(protocol, after))["inspect"]["status"] == "error"
    assert events[-1] == TurnFinished("completed", turn_id=1, step=3)


SECOND_FACT = call("second", "investigate", question="Which delimiter is supported?")


@pytest.mark.parametrize("ending", ["reply", "exhausted"])
async def test_two_investigations_and_an_open_question_share_the_last_steps(ending: str) -> None:
    protocol = "anthropic"
    Path("defaults.txt").write_text("csv")
    replies = [
        ControlledSSE(
            reply_events(text="CSV.") if ending == "reply" else batch_events(protocol, (read_call(key, "defaults.txt"),)),
            gate_after=0,
        )
        for key in ("one", "two")
    ]
    transport = RecordingTransport([
        *(tool_response(protocol, call(f"bad-{i}", "unknown")) for i in range(55)),
        tool_response(protocol, FACT, SECOND_FACT), *replies,
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "Last decision."),
        text_response(protocol, "Next Turn."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(10):
        events = []
        async for event in agent.stream_reply("Check both defaults."):
            events.append(event)
            if isinstance(event, UserInputRequested):
                assert all(reply.blocked.is_set() for reply in replies) and len(transport.requests) == 59
                event.request.submit([Answer("JSON")])
                for reply in replies:
                    reply.release.set()
        assert len(transport.requests) == 60
        assert sorted(e.step for e in events if isinstance(e, StepCacheUsage) and e.step) == list(range(1, 61))
        assert events[-1] == TurnFinished("completed" if ending == "reply" else "step_limit", turn_id=1, step=60)
        [turn] = agent.switch_session(agent.session.meta.id)
        assert not turn.damaged and turn.committed
        await complete_turn(agent, "What did we learn?")
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["ask"]["details"]["data"]["answers"][0]["answer"] == "JSON"
    reports = [results[k] for k in ("inspect", "second")]
    if ending == "exhausted":
        assert {r["status"] for r in reports} == {"error", "success"}
        assert all("read_file" in r["output"] for r in reports)
        assert any(r.get("error_code") == "step_limit" for r in reports)
    else:
        assert all("CSV." in r["output"] for r in reports)


@pytest.mark.parametrize("end", ["cancel", "consumer", "agent"])
async def test_interrupt_joins_all_investigations_and_keeps_finished_reads(end: str) -> None:
    protocol = "openai"
    Path("defaults.txt").write_text("secret raw content")
    streams = [ControlledSSE(reply_events(protocol, text="Unfinished."), gate_after=0) for _ in range(2)]
    transport = RecordingTransport([
        tool_response(protocol, FACT, SECOND_FACT),
        tool_response(protocol, read_call("read", "defaults.txt")), streams[0],
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        streams[1], text_response(protocol, "Next Turn."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(6):
        stream = agent.stream_reply("Check both facts.")
        async for event in stream:
            if isinstance(event, UserInputRequested):
                break
        for blocked in streams:
            await blocked.blocked.wait()
            blocked.release_close.clear()
        if end == "cancel":
            agent.cancel()
            closing = asyncio.create_task(agent.wait_idle())
        else:
            closing = asyncio.create_task(stream.aclose() if end == "consumer" else agent.aclose())
        for blocked in streams:
            await blocked.closing.wait()
        assert not closing.done()
        for blocked in streams:
            blocked.release_close.set()
        await closing
        assert all(blocked.closed and blocked.cancelled.is_set() for blocked in streams)
        assert stream.done and len(transport.requests) == 5
        if end == "cancel":
            rest = [e async for e in stream]
            assert rest[-1] == TurnFinished("cancelled", turn_id=1, step=5)
        [turn] = agent.session.read_turns()
        assert not turn.damaged and turn.reason == "cancelled" and turn.committed
        if end != "agent":
            await complete_turn(agent, "What stopped?")
            after = transport.requests[-1]
            results = dict(result_pairs(protocol, after))
            assert {key: r["status"] for key, r in results.items()} == {
                "inspect": "cancelled", "second": "cancelled", "ask": "cancelled",
            }
            assert "defaults.txt" in results["inspect"]["output"] and b"secret raw content" not in after.content


async def test_long_interview_answer_is_bounded_for_the_model_and_kept_in_the_session() -> None:
    note = "As discussed in the meeting.\n" * 1200
    transport = RecordingTransport([
        tool_response("anthropic", FACT), text_response("anthropic", "Use CSV."),
        tool_response("anthropic", call("ask", "request_user_input", questions=[FORMAT])),
        text_response("anthropic", "Understood."), text_response("anthropic", "Next."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        async for event in agent.stream_reply("Check defaults and ask me about exports."):
            if isinstance(event, UserInputRequested):
                event.request.submit([Answer("JSON", note)])
        [turn] = agent.switch_session(agent.session.meta.id)
        assert turn.committed and not turn.damaged
        await complete_turn(agent, "Continue.")
    for request in transport.requests[-2:]:
        answer = dict(result_pairs("anthropic", request))["ask"]
        assert "omitted" in answer["details"]
        saved = Path(answer["details"]["result_path"]).read_text()
        assert json.dumps(note) in saved


async def test_investigation_cannot_share_the_question_batch_or_approve_an_operation() -> None:
    ask = call("ask", "request_user_input", questions=[FORMAT])
    transport = RecordingTransport([
        tool_response("anthropic", FACT, ask),
        tool_response("anthropic", FACT), text_response("anthropic", "TSV."),
        tool_response("anthropic", write_call("illegal", "out", "not allowed")),
        text_response("anthropic", "Waiting for the user."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Check the default and ask about exports.")
    rejected = dict(result_pairs("anthropic", transport.requests[1]))
    assert [r["error_code"] for r in rejected.values()] == ["exclusive_tool_batch", "exclusive_tool_batch"]
    assert "investigate first" in rejected["ask"]["output"]
    assert dict(result_pairs("anthropic", transport.requests[-1]))["illegal"]["status"] == "error"
    assert not Path("out").exists()


async def test_fork_waits_for_its_investigation_before_returning_to_the_parent() -> None:
    install(Path(".replux/skills/check.md"), "name: check\ndescription: Check export.\nmode: fork",
            "Inspect the importer.")
    Path("defaults.txt").write_text("internal details")
    gate = ControlledSSE(reply_events(text="Confirmed TSV."), gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("fork", "check")), tool_response("anthropic", FACT),
        tool_response("anthropic", read_call("read", "defaults.txt")), text_response("anthropic", "WAIT"),
        gate, text_response("anthropic", "Check complete."), text_response("anthropic", "Ready."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(6):
        stream = agent.stream_reply("Check the exporter.")
        await gate.blocked.wait()
        assert len(transport.requests) == 5
        gate.release.set()
        events = [e async for e in stream]
        assert events[-1] == TurnFinished("completed", turn_id=1, step=7)
    child, parent = transport.requests[-2:]
    assert b"Inspect the importer." in child.content and b"Confirmed TSV." in child.content
    assert b"Inspect the importer." not in parent.content and b"internal details" not in parent.content
    [(key, report)] = result_pairs("anthropic", parent)
    assert key == "fork" and "Check complete." in report["output"]
    assert "Confirmed TSV." in report["output"] and "defaults.txt" in report["output"]


async def test_rechecking_a_queued_investigation_read_cannot_offer_persistent_permission() -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [read_file(parent), read_file(child)]\n")
    for name in ("parent", "child", "public"):
        Path(name).write_text(name)
    transport = RecordingTransport([
        tool_response("anthropic", read_call("parent", "parent"), FACT),
        tool_response("anthropic", read_call("child", "child"), read_call("public", "public")),
        text_response("anthropic", "WAIT"), text_response("anthropic", "Public information."),
        text_response("anthropic", "Finished."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        parent = None
        child = None
        async for event in agent.stream_reply("Check both."):
            if isinstance(event, PermissionRequested):
                if event.call_id == "parent":
                    parent = event
                else:
                    child = event
                    agent.resolve_permission(event.request_id, "deny")
            if isinstance(event, ToolFinished) and event.call_id == "public":
                # The sibling read is now waiting behind the parent approval.
                assert parent is not None
                agent.resolve_permission(parent.request_id, "allow_session")
        assert child and child.call_id == "child"
        assert child.allowed_decisions == ("allow_once", "deny") and child.suggested_rule is None
        assert not Path(".replux/permissions.local.yaml").exists()


async def test_checked_command_after_the_investigation_keeps_its_order_without_blocking_questions() -> None:
    Path("defaults").write_text("TSV")
    evidence = ControlledSSE(reply_events(text="TSV required."), gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", FACT, command_call("check", "cat defaults")), evidence,
        tool_response("anthropic", call("ask", "request_user_input", questions=[FORMAT])),
        text_response("anthropic", "Ready."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        agent.switch_mode("plan")
        order = []
        async for event in agent.stream_reply("Check export formats and ask about display preferences."):
            if isinstance(event, UserInputRequested):
                assert evidence.blocked.is_set() and not evidence.closed
                event.request.submit([Answer("JSON")])
            if isinstance(event, ToolFinished):
                order.append(event.call_id)
                if event.call_id == "ask":
                    evidence.release.set()
        assert order == ["ask", "inspect", "check"]
    assert_tool_pairs("anthropic", transport.requests[-1], ["inspect", "check", "ask"])


async def test_interview_failure_keeps_its_step_when_the_investigation_continues() -> None:
    Path("notes").write_text("TSV")
    transport = RecordingTransport([
        tool_response("anthropic", FACT), tool_response("anthropic", read_call("read", "notes")),
        ControlledSSE(reply_events()[:-1]), text_response("anthropic", "TSV required."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        events = [e async for e in agent.stream_reply("Check formats.")]
        assert [e.step for e in events if isinstance(e, AgentFailed)] == [3]
        assert events[-1] == TurnFinished("failed", turn_id=1, step=4)
        [turn] = agent.session.read_turns()
        assert turn.committed and not turn.damaged
