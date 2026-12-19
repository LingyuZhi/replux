"""Read-only investigations through Agent.stream_reply and native provider requests."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import (
    AgentFailed, CompactionFinished, CompactionStarted, CompactionUsage, PermissionRequested, PlanCompleted,
    ReplyCompleted, StepCacheUsage, TextDelta, ToolFinished, ToolStarted, TurnFinished, UserInputRequested,
)
from replux.tools.request_user_input import Answer
from tests.support import EXPECTED_STEP_LIMIT, ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_load_skill_ui import assert_tool_pairs, skill_call
from tests.test_manual_compaction import OLD_REPLY, RESPONSE, SUMMARY
from tests.test_mcp_tool_calls import call
from tests.test_model_and_auto_compaction import decision_batch
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_skills_ui import install
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call


FACT = call("inspect", "agent", subagent_type="Explore", prompt="Which export format does the project use?")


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
    assert events[-1] == TurnFinished("completed", turn_id=1, step=4)
    _, parent, first, waiting, *later, follow_up = transport.requests
    assert {tool["name"] for tool in json.loads(waiting.content)["tools"]} == {"request_user_input"}
    child = [first, *later]
    assert b"Parent procedure." in parent.content
    for request in child:
        assert {tool["name"] for tool in json.loads(request.content)["tools"]} == {
            "read_file", "run_command", "compact_context",
        }
        assert b"Which export format" in request.content and b"Check formats in defaults.txt." in request.content
        assert b"Private interview details." not in request.content and b"Parent procedure." not in request.content
    results = dict(result_pairs(protocol, child[-1]))
    assert all("export=csv" in results[key]["output"] for key in ("read", "command"))
    assert all(results[key]["status"] == "error" for key in ("hidden", "write", "test", "pretend"))
    assert not Path("out").exists()
    [report] = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "inspect"]
    assert "Confirmed CSV in defaults.txt." in report.output and "read_file" not in report.output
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
        assert events[-1] == TurnFinished("completed", turn_id=1, step=3)
        assert sorted(e.step for e in events if isinstance(e, StepCacheUsage) and e.step) == [1, 2, 3]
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
    assert "agent" in {tool["name"] for tool in json.loads(initial.content)["tools"]}
    assert "agent" not in {tool["name"] for tool in json.loads(restricted.content)["tools"]}
    assert dict(result_pairs(protocol, after))["inspect"]["status"] == "error"
    assert events[-1] == TurnFinished("completed", turn_id=1, step=3)


SECOND_FACT = call("second", "agent", subagent_type="Explore", prompt="Which delimiter is supported?")


def _tool_response_with_text(protocol: str, text: str, *calls: tuple[str, str, tuple[str, ...]]) -> ControlledSSE:
    events = batch_events(protocol, calls)
    if protocol == "anthropic":
        events[1:1] = [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            {"type": "content_block_stop", "index": 0},
        ]
        for event in events[4:]:
            if "index" in event:
                event["index"] += 1
    else:
        item = {
            "id": "msg_draft", "type": "message", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        events[-1]["response"]["output"].insert(0, item)
        for event in events:
            if "output_index" in event:
                event["output_index"] += 1
        for number, event in enumerate(events):
            event["sequence_number"] = number
    return ControlledSSE(events)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_investigations_near_parent_step_limit_each_get_independent_budgets(protocol: str) -> None:
    Path("defaults.txt").write_text("raw-csv-secret")
    Path("delimiter.txt").write_text("comma")
    Path("notes.txt").write_text("utf8")
    parent_requests: list[bytes] = []
    first_requests: list[bytes] = []
    second_requests: list[bytes] = []
    interview_requests: list[bytes] = []

    def respond(request: object) -> ControlledSSE:
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        if b"Read-only investigations are running." in content:
            interview_requests.append(content)
            return tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT]))
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            step = len(first_requests) + 1
            first_requests.append(content)
            if step == 1:
                return _tool_response_with_text(protocol, "Intermediate draft.", read_call("miss", "missing.txt"))
            if step == 2:
                return tool_response(protocol, read_call("found", "defaults.txt"))
            if step < EXPECTED_STEP_LIMIT:
                return tool_response(protocol, read_call(f"check-{step}", "defaults.txt"))
            return text_response(protocol, "Confirmed CSV in defaults.txt.")
        if b"Which delimiter is supported?" in content and b"Read-only investigation." in content:
            step = len(second_requests) + 1
            second_requests.append(content)
            if step < EXPECTED_STEP_LIMIT:
                return tool_response(protocol, read_call(f"delim-{step}", "delimiter.txt"))
            return tool_response(protocol, read_call("final-delim", "delimiter.txt"), read_call("final-notes", "notes.txt"))
        step = len(parent_requests) + 1
        parent_requests.append(content)
        if step <= EXPECTED_STEP_LIMIT - 3:
            return tool_response(protocol, call(f"bad-{step}", "unknown"))
        if step == EXPECTED_STEP_LIMIT - 2:
            return tool_response(protocol, FACT, SECOND_FACT)
        if step == EXPECTED_STEP_LIMIT - 1:
            return text_response(protocol, "Use CSV.")
        return text_response(protocol, "Next Turn.")

    transport = RecordingTransport([respond] * (EXPECTED_STEP_LIMIT * 3 + 5))
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(30):
        events = []
        async for event in agent.stream_reply("Check both defaults."):
            events.append(event)
            if isinstance(event, UserInputRequested):
                event.request.submit([Answer("JSON")])
        assert len(first_requests) == EXPECTED_STEP_LIMIT
        assert len(second_requests) == EXPECTED_STEP_LIMIT
        assert len(interview_requests) == 1
        assert len(parent_requests) == EXPECTED_STEP_LIMIT - 1
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == list(range(1, EXPECTED_STEP_LIMIT + 1))
        assert events[-1] == TurnFinished("completed", turn_id=1, step=EXPECTED_STEP_LIMIT)
        [turn] = agent.switch_session(agent.session.meta.id)
        assert not turn.damaged and turn.committed
        await complete_turn(agent, "What did we learn?")
    first_pairs = dict(result_pairs(protocol, transport.requests[-1]))
    assert first_pairs["ask"]["details"]["data"]["answers"][0]["answer"] == "JSON"
    assert first_pairs["inspect"]["status"] == "success"
    assert "Confirmed CSV in defaults.txt." in first_pairs["inspect"]["output"]
    assert "Intermediate draft." not in first_pairs["inspect"]["output"]
    assert "raw-csv-secret" not in first_pairs["inspect"]["output"]
    assert first_pairs["second"]["status"] == "error"
    assert first_pairs["second"]["error_code"] == "step_limit"
    assert "delimiter.txt" in first_pairs["second"]["output"] and "notes.txt" in first_pairs["second"]["output"]
    assert "comma" not in first_pairs["second"]["output"] and "utf8" not in first_pairs["second"]["output"]
    assert_tool_pairs(protocol, transport.requests[-1], [
        *(f"bad-{i}" for i in range(1, EXPECTED_STEP_LIMIT - 2)), "inspect", "second", "ask",
    ])
    child_first_last = [r for r in transport.requests if r.content == first_requests[-1]][0]
    assert_tool_pairs(protocol, child_first_last, [
        "miss", "found", *(f"check-{i}" for i in range(3, EXPECTED_STEP_LIMIT)),
    ])
    assert dict(result_pairs(protocol, child_first_last))["miss"]["status"] == "error"
    assert "raw-csv-secret" in dict(result_pairs(protocol, child_first_last))["found"]["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_parent_at_step_limit_still_gives_investigations_independent_budgets(protocol: str) -> None:
    Path("defaults.txt").write_text("csv")
    first_steps = 0
    second_steps = 0
    parent_steps = 0

    def respond(request: object) -> ControlledSSE:
        nonlocal first_steps, second_steps, parent_steps
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        assert b"Read-only investigations are running." not in content
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            first_steps += 1
            return tool_response(protocol, read_call("f1", "defaults.txt")) if first_steps == 1 else text_response(protocol, "CSV.")
        if b"Which delimiter is supported?" in content and b"Read-only investigation." in content:
            second_steps += 1
            return tool_response(protocol, read_call("s1", "defaults.txt")) if second_steps == 1 else text_response(protocol, "Comma.")
        parent_steps += 1
        if parent_steps < EXPECTED_STEP_LIMIT:
            return tool_response(protocol, call(f"bad-{parent_steps}", "unknown"))
        if parent_steps == EXPECTED_STEP_LIMIT:
            return tool_response(protocol, FACT, SECOND_FACT)
        return text_response(protocol, "Summarized later.")

    transport = RecordingTransport([respond] * (EXPECTED_STEP_LIMIT + 10))
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(20):
        events = [e async for e in agent.stream_reply("Check both at the last step.")]
        assert events[-1] == TurnFinished("step_limit", turn_id=1, step=EXPECTED_STEP_LIMIT)
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == list(range(1, EXPECTED_STEP_LIMIT + 1))
        assert first_steps == 2 and second_steps == 2 and parent_steps == EXPECTED_STEP_LIMIT
        await complete_turn(agent, "What did the investigations find?")
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["inspect"]["status"] == "success" and "CSV." in results["inspect"]["output"]
    assert results["second"]["status"] == "success" and "Comma." in results["second"]["output"]
    assert_tool_pairs(protocol, transport.requests[-1], [
        *(f"bad-{i}" for i in range(1, EXPECTED_STEP_LIMIT)), "inspect", "second",
    ])


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("end", ["cancel", "consumer", "agent"])
async def test_interrupt_joins_all_investigations_and_keeps_finished_reads(protocol: str, end: str) -> None:
    Path("defaults.txt").write_text("secret raw content")
    gate_after = 2 if protocol == "anthropic" else 4
    streams = [
        ControlledSSE(reply_events(protocol, text="Unfinished partial reply."), gate_after=gate_after)
        for _ in range(2)
    ]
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
            assert rest[-1] == TurnFinished("cancelled", turn_id=1, step=2)
            assert not any(isinstance(e, ReplyCompleted) for e in rest)
        [turn] = agent.session.read_turns()
        assert not turn.damaged and turn.reason == "cancelled" and turn.committed
        if end != "agent":
            await complete_turn(agent, "What stopped?")
            after = transport.requests[-1]
            assert_tool_pairs(protocol, after, ["inspect", "second", "ask"])
            results = dict(result_pairs(protocol, after))
            assert {key: r["status"] for key, r in results.items()} == {
                "inspect": "cancelled", "second": "cancelled", "ask": "cancelled",
            }
            assert "defaults.txt" in results["inspect"]["output"] and b"secret raw content" not in after.content
            assert b"Unfinished" not in after.content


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
    assert "agent first" in rejected["ask"]["output"]
    assert dict(result_pairs("anthropic", transport.requests[-1]))["illegal"]["status"] == "error"
    assert not Path("out").exists()


async def test_fork_waits_for_its_investigation_before_returning_to_the_parent() -> None:
    install(Path(".replux/skills/check.md"), "name: check\ndescription: Check export.\nmode: fork",
            "Inspect the importer.")
    Path("defaults.txt").write_text("internal details")
    gate = ControlledSSE(reply_events(text="Confirmed TSV. Evidence: defaults.txt."), gate_after=0)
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
        assert events[-1] == TurnFinished("completed", turn_id=1, step=5)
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
    child_batch = ControlledSSE(batch_events("anthropic", (read_call("child", "child"), read_call("public", "public"))))
    transport = RecordingTransport([
        tool_response("anthropic", read_call("parent", "parent"), FACT),
        child_batch,
        text_response("anthropic", "WAIT"), text_response("anthropic", "Public information."),
        text_response("anthropic", "Finished."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        child = None
        async for event in agent.stream_reply("Check both."):
            if isinstance(event, PermissionRequested):
                if event.call_id == "parent":
                    await child_batch.closing.wait()
                    for _ in range(10):
                        await asyncio.sleep(0)
                    agent.resolve_permission(event.request_id, "allow_session")
                else:
                    child = event
                    agent.resolve_permission(event.request_id, "deny")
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
        assert [e.step for e in events if isinstance(e, AgentFailed)] == [2]
        assert events[-1] == TurnFinished("failed", turn_id=1, step=2)
        [turn] = agent.session.read_turns()
        assert turn.committed and not turn.damaged


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_subagent_auto_compacts_at_80_percent_without_changing_parent_or_sibling(protocol: str) -> None:
    for i in range(1, 5):
        Path(f"big{i}.txt").write_text(f"alpha-old-{i} " * 220)
    Path("recent.txt").write_text("beta-recent")
    Path("small1.txt").write_text("sibling-step1-marker")
    Path("small2.txt").write_text("sibling-step2-marker")
    first_compacted = asyncio.Event()
    sibling_gate = ControlledSSE(batch_events(protocol, (read_call("sib2", "small2.txt"),)), gate_after=0)
    first_decisions: list[bytes] = []
    first_summaries: list[bytes] = []
    sibling_decisions: list[bytes] = []
    parent_decisions: list[bytes] = []

    def respond(request: object) -> ControlledSSE:
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        if b"Read-only investigations are running." in content:
            return text_response(protocol, "WAIT")
        if b"Summarize the preceding conversation for the next Steps." in content:
            assert b"alpha-old-1" in content and b"Parent earlier history marker." not in content
            first_summaries.append(content)
            return text_response(protocol, RESPONSE)
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            step = len(first_decisions) + 1
            first_decisions.append(content)
            if step <= 4:
                return tool_response(protocol, read_call(f"r{step}", f"big{step}.txt"))
            if step == 5:
                return ControlledSSE(decision_batch(protocol, 13_000, read_call("r5", "recent.txt")))
            first_compacted.set()
            sibling_gate.release.set()
            return text_response(protocol, "Confirmed CSV.")
        if b"Which delimiter is supported?" in content and b"Read-only investigation." in content:
            step = len(sibling_decisions) + 1
            sibling_decisions.append(content)
            if step == 1:
                return tool_response(protocol, read_call("sib1", "small1.txt"))
            if step == 2:
                return sibling_gate
            return text_response(protocol, "Confirmed comma.")
        step = len(parent_decisions) + 1
        parent_decisions.append(content)
        if step == 1:
            return text_response(protocol, "Parent earlier reply marker.")
        if step == 2:
            return tool_response(protocol, FACT, SECOND_FACT)
        if step == 3:
            return text_response(protocol, "Parent final summary.")
        return text_response(protocol, "Parent follow-up.")

    config = replace(provider_config(protocol), context_window=16_000)
    transport = RecordingTransport([respond] * 25)
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(10):
        await complete_turn(agent, "Parent earlier history marker.")
        events = await complete_turn(agent, "Investigate both.")
        assert first_compacted.is_set()
        assert len(first_summaries) == 1
        assert not any(isinstance(e, (CompactionStarted, CompactionUsage, CompactionFinished)) for e in events)
        assert events[-1] == TurnFinished("completed", turn_id=2, step=3)
        await complete_turn(agent, "Follow-up.")
        assert agent.session.recovery.compaction is None
    field = "messages" if protocol == "anthropic" else "input"
    compacted_body = json.loads(first_decisions[5])
    assert compacted_body[field][1]["content"] == SUMMARY
    assert b"alpha-old-1" not in first_decisions[5] and b"beta-recent" in first_decisions[5]
    assert b"Which export format does the project use?" in first_decisions[5]
    assert b"sibling-step1-marker" in sibling_decisions[2] and b"sibling-step2-marker" in sibling_decisions[2]
    assert SUMMARY not in str(json.loads(sibling_decisions[2])) and b"alpha-old-1" not in sibling_decisions[2]
    for parent_req in parent_decisions[2:]:
        assert b"Parent earlier history marker." in parent_req and b"Parent earlier reply marker." in parent_req
        assert SUMMARY not in str(json.loads(parent_req)) and b"alpha-old-1" not in parent_req


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_model_compaction_counts_as_a_step_while_summary_and_classifier_do_not(protocol: str) -> None:
    Path("old.txt").write_text(OLD_REPLY)
    Path("small.txt").write_text("ok")
    child_decisions: list[bytes] = []
    child_summaries: list[bytes] = []
    classifier_requests: list[bytes] = []
    parent_decisions: list[bytes] = []

    def respond(request: object) -> ControlledSSE:
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        if b"Review the proposed shell command for permission to run it." in content:
            classifier_requests.append(content)
            return text_response(protocol, '{"decision":"allow","reason":"Prints a short receipt."}')
        if b"Read-only investigations are running." in content:
            return text_response(protocol, "WAIT")
        if b"Summarize the preceding conversation for the next Steps." in content:
            child_summaries.append(content)
            return text_response(protocol, RESPONSE)
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            step = len(child_decisions) + 1
            child_decisions.append(content)
            if step == 1:
                return tool_response(protocol, read_call("old", "old.txt"))
            if step == 2:
                return tool_response(protocol, call("compact", "compact_context", focus="Keep export facts."))
            if step < EXPECTED_STEP_LIMIT:
                return tool_response(protocol, read_call(f"r-{step}", "small.txt"))
            return text_response(protocol, "Compact done.")
        step = len(parent_decisions) + 1
        parent_decisions.append(content)
        if step == 1:
            return tool_response(protocol, FACT)
        if step == 2:
            return tool_response(protocol, command_call("print", "printf receipt"))
        return text_response(protocol, "All verified.")

    transport = RecordingTransport([respond] * (EXPECTED_STEP_LIMIT + 15))
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="auto") as agent, asyncio.timeout(25):
        events = [e async for e in agent.stream_reply("Investigate and print a receipt.")]
    assert len(child_decisions) == EXPECTED_STEP_LIMIT
    assert len(child_summaries) == 1
    assert len(classifier_requests) == 1
    assert [e.step for e in events if isinstance(e, StepCacheUsage)] == [1, 2, 3, 4]
    assert events[-1] == TurnFinished("completed", turn_id=1, step=4)
    assert not any(isinstance(e, (CompactionStarted, CompactionUsage, CompactionFinished)) for e in events)
    field = "messages" if protocol == "anthropic" else "input"
    assert json.loads(child_decisions[2])[field][1]["content"] == SUMMARY
    assert OLD_REPLY not in str(json.loads(child_decisions[2]))
    assert b"Keep export facts." in child_summaries[0]
    assert SUMMARY not in str(json.loads(parent_decisions[-1]))
    assert "Compact done." in dict(result_pairs(protocol, transport.requests[-1]))["inspect"]["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_parallel_investigations_isolate_file_read_state_and_result_indexes(protocol: str) -> None:
    Path("huge.txt").write_text("line-from-inv1\n" * 3000)
    Path("small_a.txt").write_text("inv2-small-a")
    Path("shared.txt").write_text("workspace-shared")
    inv1_compacted = asyncio.Event()
    inv2_gate = ControlledSSE(
        batch_events(protocol, (call("c2", "compact_context", focus="Keep inv2."),)), gate_after=0,
    )
    inv1_decisions: list[bytes] = []
    inv2_decisions: list[bytes] = []
    inv1_index_path: str | None = None
    parent_decisions: list[bytes] = []

    def respond(request: object) -> ControlledSSE:
        nonlocal inv1_index_path
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        if b"Read-only investigations are running." in content:
            return text_response(protocol, "WAIT")
        if b"Summarize the preceding conversation for the next Steps." in content:
            return text_response(protocol, RESPONSE)
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            step = len(inv1_decisions) + 1
            inv1_decisions.append(content)
            if step == 1:
                return tool_response(protocol, read_call("r-huge", "huge.txt"), read_call("r-shared", "shared.txt"))
            if step == 2:
                return tool_response(protocol, call("c1", "compact_context", focus="Keep inv1."))
            if step == 3:
                field = "messages" if protocol == "anthropic" else "input"
                boundary = json.loads(content)[field][2]["content"]
                lines = [line.strip() for line in boundary.splitlines() if line.strip().endswith(".jsonl")]
                assert len(lines) == 1
                inv1_index_path = lines[0]
                inv1_compacted.set()
                inv2_gate.release.set()
                return tool_response(protocol, read_call("r-idx", inv1_index_path))
            return text_response(protocol, "Inv1 done.")
        if b"Which delimiter is supported?" in content and b"Read-only investigation." in content:
            step = len(inv2_decisions) + 1
            inv2_decisions.append(content)
            if step == 1:
                return tool_response(protocol, read_call("r-small", "small_a.txt"), read_call("r-shared2", "shared.txt"))
            if step == 2:
                return inv2_gate
            return text_response(protocol, "Inv2 done.")
        step = len(parent_decisions) + 1
        parent_decisions.append(content)
        if step == 1:
            return text_response(protocol, "Earlier parent reply.")
        if step == 2:
            return tool_response(protocol, FACT, SECOND_FACT)
        if step == 3:
            return text_response(protocol, "Combined summary.")
        return text_response(protocol, "After parent compact.")

    transport = RecordingTransport([respond] * 25)
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(10):
        await complete_turn(agent, "Earlier parent message.")
        await complete_turn(agent, "Investigate both files.")
        assert inv1_compacted.is_set() and inv1_index_path is not None
        assert not (agent.session.path / "results.jsonl").exists()
        assert inv1_index_path != str(agent.session.path / "results.jsonl")
        compacted = [e async for e in agent.compact()]
        assert [e.reason for e in compacted if isinstance(e, CompactionFinished)] == ["completed"]
        await complete_turn(agent, "Continue.")
    field = "messages" if protocol == "anthropic" else "input"
    inv1_idx_read = dict(result_pairs(protocol, [r for r in transport.requests if r.content == inv1_decisions[3]][0]))
    assert inv1_idx_read["r-idx"]["status"] == "success" and "r-huge" in inv1_idx_read["r-idx"]["output"]
    inv2_boundary = json.loads(inv2_decisions[2])[field][2]["content"]
    assert ".jsonl" not in inv2_boundary and inv1_index_path not in inv2_boundary
    assert b"line-from-inv1" not in inv2_decisions[2]
    assert b"workspace-shared" in inv1_decisions[1] and b"workspace-shared" in inv2_decisions[1]
    parent_boundary = json.loads(parent_decisions[3])[field][2]["content"]
    assert ".jsonl" not in parent_boundary and inv1_index_path not in parent_boundary
    assert b"line-from-inv1" not in parent_decisions[3]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_temporary_approvals_do_not_leak_between_parent_and_parallel_investigations(protocol: str) -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [read_file(secret.txt)]\n")
    Path("secret.txt").write_text("top-secret-value")
    first_decisions: list[bytes] = []
    second_decisions: list[bytes] = []
    parent_decisions: list[bytes] = []

    def respond(request: object) -> ControlledSSE:
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        if b"Read-only investigations are running." in content:
            return text_response(protocol, "WAIT")
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            step = len(first_decisions) + 1
            first_decisions.append(content)
            return tool_response(protocol, read_call("inv1-secret", "secret.txt")) if step == 1 else text_response(protocol, "Inv1 saw secret.")
        if b"Which delimiter is supported?" in content and b"Read-only investigation." in content:
            step = len(second_decisions) + 1
            second_decisions.append(content)
            return tool_response(protocol, read_call("inv2-secret", "secret.txt")) if step == 1 else text_response(protocol, "Inv2 denied.")
        step = len(parent_decisions) + 1
        parent_decisions.append(content)
        if step == 1:
            return tool_response(protocol, read_call("parent-1", "secret.txt"))
        if step == 2:
            return tool_response(protocol, read_call("parent-2", "secret.txt"))
        if step == 3:
            return text_response(protocol, "Parent read twice.")
        if step == 4:
            return tool_response(protocol, FACT, SECOND_FACT)
        return text_response(protocol, "Parent combined.")

    transport = RecordingTransport([respond] * 15)
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(10):
        turn1_prompts: list[PermissionRequested] = []
        async for event in agent.stream_reply("Parent reads secret twice."):
            if isinstance(event, PermissionRequested):
                turn1_prompts.append(event)
                agent.resolve_permission(event.request_id, "allow_session")
        assert [p.call_id for p in turn1_prompts] == ["parent-1"]

        turn2_prompts: list[PermissionRequested] = []
        async for event in agent.stream_reply("Now investigate in parallel."):
            if isinstance(event, PermissionRequested):
                turn2_prompts.append(event)
                assert event.allowed_decisions == ("allow_once", "deny") and event.suggested_rule is None
                agent.resolve_permission(
                    event.request_id, "allow_once" if event.call_id == "inv1-secret" else "deny",
                )
        assert {p.call_id for p in turn2_prompts} == {"inv1-secret", "inv2-secret"}
    assert b"top-secret-value" in first_decisions[1]
    assert b"top-secret-value" not in second_decisions[1] and b"permission_denied" in second_decisions[1]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_child_temporary_approval_does_not_leak_to_parent(protocol: str) -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [read_file(secret.txt)]\n")
    Path("secret.txt").write_text("top-secret-value")
    child_steps = 0
    parent_steps = 0

    def respond(request: object) -> ControlledSSE:
        nonlocal child_steps, parent_steps
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        if b"Read-only investigations are running." in content:
            return text_response(protocol, "WAIT")
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            child_steps += 1
            return tool_response(protocol, read_call("child-secret", "secret.txt")) if child_steps == 1 else text_response(protocol, "Child done.")
        parent_steps += 1
        if parent_steps == 1:
            return tool_response(protocol, FACT)
        if parent_steps == 2:
            return tool_response(protocol, read_call("parent-secret", "secret.txt"))
        return text_response(protocol, "Done.")

    transport = RecordingTransport([respond] * 10)
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(10):
        prompts: list[PermissionRequested] = []
        async for event in agent.stream_reply("Investigate then read."):
            if isinstance(event, PermissionRequested):
                prompts.append(event)
                agent.resolve_permission(event.request_id, "allow_once" if event.call_id == "child-secret" else "deny")
        assert [p.call_id for p in prompts] == ["child-secret", "parent-secret"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_subagent_never_prompts_terminal_input_or_delivers_formal_plan(protocol: str) -> None:
    child_decisions: list[bytes] = []
    parent_decisions: list[bytes] = []

    def respond(request: object) -> ControlledSSE:
        content = getattr(request, "content")
        assert isinstance(content, bytes)
        if b"Read-only investigations are running." in content:
            return text_response(protocol, "WAIT")
        if b"Which export format does the project use?" in content and b"Read-only investigation." in content:
            step = len(child_decisions) + 1
            child_decisions.append(content)
            if step == 1:
                return tool_response(protocol, call("ask-child", "request_user_input", questions=[FORMAT]))
            if step == 2:
                return tool_response(protocol, call("plan-child", "request_plan_approval", plan="# Fake Plan\n\nSteps."))
            return text_response(protocol, "Reported without terminal input.")
        step = len(parent_decisions) + 1
        parent_decisions.append(content)
        if step == 1:
            return tool_response(protocol, FACT)
        return tool_response(protocol, call("real-plan", "request_plan_approval", plan="# Real Plan\n\n## Steps\n- Ship."))

    transport = RecordingTransport([respond] * 10)
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(10):
        agent.switch_mode("plan")
        events = [e async for e in agent.stream_reply("Plan the export.")]
        assert not any(isinstance(e, UserInputRequested) for e in events)
        plans = [e for e in events if isinstance(e, PlanCompleted)]
        assert len(plans) == 1 and plans[0].text == "# Real Plan\n\n## Steps\n- Ship."
        assert agent.pending_plan is plans[0]
        assert events[-1] == TurnFinished("completed", turn_id=1, step=3)
    child_last = [r for r in transport.requests if r.content == child_decisions[2]][0]
    child_results = dict(result_pairs(protocol, child_last))
    assert child_results["ask-child"]["status"] == "error" and child_results["plan-child"]["status"] == "error"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_cancelling_at_investigation_step_boundary_reports_cancelled_not_step_limit(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, FACT),
        text_response(protocol, "WAIT"),
        text_response(protocol, "Should not run."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        events = []
        async for event in agent.stream_reply("Check export format."):
            events.append(event)
            if isinstance(event, ToolStarted) and event.call_id == "inspect":
                agent.cancel()
        assert events[-1] == TurnFinished("cancelled", turn_id=1, step=1)
        [finished] = [e for e in events if isinstance(e, ToolFinished) and e.call_id == "inspect"]
        assert finished.result.status == "cancelled"
        assert finished.result.error_code != "step_limit"
        assert "step_limit" not in finished.result.output
