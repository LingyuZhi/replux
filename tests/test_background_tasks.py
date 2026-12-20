"""Delegated work observed through the main Turn and native model requests."""

import asyncio
import json
from pathlib import Path

import httpx2 as httpx
import pytest
from textual.pilot import Pilot
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.events import AgentNotification, PermissionRequested, TaskNotification, ToolFinished, ToolStarted, TurnFinished
from replux.tasks import TaskReport
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages
from tests.test_compaction_recovery import overflow
from tests.test_investigations import _tool_response_with_text
from tests.test_load_skill_ui import assert_tool_pairs
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_run_command import command_call
from tests.test_sessions_ui import submit
from tests.test_skills_ui import install
from tests.test_tool_batch import ToolRequest, batch_events, read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


def background(name: str, role: str = "Explore") -> ToolRequest:
    return call(name, "agent", subagent_type=role, prompt=f"Inspect {name}.", run_in_background=True)


def start_pair(
    protocol: str, explore: ControlledSSE, plan: ControlledSSE, parent: ControlledSSE,
) -> RecordingTransport:
    def respond(request: httpx.Request) -> ControlledSSE:
        if b"Read-only investigation." in request.content:
            return explore
        if b"Read-only planning." in request.content:
            return plan
        return parent

    return RecordingTransport([
        tool_response(protocol, background("formats"), background("options", "Plan")), respond, respond, respond,
    ])


@pytest.mark.parametrize("in_background", [True, False])
async def test_parallel_explore_from_the_terminal_event_loop(in_background: bool) -> None:
    findings = {"Inspect architecture.": "Entry at cli.py:10.", "Inspect tests.": "Fixtures in support.py."}
    calls = [
        call(name, "agent", subagent_type="Explore", prompt=prompt, run_in_background=in_background)
        for name, prompt in zip(("architecture", "tests"), findings, strict=True)
    ]

    def respond(request: httpx.Request) -> ControlledSSE:
        prompt = request_messages("anthropic", request)[-1]["content"]
        if isinstance(prompt, str) and prompt in findings:
            return text_response("anthropic", findings[prompt])
        if b"Read-only investigations are running." in request.content:
            return text_response("anthropic", "WAIT")
        results = dict(result_pairs("anthropic", request))
        if in_background and "join" not in results:
            ids = [result["details"]["task_id"] for result in results.values()]
            return tool_response("anthropic", call("join", "agent", action="wait", task_ids=ids))
        return text_response("anthropic", "Both investigations complete.")

    transport = RecordingTransport([tool_response("anthropic", *calls), respond, respond, respond, respond])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")

    async def drive(pilot: Pilot[object]) -> None:
        app.query_one("#prompt", TextArea).text = "Investigate the architecture and tests in parallel."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert "Both investigations complete." in screen_text(app)
        app.exit()

    # Textual's terminal entry point enables eager tasks on Python 3.12+. run_test() uses the test loop.
    await app.run_async(headless=True, auto_pilot=drive)
    final = transport.requests[-1]
    assert_tool_pairs("anthropic", final, ["architecture", "tests"] + (["join"] if in_background else []))
    assert all(final.content.count(finding.encode()) == 1 for finding in findings.values())


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_background_investigation_outlives_its_turn_and_closes_with_the_agent(protocol: str) -> None:
    worker = ControlledSSE(reply_events(protocol, text="Still checking."), gate_after=0)
    transport = RecordingTransport([
        tool_response(protocol, background("formats")), worker, text_response(protocol, "Started."),
        text_response(protocol, "Another answer."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        events = await complete_turn(agent, "Check formats in the background.")
        assert events[-1] == TurnFinished("completed", turn_id=1, step=2)
        [launch] = [e.result for e in events if isinstance(e, ToolFinished)]
        assert launch.details["status"] == "running" and launch.details["agent_type"] == "Explore"
        assert launch.details["task_id"] and worker.blocked.is_set() and agent.is_idle
        await complete_turn(agent, "What is two plus two?")
        assert not worker.closed
    assert worker.closed and worker.cancelled.is_set()
    assert_tool_pairs(protocol, transport.requests[-1], ["formats"])
    assert dict(result_pairs(protocol, transport.requests[-1]))["formats"]["details"] == launch.details


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_wait_collects_each_terminal_result_once_without_polling(protocol: str) -> None:
    workers = [
        ControlledSSE(reply_events(protocol, text="CSV is supported."), gate_after=0),
        ControlledSSE(reply_events(protocol, text="Use commas."), gate_after=0),
    ]
    transport = start_pair(protocol, workers[0], workers[1], text_response(protocol, "Started both."))
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        events = await complete_turn(agent, "Inspect the importer.")
        ids = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished)]
        transport.enqueue(
            tool_response(protocol, call("join", "agent", action="wait", task_ids=ids)),
            tool_response(protocol, call("again", "agent", action="wait", task_ids=ids)),
            text_response(protocol, "Use CSV with commas."),
        )
        async for event in agent.stream_reply("Wait for both."):
            if isinstance(event, ToolStarted) and event.call_id == "join":
                workers[1].release.set()
                await workers[1].closing.wait()
                assert len(transport.requests) == 5 and not workers[0].closed
                workers[0].release.set()
    assert len(transport.requests) == 7
    final = transport.requests[-1]
    assert_tool_pairs(protocol, final, ["formats", "options", "join", "again"])
    results = dict(result_pairs(protocol, final))
    for name in ("join", "again"):
        assert [(t["task_id"], t["status"]) for t in results[name]["details"]["tasks"]] == [
            (task_id, "completed") for task_id in ids
        ]
    for report in ("CSV is supported.", "Use commas."):
        assert report in results["join"]["output"] and final.content.count(report.encode()) == 1
    assert b"<task-notification>" not in final.content


async def test_cancelled_background_work_is_queryable_without_a_notification_or_partial_reply() -> None:
    worker = ControlledSSE(reply_events(text="Incomplete evidence."), gate_after=2)
    parent = ControlledSSE(gate_after=0)
    transport = RecordingTransport([tool_response("anthropic", background("formats")), worker, parent])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(6):
        stream = agent.stream_reply("Check the data.")
        await parent.blocked.wait()
        agent.cancel()
        events = [e async for e in stream]
        assert events[-1] == TurnFinished("cancelled", turn_id=1, step=2) and worker.closed
        [launch] = [e.result for e in events if isinstance(e, ToolFinished)]
        transport.enqueue(
            tool_response("anthropic", call("wait", "agent", action="wait", task_ids=[launch.details["task_id"]])),
            text_response("anthropic", "Cancelled."),
        )
        await complete_turn(agent, "What happened?")
    final = transport.requests[-1]
    assert dict(result_pairs("anthropic", final))["wait"]["details"]["tasks"][0]["status"] == "cancelled"
    assert b"Incomplete evidence." not in final.content and b"<task-notification>" not in final.content


@pytest.mark.parametrize(("tool", "arguments"), [
    ("read_file", {"path": "private"}),
    ("search_content", {"pattern": "export", "path": "private"}),
    ("find_files", {"pattern": "*.csv", "path": "private"}),
])
async def test_background_read_needing_approval_returns_the_blocked_operation_without_a_prompt(
    tool: str, arguments: dict[str, str],
) -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text(f"ask: [{tool}(private)]\n")
    Path("private").write_text("hidden contents")
    read = ControlledSSE(batch_events("anthropic", (call("read", tool, **arguments),)), gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", background("formats")), read, text_response("anthropic", "Started."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(6):
        events = await complete_turn(agent, "Check formats.")
        [launch] = [e.result for e in events if isinstance(e, ToolFinished)]
        transport.enqueue(
            tool_response("anthropic", call("join", "agent", action="wait", task_ids=[launch.details["task_id"]])),
            text_response("anthropic", "Unable to verify."), text_response("anthropic", "Check pending."),
        )
        async for event in agent.stream_reply("Review."):
            assert not isinstance(event, PermissionRequested)
            if isinstance(event, ToolStarted) and event.call_id == "join":
                read.release.set()
    child, parent = transport.requests[-2:]
    assert dict(result_pairs("anthropic", child))["read"]["error_code"] == "permission_denied"
    report = dict(result_pairs("anthropic", parent))["join"]
    assert report["details"]["tasks"][0]["status"] == "completed"
    assert all(value in report["output"] for value in arguments.values()) and "permission_denied" in report["output"]
    assert "hidden contents" not in report["output"]


async def test_approving_wait_does_not_offer_a_rule_that_grants_spawn() -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [agent]\ndeny: [agent(general-purpose)]\n")
    transport = RecordingTransport([
        tool_response("anthropic", call("inspect", "agent", subagent_type="Explore", prompt="Check.")),
        text_response("anthropic", "Checked."), text_response("anthropic", "WAIT"),
        text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        events = await complete_turn(agent, "Check formats.", inspect="allow_once")
        [task_id] = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished)]
        transport.enqueue(
            tool_response("anthropic", call("join", "agent", action="wait", task_ids=[task_id])),
            tool_response("anthropic", call("write", "agent", subagent_type="general-purpose", prompt="Update.")),
            text_response("anthropic", "Not allowed."),
        )
        events = await complete_turn(agent, "Check status.", join="allow_once")
    [approval] = [e for e in events if isinstance(e, PermissionRequested)]
    assert approval.suggested_rule is None and approval.allowed_decisions == ("allow_once", "deny")
    results = dict(result_pairs("anthropic", transport.requests[-1]))
    assert not results["join"]["output"] and results["write"]["error_code"] == "permission_denied"


async def test_abandoning_clear_keeps_the_conversation_and_the_running_investigation() -> None:
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", background("formats")), worker, text_response("anthropic", "Started."),
        text_response("anthropic", "Still checking."),
    ])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(118, 32), notifications=True) as pilot:
        await submit(app, pilot, "Check formats.")
        await submit(app, pilot, "/clear")
        screen = screen_text(app)
        assert "background tasks" in screen and "Inspect formats." in screen and not worker.closed
        await pilot.press("escape")
        await submit(app, pilot, "Any news?")
        assert not worker.closed
        assert_tool_pairs("anthropic", transport.requests[-1], ["formats"])


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_notification_survives_retry_and_uncommitted_approval_without_a_second_event(protocol: str) -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [read_file(private)]\n")
    worker = ControlledSSE(reply_events(protocol, text="Only one report."), gate_after=0)
    parent = ControlledSSE(reply_events(protocol, text="Started."), gate_after=0)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), tool_response(protocol, background("job")), worker, parent,
        overflow(protocol), text_response(protocol, RESPONSE), tool_response(protocol, read_call("read", "private")),
        text_response(protocol, "Checked."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(6):
        await complete_turn(agent, "Earlier discussion.")
        stream = agent.stream_reply("Investigate.")
        await parent.blocked.wait()
        worker.release.set()
        await worker.closing.wait()
        parent.release.set()
        _ = [event async for event in stream]
        events = []
        async for event in agent.stream_reply("Check the result."):
            events.append(event)
            if isinstance(event, PermissionRequested):
                agent.cancel()
        assert isinstance(events[-1], TurnFinished) and events[-1].reason == "cancelled"
        events.extend(await complete_turn(agent, "What did we learn?"))
    assert len([e for e in events if isinstance(e, TaskNotification)]) == 1
    assert transport.requests[-1].content.count(b"Only one report.") == 1
    assert b"Check the result." not in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_finish_during_another_tool_notifies_before_the_next_decision_and_before_wait(protocol: str) -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [read_file(local)]\n")
    Path("local").write_text("Local settings.")
    worker = ControlledSSE(reply_events(protocol, text="TSV at importer.py:12."), gate_after=0)

    def wait(request: httpx.Request) -> ControlledSSE:
        task_id = dict(result_pairs(protocol, request))["formats"]["details"]["task_id"]
        return tool_response(protocol, call("join", "agent", action="wait", task_ids=[task_id]))

    transport = RecordingTransport([
        tool_response(protocol, background("formats")), worker, tool_response(protocol, read_call("local", "local")),
        wait, text_response(protocol, "Use TSV."), text_response(protocol, "As discussed."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(6):
        events = []
        async for event in agent.stream_reply("Inspect formats and local settings."):
            events.append(event)
            if isinstance(event, PermissionRequested):
                worker.release.set()
                await worker.closing.wait()
                assert len(transport.requests) == 3
                agent.resolve_permission(event.request_id, "allow_once")
        [notice] = [e for e in events if isinstance(e, AgentNotification)]
        assert notice.step == 3 and "TSV at importer.py:12." in notice.message
        assert [e.call_id for e in events[:events.index(notice)] if isinstance(e, ToolFinished)] == ["formats", "local"]
        [saved] = agent.switch_session(agent.session.meta.id)
        assert not saved.damaged
        await complete_turn(agent, "Review the evidence.")
    assert b"TSV at importer" not in transport.requests[2].content
    for request in transport.requests[3:]:
        assert request.content.count(b"TSV at importer.py:12.") == 1
        [entry] = [m for m in request_messages(protocol, request) if "<task-notification>" in str(m.get("content"))]
        data = json.loads(entry["content"].split("<task-notification>")[1].split("</task-notification>")[0])
        assert data["call_id"] == "formats" and data["parent_turn_id"] == 1 and data["agent_type"] == "Explore"
        assert data["status"] == "completed" and "TSV at importer.py:12." in data["result"]
    final = transport.requests[-1]
    assert_tool_pairs(protocol, final, ["formats", "local", "join"])
    results = dict(result_pairs(protocol, final))
    assert results["join"]["details"]["tasks"][0]["status"] == "completed" and not results["join"]["output"]
    assert results["formats"]["details"]["status"] == "running"


async def test_fifth_foreground_call_is_rejected_while_four_workers_are_still_running() -> None:
    protocol = "anthropic"
    workers = [ControlledSSE(reply_events(text=f"Fact {i}."), gate_after=0) for i in range(4)]
    calls = [call(str(i), "agent", subagent_type="Explore", prompt=f"Inspect {i}.") for i in range(5)]
    transport = RecordingTransport([
        tool_response(protocol, *calls, command_call("later", "touch skipped")),
        *workers, text_response(protocol, "WAIT"),
        tool_response(protocol, background("retry")), text_response(protocol, "Retried."),
        text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        async with asyncio.timeout(5):
            async for event in agent.stream_reply("Check five facts."):
                if isinstance(event, ToolFinished) and event.call_id == "4":
                    assert event.result.error_code == "task_limit"
                    for worker in workers:
                        await worker.blocked.wait()
                        assert not worker.closed
                        worker.release.set()
    results = result_pairs(protocol, transport.requests[-1])
    assert [name for name, _ in results] == ["0", "1", "2", "3", "4", "later", "retry"]
    assert [r["status"] for _, r in results] == [*(["success"] * 4), "error", "skipped", "success"]
    assert not Path("skipped").exists()


async def test_full_capacity_rejects_before_approval_with_mixed_foreground_and_background_work() -> None:
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text("ask: [read_file(secret), agent(Plan)]\n")
    Path("secret").write_text("sensitive")
    workers = {f"Inspect job{i}.": ControlledSSE(gate_after=0) for i in range(3)}

    def respond(request: httpx.Request) -> ControlledSSE:
        prompt = request_messages("anthropic", request)[-1].get("content")
        if isinstance(prompt, str) and prompt in workers:
            return workers[prompt]
        if prompt == "Check private data.":
            return tool_response("anthropic", read_call("private", "secret"))
        if b"Read-only investigations are running." in request.content:
            return text_response("anthropic", "WAIT")
        return text_response("anthropic", "Finished.")

    batch = tool_response("anthropic", *(background(f"job{i}") for i in range(3)),
                          call("local", "agent", subagent_type="Explore", prompt="Check private data."),
                          background("extra", "Plan"))
    transport = RecordingTransport([batch, *([respond] * 7)])
    async with create_agent(provider_config(), transport=transport) as agent:
        events = await complete_turn(agent, "Check all.", private="deny")
    assert all(worker.closed and worker.cancelled.is_set() for worker in workers.values())
    by_call = {e.call_id: e.result for e in events if isinstance(e, ToolFinished)}
    assert by_call["extra"].error_code == "task_limit"
    assert by_call["local"].details["status"] == "completed" and "permission_denied" in by_call["local"].output


async def test_background_defect_stops_the_main_request_and_joins_siblings_before_raising() -> None:
    broken = ControlledSSE(gate_after=0, close_error=TypeError("invalid report"))
    sibling = ControlledSSE(gate_after=0)
    parent = ControlledSSE(gate_after=0)

    transport = start_pair("anthropic", broken, sibling, parent)
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        stream = agent.stream_reply("Check the importers.")
        await parent.blocked.wait()
        await sibling.blocked.wait()
        broken.release.set()
        with pytest.raises(TypeError, match="invalid report"):
            _ = [e async for e in stream]
        assert sibling.closed and parent.closed and broken.closed


async def test_idle_background_defect_cancels_siblings_and_waits_for_network_cleanup() -> None:
    broken = ControlledSSE(gate_after=0, close_error=TypeError("invalid report"))
    sibling = ControlledSSE(gate_after=0)
    transport = start_pair("anthropic", broken, sibling, text_response("anthropic", "Started both."))
    async with create_agent(provider_config(), transport=transport) as agent, asyncio.timeout(5):
        await complete_turn(agent, "Check both.")
        sibling.release_close.clear()
        broken.release.set()
        try:
            await sibling.closing.wait()
            assert not agent.is_idle and not sibling.closed
        finally:
            sibling.release_close.set()
        with pytest.raises(TypeError, match="invalid report"):
            await agent.wait_idle()
        assert sibling.closed and sibling.cancelled.is_set() and broken.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_long_report_preview_keeps_changes_and_denials_but_omits_investigation_history(protocol: str) -> None:
    Path("private-log").write_text(("search-key " + "sensitive row " * 30 + "\n") * 100)
    Path("scratch-notes").write_text("internal draft")
    report = "CSV is supported.\n" + "format details\n" * 4_000 + "End of report."
    transport = RecordingTransport([
        tool_response(protocol, call("job", "agent", subagent_type="general-purpose", prompt="Inspect and fix.")),
        _tool_response_with_text(protocol, "Preliminary hypothesis.",
                                 call("find", "search_content", pattern="search-key", path="private-log"),
                                 read_call("read", "scratch-notes")),
        tool_response(protocol, write_call("save", "importer.py", "import csv")),
        tool_response(protocol, command_call("check", "pytest test_importer.py")),
        text_response(protocol, report), text_response(protocol, "Changed, verification pending."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Implement.", save="allow_once", check="deny")
        [job] = [e.result for e in events if isinstance(e, ToolFinished)]
        assert job.details["status"] == "completed"
        child, parent = transport.requests[-2:]
        assert Path("importer.py").read_text() == "import csv"
        assert b"sensitive row" in child.content and b"internal draft" in child.content
        assert "scratch-notes" not in job.output and "search-key" not in job.output
        assert all(token not in parent.content for token in (
            b"sensitive row", b"internal draft", b"Preliminary hypothesis.", b"End of report.",
        ))
        preview = dict(result_pairs(protocol, parent))["job"]
        assert "CSV is supported." in preview["output"]
        assert "importer.py" in str(preview["details"]) and "permission_denied" in str(preview["details"])
        assert "pytest test_importer.py" in str(preview["details"])
        assert report in Path(preview["details"]["result_path"]).read_text()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_task_records_decisions_and_provider_usage_even_without_report_headings(protocol: str) -> None:
    Path("data").write_text("a,b")
    report = reply_events(protocol, text="Two columns.")
    if protocol == "anthropic":
        report[0]["message"]["usage"].update(cache_read_input_tokens=3, cache_creation_input_tokens=2)
        report[-2]["usage"].update(cost=0.01)
    else:
        usage = report[-1]["response"]["usage"]
        usage["input_tokens_details"].update(cached_tokens=3, cache_write_tokens=2)
        usage["cost"] = 0.01
    transport = RecordingTransport([
        tool_response(protocol, call("job", "agent", subagent_type="general-purpose", prompt="Count columns.")),
        tool_response(protocol, read_call("read", "data")), ControlledSSE(report), text_response(protocol, "Two."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Check the data.")
    [result] = [e.result for e in events if isinstance(e, ToolFinished)]
    assert isinstance(result, TaskReport)
    [task] = result.reports
    assert task.steps == 2 and task.duration_ms >= 0 and task.result == "Two columns."
    first, last = task.usage
    assert first.cost is None and last.cost == 0.01
    assert (last.input_tokens, last.output_tokens) == (11, 5)
    assert (last.cache_read_input_tokens, last.cache_creation_input_tokens) == (3, 2)
    assert b"cache_creation_input_tokens" not in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_partial_failure_preserves_every_wait_result_and_skips_later_groups(protocol: str) -> None:
    install(Path(".replux/agents/brief.md"),
            "name: brief\ndescription: Look once.\npermissionMode: readOnly\nmaxSteps: 1", "Check once.")
    workers = {
        "broken": ControlledSSE(reply_events(protocol, text="Partial response.")[:-1], gate_after=0),
        "limited": ControlledSSE(batch_events(protocol, (read_call("miss", "missing.txt"),)), gate_after=0),
        "formats": ControlledSSE(reply_events(protocol, text="CSV found."), gate_after=0),
    }

    def respond(request: httpx.Request) -> ControlledSSE:
        for name, stream in workers.items():
            if request_messages(protocol, request)[-1].get("content") == f"Inspect {name}.":
                return stream
        return text_response(protocol, "Checking.")

    transport = RecordingTransport([
        tool_response(protocol, background("broken"), background("limited", "brief"), background("formats")),
        respond, respond, respond, respond,
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        events = await complete_turn(agent, "Check three sources.")
        ids = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished)]
        transport.enqueue(
            tool_response(protocol, call("join", "agent", action="wait", task_ids=ids),
                          command_call("commit", "touch premature")),
            text_response(protocol, "One source checked."),
        )
        async with asyncio.timeout(6):
            async for event in agent.stream_reply("Finish checking."):
                if isinstance(event, ToolStarted) and event.call_id == "join":
                    for worker in workers.values():
                        worker.release.set()
                        await worker.closing.wait()
    parent = transport.requests[-1]
    results = dict(result_pairs(protocol, parent))
    assert [t["status"] for t in results["join"]["details"]["tasks"]] == ["failed", "step_limit", "completed"]
    assert "CSV found." in results["join"]["output"] and "missing.txt" in results["join"]["output"]
    assert b"Partial response." not in parent.content
    assert results["commit"]["status"] == "skipped" and not Path("premature").exists()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_idle_results_merge_at_the_next_decision_and_old_ids_expire_on_session_change(protocol: str) -> None:
    long_text = "A long report.\n" + "details\n" * 5000 + "Full text ends here."
    first = ControlledSSE(reply_events(protocol, text=long_text), gate_after=0)
    second = ControlledSSE(reply_events(protocol, text="Second finding."), gate_after=0)
    parent = ControlledSSE(reply_events(protocol, text="Other work."), gate_after=0)

    transport = start_pair(protocol, first, second, parent)
    transport.enqueue(text_response(protocol, "Both received."))
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(6):
        stream = agent.stream_reply("Start checking.")
        await parent.blocked.wait()
        first.release.set()
        await first.closing.wait()
        second.release.set()
        await second.closing.wait()
        parent.release.set()
        events = [e async for e in stream]
        assert not any(isinstance(e, AgentNotification) for e in events)
        assert agent.is_idle and len(transport.requests) == 4
        events = await complete_turn(agent, "Review findings.")
        notices = [e for e in events if isinstance(e, TaskNotification)]
        assert len(notices) == 2 and all(e.turn_id == 2 and e.step == 1 for e in notices)
        received = transport.requests[-1]
        assert received.content.count(b"<task-notification>") == 2 and b"Full text ends here." not in received.content
        data = json.loads(notices[0].context.split("<task-notification>")[1].split("</task-notification>")[0])
        assert long_text in Path(data["result_path"]).read_text()
        assert b"Second finding." in received.content
        original = agent.session.meta.id
        agent.switch_session()
        transport.enqueue(tool_response(protocol, call("old", "agent", action="wait", task_ids=[notices[0].task_id])),
                          text_response(protocol, "Unknown."))
        await complete_turn(agent, "Check old ID.")
        unrelated = transport.requests[-1]
        assert dict(result_pairs(protocol, unrelated))["old"]["error_code"] == "unknown_task"
        assert b"<task-notification>" not in unrelated.content
        agent.switch_session(original)
        assert not agent.tasks.all
        transport.enqueue(tool_response(protocol, call("tail", "read_file", path=data["result_path"], tail_lines=1)),
                          text_response(protocol, "Full report available."))
        events = await complete_turn(agent, "Check the last line of the first report.")
        assert not any(isinstance(event, TaskNotification) for event in events)
    restored = transport.requests[-1]
    assert restored.content.count(b"<task-notification>") == 2
    assert "Full text ends here." in dict(result_pairs(protocol, restored))["tail"]["output"]
