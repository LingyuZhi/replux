"""Background Fork behavior at the parent and worker request boundaries."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import ToolFinished, TurnFinished
from replux.llm import LLMClient
from tests.support import (
    ControlledSSE, RecordingTransport, TransportResponse, provider_config, reply_events, request_messages,
    thinking_events,
)
from tests.test_context_budget import budgets
from tests.test_load_skill_ui import skill_call
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_discovery import catalog, config_file, records
from tests.test_mcp_reconnect import wait_for_state
from tests.test_mcp_tool_calls import call, load
from tests.test_model_and_auto_compaction import decision_batch
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_skill_packages_ui import install_script, tool_entry
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs, text_gate
from tests.test_write_file import write_call


async def finish_fork(agent: LLMClient, worker: ControlledSSE) -> None:
    async with asyncio.timeout(10):
        worker.release.set()
        while agent.tasks.active:
            await asyncio.sleep(0.01)
    [task] = agent.tasks.all.values()
    assert task.status == "completed"


def is_parent(protocol: str, request: httpx.Request) -> bool:
    return "fork" in dict(result_pairs(protocol, request))


def parallel_replies(protocol: str, worker: ControlledSSE) -> list[TransportResponse]:
    def respond(request: httpx.Request) -> ControlledSSE:
        if is_parent(protocol, request):
            return text_response(protocol, "Started.")
        return worker

    return [respond, respond]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("cached", [7, 0, None])
async def test_foreground_request_returns_a_running_fork_with_its_own_cache_usage(
    protocol: str, cached: int | None,
) -> None:
    report = reply_events(protocol, text="Checked.")
    if protocol == "anthropic":
        if cached is not None:
            report[0]["message"]["usage"]["cache_read_input_tokens"] = cached
    else:
        usage = report[-1]["response"]["usage"]
        usage["input_tokens_details"] = {} if cached is None else {"cached_tokens": cached}
    worker = ControlledSSE(report, gate_after=0)
    transport = RecordingTransport([
        tool_response(protocol, call("fork", "agent", prompt="Check imports.", run_in_background=False)),
        *parallel_replies(protocol, worker),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(5):
        events = await complete_turn(agent, "Continue the investigation.")
        [launch] = [e.result.details for e in events if isinstance(e, ToolFinished)]
        assert launch["agent_type"] == "Fork" and launch["status"] == "running"
        task_id = launch["task_id"]
        assert isinstance(task_id, str) and agent.is_idle
        await asyncio.wait_for(worker.blocked.wait(), 5)
        await finish_fork(agent, worker)
        trace = agent.tasks.traces.tasks[task_id]
        assert trace.usage.cache_read.value == cached and not trace.usage.cache_read.partial
        assert trace.usage.steps == trace.usage.requests == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_fork_appends_its_assignment_to_the_exact_decision_input(protocol: str) -> None:
    Path("AGENTS.md").write_text("Keep public names stable.")
    Path("formats").write_text("TSV supported.")
    install(Path(".replux/skills/export.md"), "name: export\ndescription: Audit.\nmodel: export-model",
            "Inspect both import and export.")
    transport = RecordingTransport([
        text_response(protocol, "Earlier findings."),
        tool_response(protocol, skill_call("load", "export")),
        tool_response(protocol, read_call("formats", "formats")),
        tool_response(protocol, call("fork", "agent", prompt="Verify TSV imports only.")),
        *parallel_replies(protocol, text_response(protocol, "Verified.")),
    ])
    config = replace(provider_config(protocol), thinking_effort="high")
    async with create_agent(config, transport=transport) as agent:
        (agent.session.path.parent.parent / "memories.md").write_text("Project note.")
        (Path.home() / ".replux/memories.md").write_text("User note.")
        agent.switch_session()
        await complete_turn(agent, "Review formats.")
        await complete_turn(agent, "Delegate import verification.")
    dispatch, *starts = transport.requests[-3:]
    worker, parent = sorted(starts, key=lambda r: is_parent(protocol, r))
    before, after = json.loads(dispatch.content), json.loads(worker.content)
    field = "messages" if protocol == "anthropic" else "input"
    prefix, messages = before.pop(field), after.pop(field)
    assert before["model"] == "export-model"
    assert before["output_config" if protocol == "anthropic" else "reasoning"]["effort"] == "high"
    assert before == after
    assert messages[:len(prefix)] == prefix
    for marker in (b"Keep public names stable.", b"Project note.", b"User note.", b"Earlier findings.",
                   b"Inspect both import and export.", b"Delegate import verification."):
        assert marker in dispatch.content
    assert dict(result_pairs(protocol, worker))["formats"]["output"] == "1\tTSV supported."
    assignment = messages[len(prefix)]["content"]
    for instruction in ("Fork", "Verify TSV imports only.", "directly", "Do not delegate", "confirmation", "verification"):
        assert instruction in assignment
    assert dict(result_pairs(protocol, parent))["fork"]["details"]["status"] == "running"


@pytest.mark.parametrize("grant", ["agent", "investigate", "agent(Explore)"])
async def test_only_a_general_delegation_grant_allows_a_fork(grant: str) -> None:
    install(Path(".replux/skills/scope.md"), f"name: scope\ndescription: Check.\nallowedTools: [{grant}]")
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("load", "scope")),
        tool_response("anthropic", call("check", "agent", prompt="Check the docs.")),
        text_response("anthropic", "Checked."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        events = await complete_turn(agent, "Check docs.")
        [result] = [e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "check"]
        assert len(agent.tasks.all) == (1 if grant == "agent" else 0)
    tools = json.loads(transport.requests[1].content)["tools"]
    description = next(tool["description"] for tool in tools if tool["name"] == "agent")
    assert ("Fork" in description) == (grant == "agent")
    if grant == "agent":
        assert result.details["agent_type"] == "Fork"
    else:
        assert result.error_code == "skill_denied"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_fork_keeps_the_plan_tool_list_without_gaining_interaction_or_delegation(protocol: str) -> None:
    install(Path(".replux/skills/dive.md"), "name: dive\ndescription: Inspect.\nmode: fork")
    worker = tool_response(protocol, call("nested", "agent", prompt="Delegate again."))
    worker.gate_after = 0
    transport = RecordingTransport([
        tool_response(protocol, call("fork", "agent", prompt="Check options.")),
        *parallel_replies(protocol, worker),
        tool_response(protocol, skill_call("recurse", "dive")),
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        tool_response(protocol, call("submit", "request_plan_approval", plan="# Invalid")),
        tool_response(protocol, write_call("save", "wrong", "forbidden")),
        tool_response(protocol, command_call("test", "pytest -q", purpose="Check compatibility.")),
        text_response(protocol, "Verification needs approval."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        agent.switch_mode("plan")
        await complete_turn(agent, "Plan the change.")
        await finish_fork(agent, worker)
        assert agent.pending_plan is None
    dispatch, *followups = transport.requests
    tools = json.loads(dispatch.content)["tools"]
    assert {"agent", "load_skill", "request_user_input", "request_plan_approval"} <= {t["name"] for t in tools}
    assert all(json.loads(r.content)["tools"] == tools for r in followups)
    results = dict(result_pairs(protocol, followups[-1]))
    assert all(results[key]["status"] == "error" for key in ("nested", "recurse", "ask", "submit"))
    assert results["save"]["error_code"] == "plan_mode_denied" and not Path("wrong").exists()
    assert results["test"]["details"]["denied_by"] == "background"


async def test_fork_keeps_active_scripts_and_limits_but_not_session_approvals_or_later_skill_changes() -> None:
    package = Path(".replux/skills/audit")
    install(package / "SKILL.md",
            "name: audit\ndescription: Audit.\nallowedTools: [agent, run_command, check_format, read_file]",
            "Audit each delimiter.")
    (package / "tool.json").write_text(json.dumps([tool_entry("check_format", "check")]))
    install_script(package / "check", "print('Verified TSV.')")
    install(Path(".replux/skills/report.md"),
            "name: report\ndescription: Report.\nmodel: reporter\nallowedTools: [write_file, read_file]",
            "Summarize the evidence.")
    Path(".replux/permissions.yaml").write_text("allow: [check_format, write_file]\n")
    command = "echo approved >> log"
    worker = tool_response("anthropic", call("script", "check_format"))
    worker.gate_after = 0
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("audit", "audit")),
        tool_response("anthropic", command_call("grant", command)),
        tool_response("anthropic", call("fork", "agent", prompt="Check TSV.")),
        *parallel_replies("anthropic", worker),
        tool_response("anthropic", command_call("repeat", command)),
        tool_response("anthropic", skill_call("report", "report")),
        tool_response("anthropic", write_call("write", "wrong", "blocked")),
        text_response("anthropic", "Checked TSV."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Audit the export.", grant="allow_session")
        await finish_fork(agent, worker)
        await complete_turn(agent, "Review the report.")
    final, parent = transport.requests[-2:]
    results = dict(result_pairs("anthropic", final))
    assert "Verified TSV." in results["script"]["output"]
    assert results["repeat"]["details"]["denied_by"] == "background" and Path("log").read_text() == "approved\n"
    assert results["write"]["status"] == "error" and not Path("wrong").exists()
    assert final.content.count(b"Audit each delimiter.") == 1 and b"Summarize the evidence." in final.content
    assert json.loads(final.content)["model"] == "reporter"
    assert {t["name"] for t in json.loads(final.content)["tools"]} == {"load_skill", "read_file", "compact_context"}
    assert b"Summarize the evidence." not in parent.content and json.loads(parent.content)["model"] == provider_config().model


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_fork_at_the_step_limit_compacts_only_its_copy_of_the_triggering_request(
    protocol: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("replux.agent.MAX_STEPS", 2)
    Path("formats").write_text("Earlier format data. " * 300)
    Path("sibling").write_text("Sibling result.")
    partial = ControlledSSE(reply_events(protocol, text="Incomplete reply."), gate_after=text_gate(protocol))
    worker = tool_response(protocol, call("summarize", "compact_context", focus="Keep format data."))
    worker.gate_after = 0
    transport = RecordingTransport([
        partial, text_response(protocol, OLD_REPLY),
        tool_response(protocol, call("compact", "compact_context", focus="Keep the API."), read_call("old", "formats")),
        text_response(protocol, RESPONSE.replace("Review complete.", "Parent summary.")),
        tool_response(protocol, read_call("before", "sibling"), call("job", "agent", prompt="Verify current formats."),
                      read_call("after", "sibling")),
        worker, text_response(protocol, RESPONSE.replace("Review complete.", "Worker summary.")),
        tool_response(protocol, read_call("fresh", "formats")),
        text_response(protocol, "Verified."), text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent, asyncio.timeout(10):
        stream = agent.stream_reply("Transcript only.")
        await partial.blocked.wait()
        await stream.aclose()
        await complete_turn(agent, "Review the API.")
        events = [event async for event in agent.stream_reply("Read the formats and delegate verification.")]
        assert events[-1] == TurnFinished("step_limit", turn_id=3, step=2)
        Path("formats").write_text("Fresh data.")
        await finish_fork(agent, worker)
        [trace] = agent.tasks.traces.tasks.values()
        assert [req.purpose for req in trace.requests] == ["decision", "summary", "decision", "decision"]
        assert trace.steps == 3
        await complete_turn(agent, "Collect the findings.")
    dispatch, first, summary, resumed, report, parent = transport.requests[-6:]
    prefix = request_messages(protocol, dispatch)
    assert request_messages(protocol, first)[:len(prefix)] == prefix
    assert b"Parent summary." in first.content and b"Read the formats and delegate verification." in first.content
    assert [key for key, _ in result_pairs(protocol, first)] == ["compact", "old"]
    for excluded in (b"Transcript only.", b"Incomplete reply.", b"Old details.", b"Sibling result.", b'"job"'):
        assert excluded not in first.content
    assert b"Earlier format data." in summary.content and b"Earlier format data." not in resumed.content
    assert b"Worker summary." in resumed.content and b"Verify current formats." in resumed.content
    assert dict(result_pairs(protocol, report))["fresh"]["output"] == "1\tFresh data."
    assert [key for key, _ in result_pairs(protocol, parent)] == ["compact", "old", "before", "job", "after"]
    assert b"Parent summary." in parent.content and b"Earlier format data." in parent.content
    assert b"Worker summary." not in parent.content and b"Fresh data." not in parent.content


async def test_fork_inherits_only_the_mcp_selection_in_the_decision_then_loads_its_own_tools(tmp_path: Path) -> None:
    docs = catalog(tmp_path / "docs.jsonl", *(
        {"name": name, "inputSchema": {"type": "object"}} for name in ("shared", "parent", "child")
    ))
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    worker = tool_response("anthropic", load("local", "docs/child"))
    worker.gate_after = 0
    transport = RecordingTransport([
        tool_response("anthropic", load("shared", "docs/shared")),
        tool_response("anthropic", load("sibling", "docs/parent"), call("fork", "agent", prompt="Check docs.")),
        *parallel_replies("anthropic", worker),
        text_response("anthropic", "Checked."), text_response("anthropic", "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Check docs.")
        await finish_fork(agent, worker)
        await complete_turn(agent, "Report.")
    _, dispatch, *starts, child, parent = transport.requests
    first = next(r for r in starts if not is_parent("anthropic", r))
    assert json.loads(dispatch.content)["tools"] == json.loads(first.content)["tools"]
    for request, own in ((child, "child"), (parent, "parent")):
        names = {t["name"] for t in json.loads(request.content)["tools"]}
        assert {name for name in names if name.startswith("mcp__")} == {"mcp__docs__shared", f"mcp__docs__{own}"}


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("denied", [False, True])
async def test_auto_compact_keeps_recent_paired_steps_in_the_inherited_history(protocol: str, denied: bool) -> None:
    Path("notes").write_text("Retain the TSV reader.")
    verify = call("verify", "agent", prompt="Delegate.") if denied else read_call("verify", "notes")
    worker = ControlledSSE(decision_batch(protocol, 16_000, verify), gate_after=0)
    job = call("fork", "agent", prompt="Verify the notes. " + "More detail. " * 500)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY * 3),
        tool_response(protocol, read_call("recent", "notes")),
        ControlledSSE(decision_batch(protocol, 12_000, job)),
        *parallel_replies(protocol, worker),
        text_response(protocol, RESPONSE), text_response(protocol, "Verified."),
    ])
    config = replace(provider_config(protocol), context_window=20_000)
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Check old behavior.")
        await complete_turn(agent, "Read the notes and delegate.")
        await finish_fork(agent, worker)
        [trace] = agent.tasks.traces.tasks.values()
        assert [r.purpose for r in trace.requests] == ["decision", "summary", "decision"]
    first = next(r for r in transport.requests[3:5] if not is_parent(protocol, r))
    assert 16_000 <= budgets(json.loads(first.content))[-1][0] < 20_000
    assert b"Old details." in first.content
    summary, report = transport.requests[-2:]
    assert b"Old details." in summary.content and b"Old details." not in report.content
    assert b"Read the notes and delegate." in report.content
    assert [key for key, _ in result_pairs(protocol, report)] == ["recent", "verify"]
    assert dict(result_pairs(protocol, report))["verify"]["status"] == ("error" if denied else "success")


async def test_changed_anthropic_tools_do_not_bring_back_removed_thinking_in_a_fork() -> None:
    config = replace(provider_config(), model="claude-opus-5-5", thinking={"type": "adaptive"})
    transport = RecordingTransport([
        ControlledSSE(thinking_events(text="Earlier conclusion.")),
        tool_response("anthropic", call("fork", "agent", prompt="Review the plan.")),
        *parallel_replies("anthropic", text_response("anthropic", "Reviewed.")),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Check current behavior.")
        agent.switch_mode("plan")
        await complete_turn(agent, "Plan the update.")
    _, dispatch, *starts = transport.requests
    worker = next(r for r in starts if not is_parent("anthropic", r))
    prefix = request_messages("anthropic", dispatch)
    assert b"Earlier conclusion." in dispatch.content and b"opaque-signature" not in dispatch.content
    assert request_messages("anthropic", worker)[:len(prefix)] == prefix


async def test_explicit_invalid_roles_and_legacy_permission_grants_never_create_forks() -> None:
    install(Path(".replux/agents/Fork.md"), "name: Fork\ndescription: Invalid.\nmaxSteps: 0")
    Path(".replux/permissions.local.yaml").write_text("allow: [investigate]\n")
    Path(".replux/permissions.yaml").write_text("deny: [agent]\n")
    transport = RecordingTransport([
        tool_response("anthropic", call(key, "agent", prompt="Check.", **params))
        for key, params in (
            ("invalid", {"subagent_type": "Fork"}), ("unknown", {"subagent_type": "missing"}),
            ("empty", {"subagent_type": ""}), ("null", {"subagent_type": None}), ("omitted", {}),
        )
    ])
    transport.enqueue(text_response("anthropic", "No work started."))
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Check the export.")
        assert not agent.tasks.all
    assert {key: value["error_code"] for key, value in result_pairs("anthropic", transport.requests[-1])} == {
        "invalid": "invalid_agent", "unknown": "unknown_agent", "empty": "invalid_arguments",
        "null": "invalid_arguments", "omitted": "permission_denied",
    }


async def test_reconnected_mcp_tool_requires_a_new_load_in_a_running_fork(tmp_path: Path) -> None:
    log = tmp_path / "docs.jsonl"
    docs = catalog(log, {"name": "lookup", "inputSchema": {"type": "object"}})
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    lookup = "mcp__docs__lookup"
    Path("notes").write_text("Check the issue.")
    worker = tool_response("anthropic", read_call("read", "notes"))
    worker.gate_after = 0
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "docs/lookup")),
        tool_response("anthropic", call("fork", "agent", prompt="Check docs.")),
        *parallel_replies("anthropic", worker),
        tool_response("anthropic", call("stale", lookup, issue=1)),
        tool_response("anthropic", load("reload", "docs/lookup")),
        tool_response("anthropic", call("current", lookup, issue=2)),
        text_response("anthropic", "Checked."),
    ])
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Check docs.")
        await asyncio.wait_for(worker.blocked.wait(), 5)
        catalog(log, {"name": "lookup", "inputSchema": {"type": "object", "required": ["issue"]}})
        agent.reconnect_mcp("docs")
        await wait_for_state(agent, "docs", "ready")
        await finish_fork(agent, worker)
    stale, _, reloaded, final = transport.requests[-4:]
    assert lookup not in {t["name"] for t in json.loads(stale.content)["tools"]}
    current = next(t for t in json.loads(reloaded.content)["tools"] if t["name"] == lookup)
    assert current["input_schema"]["required"] == ["issue"]
    results = dict(result_pairs("anthropic", final))
    assert results["stale"]["error_code"] == "unknown_tool" and results["current"]["status"] == "success"
    assert [m["params"]["arguments"] for m in records(log) if m.get("method") == "tools/call"] == [{"issue": 2}]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_reloading_an_inherited_skill_replaces_only_the_workers_instructions(protocol: str) -> None:
    install(Path(".replux/skills/check.md"), "name: check\ndescription: Check.\nscope: session",
            "Verify the $ARGUMENTS reader.")
    worker = tool_response(protocol, skill_call("reload", "check", arguments="TSV"))
    worker.gate_after = 0
    transport = RecordingTransport([
        tool_response(protocol, skill_call("load", "check", arguments="CSV")),
        tool_response(protocol, call("fork", "agent", prompt="Also verify TSV.")),
        *parallel_replies(protocol, worker),
        text_response(protocol, "Verified."), text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Review formats.")
        await finish_fork(agent, worker)
        await complete_turn(agent, "Report.")
    child, parent = transport.requests[-2:]
    assert b"Verify the CSV reader." not in child.content and child.content.count(b"Verify the TSV reader.") == 1
    assert b"Verify the TSV reader." not in parent.content and parent.content.count(b"Verify the CSV reader.") == 1
