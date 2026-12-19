"""Agent definitions as seen in the parent's and each worker's native requests."""

import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import PermissionRequested
from tests.support import RecordingTransport, provider_config
from tests.test_config import PROVIDERS_YAML
from tests.test_load_skill_ui import skill_call
from tests.test_mcp_discovery import catalog, config_file, records, server
from tests.test_mcp_reconnect import wait_for_state
from tests.test_mcp_results import LOOKUP, result_config
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_request_user_input import FORMAT
from tests.test_run_command import command_call
from tests.test_skill_packages_ui import install_script, tool_entry
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call


async def test_nearest_definition_owns_the_name_without_changing_the_agent_schema(
    main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cwd = main_checkout / "src/app"
    cwd.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    user = Path.home() / ".replux"
    plugin = user / "extensions/reports"
    for root, name, description in (
        (main_checkout.parent / ".replux", "outside", "Outside repository"),
        (plugin, "Plan", "Plugin planner"),
        (plugin, "report", "Plugin reporter"),
        (plugin, "summary", "Plugin summary"),
        (user, "report", "Personal reporter"),
        (user, "Explore", "Personal investigator"),
        (user, "general-purpose", "Personal worker"),
        (main_checkout / ".replux", "general-purpose", "Project worker"),
        (main_checkout / ".replux", "report", "Project reporter"),
        (cwd.parent / ".replux", "report", "Source reporter"),
        (cwd / ".replux", "report", "Local reporter"),
    ):
        install(root / f"agents/{name}.md", f"name: {name}\ndescription: {description}", f"{description} procedure.")
    (user / "config.yaml").write_text(PROVIDERS_YAML + "plugin_roots: [extensions/reports]\n")
    transport = RecordingTransport([
        tool_response("anthropic", call("job", "agent", subagent_type="report", prompt="Inspect exports.")),
        text_response("anthropic", "TSV."), text_response("anthropic", "Done."),
    ])
    async with create_agent(load_config(), transport=transport) as agent:
        await complete_turn(agent, "Delegate the inspection.")
    parent, worker, final = transport.requests
    [tool] = [item for item in json.loads(parent.content)["tools"] if item["name"] == "agent"]
    assert set(tool["input_schema"]["properties"]) == {"action", "subagent_type", "prompt", "run_in_background", "task_ids"}
    catalog = tool["description"]
    assert "report: Local reporter" in catalog and "general-purpose: Project worker" in catalog
    assert "summary: Plugin summary" in catalog and "Plan: Compare options" in catalog
    assert "Explore: Personal investigator" in catalog
    for hidden in ("Source reporter", "Project reporter", "Personal reporter", "Personal worker",
                   "Plugin reporter", "Plugin planner", "Outside"):
        assert hidden not in catalog
    assert b"Local reporter procedure." in worker.content and b"procedure." not in parent.content
    assert "TSV." in dict(result_pairs("anthropic", final))["job"]["output"]


async def test_invalid_overrides_report_their_source_and_block_fallback_only_for_that_name() -> None:
    root = Path(".replux/agents")
    install(Path.home() / ".replux/agents/owner.md", "name: owner\ndescription: Personal owner.")
    install(root / "owner.md", "description: Missing name.")
    install(root / "missing.md", "name: missing")
    install(root / "empty.md", "name: empty\ndescription: Empty.", "  ")
    install(root / "override.md", "name: Plan\ndescription: Replacement.\nmaxSteps: 0")
    invalid = {"owner": "name", "missing": "description", "empty": "body", "override": "maxSteps"}
    for index, field in enumerate((
        "maxSteps: true", "maxSteps: 1.5", "model: two words", "permissionMode: write",
        "tools: write_file", "tools: null", "disallowedTools: [1]", "maxStep: 1",
    )):
        name = f"broken{index}"
        invalid[name] = field.split(":")[0]
        install(root / f"{name}.md", f"name: {name}\ndescription: Invalid.\n{field}")
    install(root / "valid.md", "name: valid\ndescription: Valid.")
    transport = RecordingTransport([
        tool_response("anthropic", call("blocked", "agent", subagent_type="Plan", prompt="Assess.")),
        tool_response("anthropic", call("ok", "agent", subagent_type="valid", prompt="Inspect.")),
        text_response("anthropic", "Checked."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        for stem, reason in invalid.items():
            assert any(f"/{stem}.md" in warning and reason in warning for warning in agent.startup_warnings)
        await complete_turn(agent, "Assess and inspect.")
    first, retry, worker, final = transport.requests
    catalog = next(t["description"] for t in json.loads(first.content)["tools"] if t["name"] == "agent")
    assert "- Plan:" not in catalog and "- owner:" not in catalog and "Invalid." not in catalog
    blocked = dict(result_pairs("anthropic", retry))["blocked"]
    assert blocked["status"] == "error" and "override.md" in blocked["output"]
    assert b"valid subagent" in worker.content and "Checked." in dict(result_pairs("anthropic", final))["ok"]["output"]


@pytest.mark.parametrize("broken", ["maxSteps: 2\nmaxSteps: 3", "tools: [read_file"])
async def test_invalid_frontmatter_reserves_the_declared_role_even_when_the_filename_differs(broken: str) -> None:
    install(Path(".replux/agents/override.md"), f"name: 'Plan'\ndescription: Assess.\n{broken}")
    transport = RecordingTransport([
        tool_response("anthropic", call("plan", "agent", subagent_type="Plan", prompt="Assess.")),
        text_response("anthropic", "Role unavailable."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Assess the change.")
    parent, final = transport.requests
    assert b"- Plan:" not in parent.content
    error = dict(result_pairs("anthropic", final))["plan"]
    assert error["error_code"] == "invalid_agent" and "override.md" in error["output"]


@pytest.mark.parametrize(("protocol", "steps", "last_tool"), [
    ("anthropic", 2, False), ("openai", 2, True), ("anthropic", 101, False),
])
async def test_role_model_and_step_limit_apply_only_to_the_task(protocol: str, steps: int, last_tool: bool) -> None:
    install(Path(".replux/skills/owner.md"), "name: owner\ndescription: Delegate.\nmodel: active-model")
    install(Path(".replux/agents/check.md"),
            f"name: check\ndescription: Check exports.\nmodel: task-model\nmaxSteps: {steps}")
    Path("formats").write_text("csv")
    transport = RecordingTransport([
        tool_response(protocol, skill_call("owner", "owner")),
        tool_response(protocol, call("job", "agent", subagent_type="check", prompt="Check formats.")),
        *(tool_response(protocol, read_call(f"read{i}", "formats")) for i in range(steps - 1)),
        tool_response(protocol, write_call("save", "report", "csv")) if last_tool else text_response(protocol, "CSV."),
        text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Check the formats.")
    _, dispatch, *decisions, final = transport.requests
    assert len(decisions) == steps
    assert all(json.loads(r.content)["model"] == "task-model" for r in decisions)
    assert json.loads(dispatch.content)["model"] == json.loads(final.content)["model"] == "active-model"
    report = dict(result_pairs(protocol, final))["job"]
    if last_tool:
        assert report["details"]["status"] == "step_limit" and "report" in report["output"]
        assert Path("report").read_text() == "csv"
    else:
        assert report["details"]["status"] == "completed" and "CSV." in report["output"]


@pytest.mark.parametrize(("policy", "expected"), [
    ("", {"write_file", "read_file", "compact_context", "load_skill"}),
    ("tools: []", set()),
    ("tools: [write_file, read_file, run_command]\ndisallowedTools: [write_file]", {"read_file"}),
])
@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_role_can_only_narrow_the_parent_skill_tools(protocol: str, policy: str, expected: set[str]) -> None:
    install(Path(".replux/skills/owner.md"),
            "name: owner\ndescription: Delegate.\nmodel: active\nallowedTools: [agent(export), write_file, read_file]")
    install(Path(".replux/agents/export.md"), f"name: export\ndescription: Export data.\n{policy}")
    transport = RecordingTransport([
        tool_response(protocol, skill_call("scope", "owner")),
        tool_response(protocol, call("job", "agent", subagent_type="export", prompt="Export CSV.")),
        tool_response(protocol, command_call("cmd", "echo wrong > shell")),
        tool_response(protocol, write_call("save", "report", "csv")),
        text_response(protocol, "Finished."), text_response(protocol, "Done."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Delegate the export.")
    _, dispatch, *worker, final = transport.requests
    catalog = next(t["description"] for t in json.loads(dispatch.content)["tools"] if t["name"] == "agent")
    assert "- export:" in catalog and "- Explore:" not in catalog
    for request in worker:
        body = json.loads(request.content)
        assert body["model"] == "active"
        assert {t["name"] for t in body.get("tools", [])} == expected
    results = dict(result_pairs(protocol, worker[-1]))
    assert results["cmd"]["status"] == "error" and not Path("shell").exists()
    if "write_file" in expected:
        assert results["save"]["status"] == "success" and Path("report").read_text() == "csv"
    else:
        assert results["save"]["status"] == "error" and not Path("report").exists()
    assert b"Finished." in final.content


@pytest.mark.parametrize("denied", ["write_file, run_command", "write_file(**), run_command(*)"])
async def test_global_denials_hide_tools_but_a_path_exception_stays_usable(denied: str) -> None:
    install(Path(".replux/agents/export.md"),
            "name: export\ndescription: Export.\ntools: [write_file, run_command]")
    Path(".replux/permissions.yaml").write_text(f"deny: [{denied}]\n")
    Path(".replux/permissions.local.yaml").write_text("allow: [write_file(report)]\n")
    transport = RecordingTransport([
        tool_response("anthropic", call("job", "agent", subagent_type="export", prompt="Export.")),
        tool_response("anthropic", command_call("blocked", "echo wrong > output")),
        tool_response("anthropic", write_call("outside", "output", "wrong")),
        tool_response("anthropic", write_call("inside", "report", "csv")),
        text_response("anthropic", "Exported."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Export.")
    worker = transport.requests[-2]
    assert [t["name"] for t in json.loads(worker.content)["tools"]] == ["write_file"]
    results = dict(result_pairs("anthropic", worker))
    assert results["blocked"]["status"] == "error" and results["outside"]["error_code"] == "permission_denied"
    assert not Path("output").exists() and Path("report").read_text() == "csv"


@pytest.mark.parametrize(("name", "mode"), [("Explore", "inherit"), ("Plan", "inherit"), ("audit", "readOnly")])
async def test_read_only_role_keeps_command_checks_even_after_override(name: str, mode: str) -> None:
    install(Path(".replux/agents/override.md"),
            f"name: {name}\ndescription: Assess.\npermissionMode: {mode}\nmodel: auditor\nmaxSteps: 4",
            "Verify the export changes.")
    transport = RecordingTransport([
        tool_response("anthropic", call("job", "agent", subagent_type=name, prompt="Assess.")),
        tool_response("anthropic", write_call("save", "out", "wrong")), text_response("anthropic", "WAIT"),
        tool_response("anthropic", command_call("test", "pytest -q", purpose="Verify the export.")),
        tool_response("anthropic", command_call("cmd", "echo wrong > out")),
        text_response("anthropic", "No changes."), text_response("anthropic", "Done."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Assess the changes.")
    worker, final = transport.requests[-2:]
    body = json.loads(worker.content)
    assert body["model"] == "auditor" and b"Verify the export changes." in worker.content
    assert {t["name"] for t in body["tools"]} == {
        "read_file", "find_files", "search_content", "run_command", "compact_context",
    }
    assert [(key, result["status"]) for key, result in result_pairs("anthropic", worker)] == [
        ("save", "error"), ("test", "error"), ("cmd", "error"),
    ]
    assert not Path("out").exists() and b"No changes." in final.content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_inline_skill_changes_only_its_task_and_cannot_start_a_fork(protocol: str) -> None:
    package = Path.home() / ".replux/skills/summary"
    install(package / "SKILL.md",
            "name: summary\ndescription: Prepare data.\nscope: session\nmodel: formatter\n"
            "allowedTools: [read_file, write_file, format_csv, agent, request_user_input, request_plan_approval]",
            "Follow the private formatting procedure.")
    (package / "notes").write_text("CSV notes.")
    (package / "tool.json").write_text(json.dumps([tool_entry("format_csv", "format")]))
    install_script(package / "format", "print('Formatted CSV.')")
    install(Path(".replux/agents/export.md"), "name: export\ndescription: Export.\ndisallowedTools: [write_file]")
    install(Path(".replux/skills/recheck.md"),
            "name: recheck\ndescription: Check results.\nmode: fork\nhistory: recent\nrecentTurns: 1",
            "Review the previous turn.")
    transport = RecordingTransport([
        text_response(protocol, "Earlier finding."),
        tool_response(protocol, call("job", "agent", subagent_type="export", prompt="Export it.")),
        tool_response(protocol, skill_call("activate", "summary")),
        tool_response(protocol, read_call("notes", str(package / "notes")), call("format", "format_csv")),
        tool_response(protocol, skill_call("fork", "recheck")),
        tool_response(protocol, call("nested", "agent", subagent_type="Plan", prompt="Compare.")),
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        tool_response(protocol, call("plan", "request_plan_approval", plan="# Wrong")),
        tool_response(protocol, write_call("write", "wrong", "wrong")),
        text_response(protocol, "Exported."),
        tool_response(protocol, call("next", "agent", subagent_type="general-purpose", prompt="Check it.")),
        tool_response(protocol, call("stale", "format_csv")),
        text_response(protocol, "Checked."),
        tool_response(protocol, skill_call("direct", "recheck")),
        text_response(protocol, "Review finished."), text_response(protocol, "Done."),
    ])
    config = provider_config(protocol)
    async with create_agent(config, transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Gather context.")
        await complete_turn(agent, "Export, check and review.")
        assert not agent.active_skills
    _, parent, first, active, *_, report, dispatch, second, checked, resumed, fork, final = transport.requests
    loader = next(t for t in json.loads(first.content)["tools"] if t["name"] == "load_skill")
    assert "- summary:" in loader["description"] and "- recheck:" not in loader["description"]
    assert b"private formatting procedure." in active.content and json.loads(active.content)["model"] == "formatter"
    assert {t["name"] for t in json.loads(active.content)["tools"]} == {
        "load_skill", "read_file", "format_csv", "compact_context",
    }
    results = dict(result_pairs(protocol, report))
    assert "CSV notes." in results["notes"]["output"] and "Formatted CSV." in results["format"]["output"]
    assert all(results[key]["status"] == "error" for key in ("fork", "nested", "ask", "plan", "write"))
    assert not Path("wrong").exists() and dict(result_pairs(protocol, checked))["stale"]["status"] == "error"
    for request in (parent, dispatch, second, checked, resumed, fork, final):
        body = json.loads(request.content)
        assert body["model"] == config.model and b"private formatting procedure." not in request.content
        assert "format_csv" not in {t["name"] for t in body["tools"]}
    assert b"Earlier finding." in fork.content and b"Review the previous turn." in fork.content
    assert "Review finished." in dict(result_pairs(protocol, final))["direct"]["output"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_mcp_selection_and_temporary_approvals_belong_to_one_task(tmp_path: Path, protocol: str) -> None:
    log = tmp_path / "docs.jsonl"
    docs = catalog(log, {"name": "lookup", "inputSchema": {"type": "object"}},
                   {"name": "publish", "inputSchema": {"type": "object"}})
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}, protocol))
    install(Path(".replux/agents/fetch.md"), "name: fetch\ndescription: Fetch.\ndisallowedTools: [mcp__docs__publish]")
    install(Path(".replux/skills/local.md"), "name: local\ndescription: Check locally.\nallowedTools: [run_command]")
    Path(".replux/permissions.yaml").write_text("allow: [mcp__docs__lookup]\n")
    command = "echo proof >> checks"
    transport = RecordingTransport([
        tool_response(protocol, call("first", "agent", subagent_type="fetch", prompt="Fetch data.")),
        tool_response(protocol, load("load", "docs/lookup", "docs/publish")),
        tool_response(protocol, call("lookup", "mcp__docs__lookup", query="task-only")),
        tool_response(protocol, call("publish", "mcp__docs__publish")),
        tool_response(protocol, skill_call("local", "local")),
        tool_response(protocol, call("restricted", "mcp__docs__lookup", query="blocked")),
        tool_response(protocol, command_call("check", command)),
        tool_response(protocol, command_call("repeat", command)),
        text_response(protocol, "Found it."),
        tool_response(protocol, call("second", "agent", subagent_type="general-purpose", prompt="Verify data.")),
        tool_response(protocol, call("stale", "mcp__docs__lookup", query="stale")),
        tool_response(protocol, command_call("verify", command)),
        text_response(protocol, "Skipped."),
        tool_response(protocol, command_call("parent", command)), text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Fetch and verify.", check="allow_session", verify="deny", parent="deny")
        assert agent.mcp_servers["docs"].loaded == ()
    requests = [e for e in events if isinstance(e, PermissionRequested)]
    assert [e.task.role.name if e.task else None for e in requests] == ["fetch", "general-purpose", None]
    assert Path("checks").read_text() == "proof\nproof\n"
    assert [r["params"]["name"] for r in records(log) if r.get("method") == "tools/call"] == ["lookup"]
    parent, selecting, loaded, *_, report, dispatch, second, _, checked, resumed, final = transport.requests
    assert b"docs/lookup" in selecting.content and b"docs/publish" not in selecting.content
    assert dict(result_pairs(protocol, loaded))["load"]["details"]["unavailable"] == ["docs/publish"]
    results = dict(result_pairs(protocol, report))
    assert "task-only" in results["lookup"]["output"] and results["publish"]["status"] == "error"
    assert results["restricted"]["status"] == "error"
    assert {t["name"] for t in json.loads(report.content)["tools"]} == {"load_skill", "run_command", "compact_context"}
    assert dict(result_pairs(protocol, checked))["stale"]["status"] == "error"
    for request in (parent, dispatch, second, checked, resumed, final):
        assert "mcp__docs__lookup" not in {t["name"] for t in json.loads(request.content)["tools"]}
        assert b"docs/publish" in request.content and b"task-only" not in request.content


async def test_task_reports_mcp_failure_without_replaying_server_data(tmp_path: Path) -> None:
    config = result_config(tmp_path, "anthropic", page={
        "isError": True, "content": [{"type": "text", "text": "Unknown page.\nRaw server trace."}],
        "structuredContent": {"page": "private details"},
    })
    transport = RecordingTransport([
        tool_response("anthropic", call("job", "agent", subagent_type="general-purpose", prompt="Check docs.")),
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("lookup", LOOKUP, key="page")),
        text_response("anthropic", "No results."), text_response("anthropic", "Done."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Check docs.", lookup="allow_once")
    worker, parent = transport.requests[-2:]
    assert b"private details" in worker.content and b"Raw server trace." in worker.content
    report = dict(result_pairs("anthropic", parent))["job"]["output"]
    assert "mcp_tool_error" in report and "Unknown page." in report
    assert "private details" not in report and "Raw server trace." not in report


async def test_loading_in_a_task_rearms_mcp_reconnect_without_selecting_for_the_parent(tmp_path: Path) -> None:
    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "outcomes")}))
    install(Path(".replux/agents/retry.md"), "name: retry\ndescription: Check again.")
    transport = RecordingTransport([])
    async with create_agent(config, transport=transport) as agent:
        for role in ("general-purpose", "retry"):
            transport.enqueue(
                tool_response("anthropic", call(role, "agent", subagent_type=role, prompt="Look up.")),
                tool_response("anthropic", load("load", "docs/lookup")),
                tool_response("anthropic", call("lookup", LOOKUP, query="disconnect")),
                text_response("anthropic", "Disconnected."), text_response("anthropic", "Skipped."),
            )
            await complete_turn(agent, "Check docs.", lookup="allow_once")
            await wait_for_state(agent, "docs", "ready")
            assert not agent.mcp_servers["docs"].loaded
    assert sum(r.get("method") == "tools/call" for r in records(log)) == 2
