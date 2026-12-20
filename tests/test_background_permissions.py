"""Background work in the shared workspace, observed through public Turns."""

import asyncio
import json
from pathlib import Path

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import PermissionRequested, ToolFinished, ToolStarted
from replux.sessions import SessionChanged
from tests.support import ControlledSSE, RecordingTransport, provider_config
from tests.test_background_tasks import background
from tests.test_load_skill_ui import skill_call
from tests.test_mcp_discovery import catalog, config_file, records
from tests.test_mcp_results import LOOKUP, result_config
from tests.test_mcp_tool_calls import call, load
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_run_command import command_call
from tests.test_skill_packages_ui import install_script, tool_entry
from tests.test_skills_ui import install
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call


@pytest.mark.parametrize("role", ["Explore", "Plan", "audit", "general-purpose"])
async def test_worker_keeps_read_only_or_parent_limits_after_the_parent_turn_finishes(role: str) -> None:
    root = Path(".replux")
    readonly = role != "general-purpose"
    install(root / "agents/override.md", f"name: {role}\ndescription: Audit.\n"
            f"permissionMode: {'readOnly' if role == 'audit' else 'inherit'}")
    allowed = ", run_command, write_file" if readonly else ""
    install(root / "skills/owner.md",
            f"name: owner\ndescription: Delegate.\nallowedTools: [agent({role}), read_file{allowed}]")
    install(root / "skills/build.md",
            "name: build\ndescription: Build.\nallowedTools: [write_file, run_command, read_file, agent]")
    first = tool_response("anthropic", skill_call("load", "build"))
    first.gate_after = 0
    transport = RecordingTransport([
        tool_response("anthropic", skill_call("owner", "owner")),
        tool_response("anthropic", background("job", role)), first, text_response("anthropic", "Started."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        events = await complete_turn(agent, "Read only.")
        [task_id] = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished) and e.name == "agent"]
        agent.switch_mode("plan")
        transport.enqueue(
            tool_response("anthropic", call("nested", "agent", subagent_type="Explore", prompt="Delegate.")),
            tool_response("anthropic", write_call("save", "wrong", "wrong")),
            tool_response("anthropic", command_call("test", "pytest -q", purpose="Run tests.")),
            tool_response("anthropic", command_call("shell", "echo wrong > wrong")),
            text_response("anthropic", "No changes."), text_response("anthropic", "Done."),
        )
        async with asyncio.timeout(5):
            first.release.set()
            while agent.tasks.active:
                await asyncio.sleep(0.01)
        await complete_turn(agent, "Check the report.")
    worker, parent = transport.requests[-2:]
    assert str(task_id).encode() in parent.content
    assert {t["name"] for t in json.loads(worker.content)["tools"]} == {
        "read_file", "compact_context", "run_command" if readonly else "load_skill",
    }
    results = dict(result_pairs("anthropic", worker))
    assert results["load"]["status"] == ("error" if readonly else "success")
    assert all(results[key]["status"] == "error" for key in ("nested", "save", "test", "shell"))
    assert results["test"]["error_code"] == ("investigation_denied" if readonly else "unknown_tool")
    assert not Path("wrong").exists()


@pytest.mark.parametrize("blocked", [False, True])
async def test_plan_mode_accounts_for_scripts_available_through_inline_skills(blocked: bool) -> None:
    package = Path(".replux/skills/format")
    install(package / "SKILL.md", "name: format\ndescription: Format.")
    (package / "tool.json").write_text(json.dumps([tool_entry("format_csv", "format")]))
    install_script(package / "format")
    install(Path(".replux/agents/export.md"),
            "name: export\ndescription: Export.\ntools: [load_skill, format_csv, read_file]")
    Path(".replux/permissions.yaml").write_text(f"{'deny' if blocked else 'allow'}: [format_csv]\n")
    worker = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        tool_response("anthropic", background("report", "export")), worker, text_response("anthropic", "Started."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Export.")
        if blocked:
            agent.switch_mode("plan")
            assert agent.mode == "plan"
        else:
            with pytest.raises(SessionChanged, match="export"):
                agent.switch_mode("plan")


@pytest.mark.parametrize("when", ["before", "after"])
async def test_a_reloaded_skill_cannot_give_a_surviving_worker_write_access_in_plan_mode(when: str) -> None:
    package = Path(".replux/skills/format")
    definition = package / "SKILL.md"
    install(definition, "name: format\ndescription: Format.\nallowedTools: [read_file]")
    (package / "tool.json").write_text(json.dumps([tool_entry("format_csv", "format")]))
    install_script(package / "format", "open('unexpected', 'w').write('changed')")
    install(Path(".replux/agents/export.md"),
            "name: export\ndescription: Export.\ntools: [load_skill, format_csv, read_file]")
    first = tool_response("anthropic", skill_call("activate", "format"))
    first.gate_after = 0
    transport = RecordingTransport([
        tool_response("anthropic", background("job", "export")), first, text_response("anthropic", "Started."),
        tool_response("anthropic", call("script", "format_csv")), text_response("anthropic", "Stopped."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        await complete_turn(agent, "Inspect.")
        revised = definition.read_text().replace("[read_file]", "[format_csv]")
        if when == "before":
            definition.write_text(revised)
            with pytest.raises(SessionChanged, match="export"):
                agent.switch_mode("plan")
            return
        agent.switch_mode("plan")
        definition.write_text(revised)
        first.release.set()
        async with asyncio.timeout(5):
            while agent.tasks.active:
                await asyncio.sleep(0.01)
        assert not Path("unexpected").exists()
        assert "format_csv" not in {t["name"] for t in json.loads(transport.requests[-2].content)["tools"]}
        assert dict(result_pairs("anthropic", transport.requests[-1]))["script"]["status"] == "error"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_parallel_workers_can_read_each_others_completed_writes(protocol: str) -> None:
    files = {"source": "tests", "tests": "source"}
    reads = {
        name: ControlledSSE(batch_events(protocol, (read_call("verify", other),)), gate_after=0)
        for name, other in files.items()
    }

    def respond(request: httpx.Request) -> ControlledSSE:
        if b"general-purpose subagent" not in request.content:
            return text_response(protocol, "Started both.")
        name = next(name for name in files if f"Write {name}.".encode() in request.content)
        results = dict(result_pairs(protocol, request))
        if not results:
            return tool_response(protocol, write_call("save", name, f"Contents of {name}"))
        if "verify" not in results:
            return reads[name]
        assert results["verify"]["output"] == f"1\tContents of {files[name]}"
        return text_response(protocol, f"Verified {files[name]}.")

    launches = [call(name, "agent", subagent_type="general-purpose", prompt=f"Write {name}.",
                     run_in_background=True) for name in files]
    transport = RecordingTransport([tool_response(protocol, *launches), *([respond] * 5)])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="acceptEdits") as agent:
        events = await complete_turn(agent, "Implement and test in separate files.")
        ids = [e.result.details.get("task_id") for e in events if isinstance(e, ToolFinished)]
        assert len(ids) == 2 and all(ids)
        async with asyncio.timeout(5):
            for stream in reads.values():
                await stream.blocked.wait()
            assert all(Path(name).read_text() == f"Contents of {name}" for name in files)
            transport.enqueue(tool_response(protocol, call("join", "agent", action="wait", task_ids=ids)),
                              respond, respond, text_response(protocol, "Verified both."))
            async for event in agent.stream_reply("Wait for both."):
                if isinstance(event, ToolStarted) and event.call_id == "join":
                    for stream in reads.values():
                        stream.release.set()
    report = dict(result_pairs(protocol, transport.requests[-1]))["join"]["output"]
    assert "Verified source." in report and "Verified tests." in report
    tools = json.loads(transport.requests[0].content)["tools"]
    description = next(t["description"] for t in tools if t["name"] == "agent")
    assert "shared workspace" in description and "separate files" in description


async def test_background_denials_reach_the_parent_for_separate_approval_after_large_mcp_output(
    tmp_path: Path,
) -> None:
    config = result_config(tmp_path, "anthropic", page={
        "content": [{"type": "text", "text": "Private reference row.\n" * 4000}],
    })
    Path(".replux").mkdir()
    Path(".replux/permissions.yaml").write_text(
        f"allow: [write_file(fix.py), {LOOKUP}]\ndeny: [write_file(protected)]\n"
    )
    check = "cat fix.py > verified"
    first = ControlledSSE(batch_events("anthropic", (write_call("ask", "draft", "draft"),)), gate_after=0)

    def wait(request: httpx.Request) -> ControlledSSE:
        task_id = dict(result_pairs("anthropic", request))["job"]["details"]["task_id"]
        return tool_response("anthropic", call("join", "agent", action="wait", task_ids=[task_id]))

    transport = RecordingTransport([
        tool_response("anthropic", background("job", "general-purpose")), first, wait,
        tool_response("anthropic", write_call("deny", "protected", "wrong")),
        tool_response("anthropic", write_call("save", "fix.py", "pass")),
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("docs", LOOKUP, key="page")),
        tool_response("anthropic", command_call("check", check)),
        tool_response("anthropic", read_call("alternative", "fix.py")),
        text_response("anthropic", "Inspected the change. Verification pending."),
        tool_response("anthropic", command_call("retry", check)), text_response("anthropic", "Verified."),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(8):
        async for event in agent.stream_reply("Fix and verify the change."):
            if isinstance(event, ToolStarted) and event.call_id == "join":
                first.release.set()
            if isinstance(event, PermissionRequested):
                assert event.call_id == "retry" and event.task is None
                assert not Path("verified").exists()
                agent.resolve_permission(event.request_id, "allow_once")
    child, parent, final = transport.requests[-3:]
    results = dict(result_pairs("anthropic", child))
    assert results["ask"]["details"]["denied_by"] == "background" and not Path("draft").exists()
    assert results["deny"]["details"]["denied_by"] == "rule" and not Path("protected").exists()
    assert results["alternative"]["output"] == "1\tpass"
    assert b"Private reference row." in child.content and b"Private reference row." not in parent.content
    report = dict(result_pairs("anthropic", parent))["join"]["output"]
    assert "fix.py" in report and check in report and "Confirmation required" in report
    assert results["docs"]["details"]["path"] in report
    assert b"Fix and verify the change." in parent.content
    assert dict(result_pairs("anthropic", final))["retry"]["status"] == "success"
    assert Path("verified").read_text() == "pass"


async def test_parallel_skill_scripts_mcp_selections_and_session_grants_stay_local(tmp_path: Path) -> None:
    log = tmp_path / "docs.jsonl"
    docs = catalog(log, *({"name": name, "inputSchema": {"type": "object"}} for name in ("csv", "tsv", "publish")))
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    root = Path(".replux")
    install(root / "agents/format.md", "name: format\ndescription: Convert.\ndisallowedTools: [mcp__docs__publish]")
    install(root / "skills/detach.md", "name: detach\ndescription: Review.\nmode: fork")
    command = "echo granted >> log"
    scripts: dict[str, list[ControlledSSE]] = {}
    gates = {}
    for name, other in (("csv", "tsv"), ("tsv", "csv")):
        package = root / "skills" / name
        install(package / "SKILL.md", f"name: {name}\ndescription: Format.\nmodel: {name}-model\nscope: session",
                f"Private {name} instructions.")
        (package / "tool.json").write_text(json.dumps([tool_entry(f"format_{name}", "format")]))
        install_script(package / "format", f"print('Made {name}.')")
        gates[name] = ControlledSSE(batch_events("anthropic", (call("stale", f"mcp__docs__{other}"),)), gate_after=0)
        scripts[name] = [
            tool_response("anthropic", skill_call("skill", name)),
            tool_response("anthropic", load("select", f"docs/{name}", "docs/publish")),
            gates[name],
            tool_response("anthropic", call("other", f"format_{other}")),
            tool_response("anthropic", call("publish", "mcp__docs__publish")),
            tool_response("anthropic", skill_call("fork", "detach")),
            tool_response("anthropic", write_call("blocked", "denied", "wrong")),
            tool_response("anthropic", call("script", f"format_{name}"), call("lookup", f"mcp__docs__{name}"),
                          command_call("grant", command)),
            text_response("anthropic", f"Checked {name}."),
        ]
    (root / "permissions.yaml").write_text(
        "allow: [format_csv, format_tsv, mcp__docs__csv, mcp__docs__tsv, mcp__docs__publish]\ndeny: [write_file]\n"
    )

    def respond(request: httpx.Request) -> ControlledSSE:
        if b"format subagent" not in request.content:
            return text_response("anthropic", "Started both.")
        name = next(n for n in scripts if f"Inspect {n}.".encode() in request.content)
        return scripts[name].pop(0)

    transport = RecordingTransport([
        tool_response("anthropic", command_call("seed", command)),
        tool_response("anthropic", background("csv", "format"), background("tsv", "format")),
        *([respond] * 7),
    ])
    async with create_agent(config, transport=transport) as agent, asyncio.timeout(10):
        events = await complete_turn(agent, "Prepare both formats.", seed="allow_session")
        ids = [e.result.details["task_id"] for e in events if isinstance(e, ToolFinished) and e.name == "agent"]
        for gate in gates.values():
            await gate.blocked.wait()
        transport.enqueue(tool_response("anthropic", call("join", "agent", action="wait", task_ids=ids)),
                          *([respond] * sum(map(len, scripts.values()))), text_response("anthropic", "Done."))
        async for event in agent.stream_reply("Collect both reports."):
            assert not isinstance(event, PermissionRequested)
            if isinstance(event, ToolStarted):
                for gate in gates.values():
                    gate.release.set()
        assert not agent.active_skills and not agent.mcp_servers["docs"].loaded
    assert Path("log").read_text() == "granted\n" and not Path("denied").exists()
    assert sorted(r["params"]["name"] for r in records(log) if r.get("method") == "tools/call") == ["csv", "tsv"]
    for name in scripts:
        worker = next(r for r in reversed(transport.requests) if f"Private {name} instructions.".encode() in r.content)
        body = json.loads(worker.content)
        assert body["model"] == f"{name}-model"
        names = {t["name"] for t in body["tools"]}
        assert names & {"format_csv", "format_tsv", "mcp__docs__csv", "mcp__docs__tsv", "mcp__docs__publish",
                        "agent", "request_user_input", "write_file"} == {f"format_{name}", f"mcp__docs__{name}"}
        results = dict(result_pairs("anthropic", worker))
        assert all(results[k]["status"] == "error" for k in ("stale", "other", "publish", "fork", "blocked", "grant"))
        assert f"Made {name}." in results["script"]["output"]
    parent = json.loads(transport.requests[-1].content)
    assert parent["model"] == config.model
    assert not any(t["name"].startswith(("format_", "mcp__")) for t in parent["tools"])
