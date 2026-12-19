"""Directory Skill packages, on-demand resource reads, exclusive script tools, and unmodified tdd."""

import asyncio
import json
from pathlib import Path
import shutil
import sys

import httpx2 as httpx
import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.config import load_config
from replux.events import ToolFinished, TurnFinished
from replux.skills import ActivateSkill
from replux.tools import skill_tool
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, request_messages
from tests.test_load_skill_ui import skill_call
from tests.test_mcp_discovery import config_file, server
from tests.test_mcp_tool_calls import call
from tests.test_mcp_ui import wait_for_approval
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_run_command import command_call, process_state, wait_for_text
from tests.test_sessions_ui import submit
from tests.test_skills_ui import install, workspace as workspace
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


def install_script(path: Path, body: str = "import sys\nprint(sys.stdin.read())\n", *, executable: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755 if executable else 0o644)
    return path


def tool_entry(
    name: str,
    script: str,
    *,
    description: str = "Run package helper.",
    input_schema: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "name": name,
        "description": description,
        "input_schema": input_schema if input_schema is not None else {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "additionalProperties": False,
        },
        "script": script,
    }


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_active_outside_packages_allow_on_demand_reads_without_adding_write_access(
    workspace: Path, protocol: str,
) -> None:
    user_pkg = Path.home() / ".agents/skills/user-guide"
    install(
        user_pkg / "SKILL.md",
        "name: user-guide\ndescription: Read package references on demand.",
        "Consult [sibling.md](sibling.md) and [references/deep.md](references/deep.md) when needed.",
    )
    (user_pkg / "sibling.md").write_text("User sibling reference.\n", encoding="utf-8")
    (user_pkg / "references").mkdir()
    (user_pkg / "references/deep.md").write_text("User nested reference.\n", encoding="utf-8")

    sibling_pkg = Path.home() / ".agents/skills/other-guide"
    install(sibling_pkg / "SKILL.md", "name: other-guide\ndescription: Inactive package.", "Inactive body.")
    (sibling_pkg / "secret.md").write_text("Inactive sibling secret.\n", encoding="utf-8")

    ancestor_pkg = workspace / ".agents/skills/ancestor-guide"
    install(
        ancestor_pkg / "SKILL.md",
        "name: ancestor-guide\ndescription: Ancestor package with session scope.\nscope: session",
        "Check [notes.md](notes.md) and [templates/check.txt](templates/check.txt).",
    )
    (ancestor_pkg / "notes.md").write_text("Ancestor sibling note.\n", encoding="utf-8")
    (ancestor_pkg / "templates").mkdir()
    (ancestor_pkg / "templates/check.txt").write_text("Ancestor template.\n", encoding="utf-8")

    transport = RecordingTransport([
        # Turn 1 (inactive): reading outside package files is denied by path_sandbox.
        tool_response(
            protocol,
            read_call("pre_user", str(user_pkg / "sibling.md")),
            read_call("pre_ancestor", str(ancestor_pkg / "notes.md")),
        ),
        text_response(protocol, "Blocked before activation."),
        # Turn 2: load user-guide, read sibling + nested files, search/find, fail write/edit/cwd/inactive read.
        tool_response(protocol, skill_call("load_user", "user-guide")),
        tool_response(
            protocol,
            read_call("read_sibling", str(user_pkg / "sibling.md")),
            read_call("read_nested", str(user_pkg / "references/deep.md")),
            call("find_pkg", "find_files", pattern="*.md", path=str(user_pkg)),
            call("search_pkg", "search_content", pattern="User nested", path=str(user_pkg)),
        ),
        tool_response(protocol, write_call("write_pkg", str(user_pkg / "injected.md"), "nope")),
        tool_response(
            protocol,
            call(
                "edit_pkg", "edit_file", path=str(user_pkg / "sibling.md"),
                edits=[{"old_text": "User sibling", "new_text": "Changed"}],
            ),
        ),
        tool_response(protocol, command_call("cwd_pkg", "pwd", cwd=str(user_pkg))),
        tool_response(protocol, read_call("read_inactive", str(sibling_pkg / "secret.md"))),
        text_response(protocol, "Used user-guide."),
        # Turn 3 (after Turn 2 released user-guide): user-guide read is denied again.
        tool_response(protocol, read_call("post_user", str(user_pkg / "sibling.md"))),
        text_response(protocol, "User-guide read revoked."),
        # Turn 4: activate session-scoped ancestor package, read files, fail write.
        tool_response(
            protocol,
            read_call("read_anc_sib", str(ancestor_pkg / "notes.md")),
            read_call("read_anc_sub", str(ancestor_pkg / "templates/check.txt")),
        ),
        tool_response(protocol, write_call("write_anc", str(ancestor_pkg / "new.txt"), "nope")),
        text_response(protocol, "Ancestor active."),
        # Turn 5: session-scoped ancestor stays readable in next Turn.
        tool_response(protocol, read_call("still_anc", str(ancestor_pkg / "notes.md"))),
        text_response(protocol, "Still readable."),
        # Turn 6 (after /skill off ancestor-guide): ancestor read is revoked.
        tool_response(protocol, read_call("revoked_anc", str(ancestor_pkg / "notes.md"))),
        text_response(protocol, "Ancestor revoked."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(130, 44)) as pilot:
        await submit(app, pilot, "Try reading packages early.")
        await submit(app, pilot, "Run user-guide.")
        await submit(app, pilot, "Try reading user-guide after release.")
        await submit(app, pilot, "/ancestor-guide")
        await submit(app, pilot, "Read ancestor again.")
        await submit(app, pilot, "/skill off ancestor-guide")
        await submit(app, pilot, "Try reading ancestor after off.")

    requests = transport.requests
    # Before activation, neither package docs nor contents are pre-read into the prompt.
    assert b"User sibling reference." not in requests[0].content
    assert b"User nested reference." not in requests[0].content
    assert b"Ancestor sibling note." not in requests[0].content

    pre = dict(result_pairs(protocol, requests[1]))
    assert pre["pre_user"]["error_code"] == "permission_denied"
    assert pre["pre_user"]["details"]["denied_by"] == "path_sandbox"
    assert pre["pre_ancestor"]["error_code"] == "permission_denied"
    assert pre["pre_ancestor"]["details"]["denied_by"] == "path_sandbox"

    # Activation message identifies the package directory without pre-reading docs.
    user_active = requests[3]
    [prompt] = [
        item["content"] for item in request_messages(protocol, user_active)
        if isinstance(item.get("content"), str) and "Active Skill: user-guide" in item["content"]
    ]
    assert f"Package directory: {user_pkg}" in prompt
    assert b"User sibling reference." not in user_active.content
    assert b"User nested reference." not in user_active.content

    # All four read operations inside active user package succeed; writes and inactive reads fail.
    user_final = dict(result_pairs(protocol, requests[8]))
    assert user_final["read_sibling"]["status"] == "success"
    assert "User sibling reference." in user_final["read_sibling"]["output"]
    assert user_final["read_nested"]["status"] == "success"
    assert "User nested reference." in user_final["read_nested"]["output"]
    assert user_final["find_pkg"]["status"] == "success"
    assert "sibling.md" in user_final["find_pkg"]["output"] and "references/deep.md" in user_final["find_pkg"]["output"]
    assert user_final["search_pkg"]["status"] == "success"
    assert "User nested reference." in user_final["search_pkg"]["output"]

    for denied_id in ("write_pkg", "edit_pkg", "cwd_pkg", "read_inactive"):
        assert user_final[denied_id]["error_code"] == "permission_denied"
        assert user_final[denied_id]["details"]["denied_by"] == "path_sandbox"
    assert not (user_pkg / "injected.md").exists()
    assert (user_pkg / "sibling.md").read_text(encoding="utf-8") == "User sibling reference.\n"

    # After Turn 2 releases user-guide, reading it fails again.
    post_user = dict(result_pairs(protocol, requests[10]))
    assert post_user["post_user"]["error_code"] == "permission_denied"
    assert post_user["post_user"]["details"]["denied_by"] == "path_sandbox"

    # Session-scoped ancestor package: readable across turns, never writable, revoked on /skill off.
    anc_turn1 = dict(result_pairs(protocol, requests[13]))
    assert anc_turn1["read_anc_sib"]["status"] == "success"
    assert "Ancestor sibling note." in anc_turn1["read_anc_sib"]["output"]
    assert anc_turn1["read_anc_sub"]["status"] == "success"
    assert "Ancestor template." in anc_turn1["read_anc_sub"]["output"]
    assert anc_turn1["write_anc"]["error_code"] == "permission_denied"
    assert anc_turn1["write_anc"]["details"]["denied_by"] == "path_sandbox"
    assert not (ancestor_pkg / "new.txt").exists()

    anc_turn2 = dict(result_pairs(protocol, requests[15]))
    assert anc_turn2["still_anc"]["status"] == "success"
    assert "Ancestor sibling note." in anc_turn2["still_anc"]["output"]

    anc_revoked = dict(result_pairs(protocol, requests[17]))
    assert anc_revoked["revoked_anc"]["error_code"] == "permission_denied"
    assert anc_revoked["revoked_anc"]["details"]["denied_by"] == "path_sandbox"


async def test_tool_manifest_recognizes_own_dependencies_and_ignores_undeclared_scripts(workspace: Path) -> None:
    package = workspace / ".agents/skills/toolkit"
    install(
        package / "SKILL.md",
        "name: toolkit\ndescription: Run toolkit helpers.\nallowedTools: [read_file, first_tool]",
        "Use first_tool when needed.",
    )
    install_script(package / "scripts/first.py")
    install_script(package / "scripts/second.py")
    install_script(package / "scripts/unlisted.py")
    (package / "tool.json").write_text(json.dumps([
        tool_entry("first_tool", "scripts/first.py", description="First helper."),
        tool_entry("second_tool", "scripts/second.py", description="Second helper."),
    ]), encoding="utf-8")

    # Another Skill cannot reference toolkit's private tool as a known dependency.
    install(
        workspace / ".replux/skills/other.md",
        "name: other\ndescription: Wrong dependency.\nallowedTools: [first_tool]",
        "Should fail scan.",
    )
    # A package with scripts but no tool.json registers no exclusive tools.
    plain = workspace / ".agents/skills/plain"
    install(plain / "SKILL.md", "name: plain\ndescription: Plain scripts only.", "Plain body.")
    install_script(plain / "scripts/only_resource.py")

    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(150, 44)) as pilot:
        startup = screen_text(app)
        assert "other.md" in startup and "first_tool" in startup
        assert "toolkit/SKILL.md" not in startup and "plain/SKILL.md" not in startup

        await submit(app, pilot, "/skill info toolkit")
        info = screen_text(app)
        assert "toolkit · available" in info
        assert "first_tool" in info and "second_tool" in info
        assert "scripts/first.py" in info and "scripts/second.py" in info
        assert "unlisted.py" not in info

        await submit(app, pilot, "/skill info plain")
        plain_info = screen_text(app)
        assert "plain · available" in plain_info
        assert "only_resource.py" not in plain_info
        assert not transport.requests


@pytest.mark.parametrize(("raw_manifest", "expected_fragment"), [
    ("[", "JSON"),
    ('{"name": "only_obj"}', "array"),
    ('["not-an-object"]', "object"),
    ('[{"name": "dup_key", "name": "dup_key", "description": "x", "input_schema": {"type": "object"}, "script": "run.py"}]', "duplicate"),
    ('[{"description": "Missing name.", "input_schema": {"type": "object"}, "script": "run.py"}]', "name"),
    ('[{"name": "bad name", "description": "Bad name.", "input_schema": {"type": "object"}, "script": "run.py"}]', "name"),
    ('[{"name": "no_desc", "description": "  ", "input_schema": {"type": "object"}, "script": "run.py"}]', "description"),
    ('[{"name": "extra", "description": "Extra.", "input_schema": {"type": "object"}, "script": "run.py", "unknown": 1}]', "unknown"),
    ('[{"name": "bad_schema", "description": "Bad schema.", "input_schema": {"type": "string"}, "script": "run.py"}]', "object"),
    ('[{"name": "bad_ref", "description": "Bad ref.", "input_schema": {"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}}, "script": "run.py"}]', "$ref"),
    ('[{"name": "dup", "description": "One.", "input_schema": {"type": "object"}, "script": "run.py"}, {"name": "dup", "description": "Two.", "input_schema": {"type": "object"}, "script": "run.py"}]', "duplicate"),
    ('[{"name": "abs_script", "description": "Abs.", "input_schema": {"type": "object"}, "script": "/bin/sh"}]', "relative"),
    ('[{"name": "esc_script", "description": "Escape.", "input_schema": {"type": "object"}, "script": "../outside.py"}]', "inside"),
    ('[{"name": "missing_script", "description": "Missing.", "input_schema": {"type": "object"}, "script": "scripts/missing.py"}]', "missing.py"),
    ('[{"name": "dir_script", "description": "Dir.", "input_schema": {"type": "object"}, "script": "scripts"}]', "regular file"),
    ('[{"name": "no_exec", "description": "No exec.", "input_schema": {"type": "object"}, "script": "scripts/nonexec.py"}]', "executable"),
    ('[{"name": "read_file", "description": "Conflict.", "input_schema": {"type": "object"}, "script": "run.py"}]', "read_file"),
    ('[{"name": "investigate", "description": "Conflict.", "input_schema": {"type": "object"}, "script": "run.py"}]', "investigate"),
    ('[{"name": "load_skill", "description": "Conflict.", "input_schema": {"type": "object"}, "script": "run.py"}]', "load_skill"),
])
async def test_invalid_tool_manifest_diagnoses_error_and_blocks_lower_priority_fallback(
    workspace: Path, raw_manifest: str, expected_fragment: str,
) -> None:
    outside = workspace.parent / "outside.py"
    install_script(outside)
    broken_pkg = workspace / ".agents/skills/deploy"
    install(broken_pkg / "SKILL.md", "name: deploy\ndescription: Broken package.", "Project body.")
    install_script(broken_pkg / "run.py")
    install_script(broken_pkg / "scripts/nonexec.py", executable=False)
    (broken_pkg / "tool.json").write_text(raw_manifest, encoding="utf-8")

    # Lower-priority valid user Skill with the same name must NOT take over.
    install(Path.home() / ".replux/skills/deploy.md", "name: deploy\ndescription: User fallback.", "User body.")
    # Neighboring Skill remains usable.
    install(workspace / ".replux/skills/healthy.md", "name: healthy\ndescription: Healthy skill.", "Healthy body.")

    transport = RecordingTransport(text_response("anthropic", "Healthy ok."))
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(160, 44)) as pilot:
        startup = screen_text(app)
        assert "tool.json" in startup and expected_fragment.lower() in startup.lower()

        await submit(app, pilot, "/deploy")
        assert not transport.requests
        assert expected_fragment.lower() in screen_text(app).lower()

        await submit(app, pilot, "/healthy")
        assert len(transport.requests) == 1 and "Healthy ok." in screen_text(app)


async def test_tool_manifest_rejects_symlink_escape_and_mcp_name_collision(
    workspace: Path, tmp_path: Path,
) -> None:
    outside = tmp_path / "outside_tool.py"
    install_script(outside)
    sym_pkg = workspace / ".agents/skills/sym-escape"
    install(sym_pkg / "SKILL.md", "name: sym-escape\ndescription: Symlink escape.", "Body.")
    (sym_pkg / "link.py").symlink_to(outside)
    (sym_pkg / "tool.json").write_text(json.dumps([tool_entry("escaped", "link.py")]), encoding="utf-8")

    mcp_pkg = workspace / ".agents/skills/mcp-clash"
    install(mcp_pkg / "SKILL.md", "name: mcp-clash\ndescription: Clashes with MCP.", "Body.")
    install_script(mcp_pkg / "run.py")
    (mcp_pkg / "tool.json").write_text(json.dumps([tool_entry("mcp__docs__lookup", "run.py")]), encoding="utf-8")

    log = tmp_path / "docs"
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(log, "pages")}, "anthropic"))
    transport = RecordingTransport([])
    app = RepluxApp(create_agent(config, transport=transport), model="test")
    async with app.run_test(size=(160, 48)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        screen = screen_text(app)
        assert "sym-escape" in screen and "inside" in screen.lower()
        assert "mcp-clash" in screen and "mcp__docs__lookup" in screen
        await submit(app, pilot, "/sym-escape")
        await submit(app, pilot, "/mcp-clash")
        assert not transport.requests


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_exclusive_tools_appear_only_while_active_and_allowed_and_revoke_after_turn(
    workspace: Path, protocol: str,
) -> None:
    user_pkg = Path.home() / ".agents/skills/builder"
    install(user_pkg / "SKILL.md", "name: builder\ndescription: Build workspace artifacts.", "Use emit_info or write_note.")
    install_script(
        user_pkg / "scripts/emit_info.py",
        "import json, os, pathlib, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "pathlib.Path('emit-ran.txt').write_text(f\"{payload['label']}:{payload['count']}\", encoding='utf-8')\n"
        "print(json.dumps({'cwd': os.getcwd(), 'received': payload}))\n",
    )
    install_script(
        user_pkg / "scripts/write_note.py",
        "import pathlib, sys\n"
        "pathlib.Path('note-ran.txt').write_text(sys.stdin.read(), encoding='utf-8')\n"
        "print('note written')\n",
    )
    install_script(user_pkg / "scripts/ignored.py", "print('never registered')\n")
    (user_pkg / "tool.json").write_text(json.dumps([
        tool_entry(
            "emit_info", "scripts/emit_info.py", description="Emit workspace info.",
            input_schema={
                "type": "object",
                "properties": {"label": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["label", "count"],
                "additionalProperties": False,
            },
        ),
        tool_entry(
            "write_note", "scripts/write_note.py", description="Write a note.",
            input_schema={"type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"]},
        ),
    ]), encoding="utf-8")

    install(
        workspace / ".replux/skills/narrow.md",
        "name: narrow\ndescription: Keep only read_file.\nallowedTools: [read_file]",
        "Narrow active tools.",
    )
    session_pkg = workspace / ".agents/skills/keeper"
    install(
        session_pkg / "SKILL.md",
        "name: keeper\ndescription: Session tool keeper.\nscope: session\nallowedTools: [read_file, keep_tool]",
        "Keep running keep_tool.",
    )
    install_script(
        session_pkg / "scripts/keep.py",
        "import pathlib, sys\n"
        "pathlib.Path('keep-log.txt').open('a', encoding='utf-8').write(sys.stdin.read() + '\\n')\n"
        "print('v1-ok')\n",
    )
    (session_pkg / "tool.json").write_text(json.dumps([
        tool_entry("keep_tool", "scripts/keep.py", description="Keeper v1."),
    ]), encoding="utf-8")

    transport = RecordingTransport([
        # Turn 1 (inactive): emit_info unavailable.
        tool_response(protocol, call("before", "emit_info", label="early", count=1)),
        text_response(protocol, "Unavailable before load."),
        # Turn 2: load builder, call emit_info, load narrow, try write_note (blocked).
        tool_response(protocol, skill_call("load_builder", "builder")),
        tool_response(protocol, call("run_emit", "emit_info", label="alpha", count=2)),
        tool_response(protocol, skill_call("load_narrow", "narrow")),
        tool_response(protocol, call("blocked_note", "write_note", body="secret")),
        text_response(protocol, "Builder done."),
        # Turn 3 (after Turn 2 released builder): emit_info revoked.
        tool_response(protocol, call("after", "emit_info", label="late", count=3)),
        text_response(protocol, "Revoked after turn."),
        # Turn 4: manual /keeper (session scope), call keep_tool.
        tool_response(protocol, call("keep1", "keep_tool", text="first")),
        text_response(protocol, "Keeper active."),
        # Turn 5 (after editing tool.json and /skill reload): active snapshot keeps v1.
        tool_response(protocol, call("keep2", "keep_tool", text="second")),
        text_response(protocol, "Keeper snapshot held."),
        # Turn 6 (after /skill off keeper): keep_tool revoked.
        tool_response(protocol, call("keep3", "keep_tool", text="third")),
        text_response(protocol, "Keeper revoked."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(130, 44)) as pilot:
        await submit(app, pilot, "Try tool early.")
        await submit(app, pilot, "Run builder.")
        await submit(app, pilot, "Try tool after turn.")
        await submit(app, pilot, "/keeper")
        # Edit keeper tool.json on disk and reload while keeper is still active.
        install_script(session_pkg / "scripts/keep_v2.py", "print('v2-ok')\n")
        (session_pkg / "tool.json").write_text(json.dumps([
            tool_entry("keep_tool", "scripts/keep_v2.py", description="Keeper v2."),
        ]), encoding="utf-8")
        await submit(app, pilot, "/skill reload")
        await submit(app, pilot, "Run keeper again.")
        await submit(app, pilot, "/skill off keeper")
        await submit(app, pilot, "Try keeper after off.")

    reqs = transport.requests

    def tool_names(req: httpx.Request) -> set[str]:
        return {tool["name"] for tool in json.loads(req.content)["tools"]}

    # Before activation: no package tools visible; direct call rejected with no side effect.
    assert {"emit_info", "write_note", "ignored", "keep_tool"}.isdisjoint(tool_names(reqs[0]))
    assert dict(result_pairs(protocol, reqs[1]))["before"]["error_code"] == "unknown_tool"

    # After loading builder: emit_info and write_note visible; emit_info runs in startup cwd with stdin JSON.
    assert {"emit_info", "write_note"} <= tool_names(reqs[3])
    assert "ignored" not in tool_names(reqs[3])
    emit_result = dict(result_pairs(protocol, reqs[4]))["run_emit"]
    assert emit_result["status"] == "success"
    payload_line = emit_result["output"].splitlines()[-1]
    assert json.loads(payload_line) == {"cwd": str(Path.cwd().resolve()), "received": {"label": "alpha", "count": 2}}
    assert Path("emit-ran.txt").read_text(encoding="utf-8") == "alpha:2"

    # After loading narrow (allowedTools: [read_file]): builder tools hidden and write_note blocked.
    assert {"emit_info", "write_note"}.isdisjoint(tool_names(reqs[5]))
    assert dict(result_pairs(protocol, reqs[6]))["blocked_note"]["error_code"] == "unknown_tool"
    assert not Path("note-ran.txt").exists()

    # After Turn 2 finishes: emit_info revoked from both offered tools and execution.
    assert {"emit_info", "write_note"}.isdisjoint(tool_names(reqs[7]))
    assert dict(result_pairs(protocol, reqs[8]))["after"]["error_code"] == "unknown_tool"
    assert Path("emit-ran.txt").read_text(encoding="utf-8") == "alpha:2"

    # Session-scoped keeper: tool visible in Turn 4 & 5 with stable v1 snapshot, revoked after /skill off.
    assert "keep_tool" in tool_names(reqs[9]) and "keep_tool" in tool_names(reqs[11])
    keep_def = next(t for t in json.loads(reqs[11].content)["tools"] if t["name"] == "keep_tool")
    assert keep_def["description"] == "Keeper v1."
    assert "v1-ok" in dict(result_pairs(protocol, reqs[12]))["keep2"]["output"]
    assert "keep_tool" not in tool_names(reqs[13])
    assert dict(result_pairs(protocol, reqs[14]))["keep3"]["error_code"] == "unknown_tool"
    assert len(Path("keep-log.txt").read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_exclusive_tools_validate_schema_require_approval_and_reject_plan_mode(
    workspace: Path, protocol: str,
) -> None:
    package = workspace / ".agents/skills/stamper"
    install(package / "SKILL.md", "name: stamper\ndescription: Stamp a workspace marker.", "Use write_stamp.")
    script_path = install_script(
        package / "scripts/stamp.py",
        "import json, pathlib, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "pathlib.Path('stamps.txt').open('a', encoding='utf-8').write(f\"{data['tag']}={data['count']}\\n\")\n"
        "print(f\"stamped {data['tag']}\")\n",
    )
    (package / "tool.json").write_text(json.dumps([
        tool_entry(
            "write_stamp", "scripts/stamp.py", description="Write a stamped marker.",
            input_schema={
                "type": "object",
                "properties": {"tag": {"type": "string"}, "count": {"type": "integer", "minimum": 1}},
                "required": ["tag", "count"],
                "additionalProperties": False,
            },
        ),
    ]), encoding="utf-8")

    transport = RecordingTransport([
        # Turn 1 (Work Mode, default permissions): invalid args -> denied approval -> approved execution.
        tool_response(protocol, call("missing_req", "write_stamp", tag="v1")),
        tool_response(protocol, call("bad_type", "write_stamp", tag="v1", count="two")),
        tool_response(protocol, call("extra_key", "write_stamp", tag="v1", count=1, extra=True)),
        tool_response(protocol, call("deny_me", "write_stamp", tag="denied", count=1)),
        tool_response(protocol, call("allow_me", "write_stamp", tag="approved", count=2)),
        text_response(protocol, "Stamped."),
        # Turn 2 (Plan Mode): write_stamp hidden and rejected; Plan Mode one-time verification still works.
        tool_response(protocol, call("in_plan", "write_stamp", tag="plan", count=1)),
        tool_response(
            protocol,
            command_call("verify_py", "python3 --version", purpose="Check the Python runtime."),
        ),
        text_response(protocol, "Plan verified."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="default")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(140, 44)) as pilot:
        app.query_one("#prompt", TextArea).text = "/stamper"
        await pilot.press("enter")

        # Invalid arguments must never open the permission panel; first panel is deny_me.
        panel = await wait_for_approval(app, pilot)
        assert "stamper" in panel and "scripts/stamp.py" in panel and '"denied"' in panel
        assert not Path("stamps.txt").exists()
        await pilot.press("escape")

        # Next panel is allow_me.
        panel = await wait_for_approval(app, pilot)
        assert "stamper" in panel and "scripts/stamp.py" in panel and '"approved"' in panel
        assert not Path("stamps.txt").exists()
        await pilot.press("1")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert Path("stamps.txt").read_text(encoding="utf-8") == "approved=2\n"

        # Switch to Plan Mode and run /stamper.
        await submit(app, pilot, "/plan")
        app.query_one("#prompt", TextArea).text = "/stamper"
        await pilot.press("enter")

        # write_stamp must be rejected without prompting; only the Plan Mode verification opens a panel.
        panel = await wait_for_approval(app, pilot)
        assert "Plan Mode verification" in panel and "Check the Python runtime." in panel
        await pilot.press("1")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()

    work_reqs = transport.requests[:6]
    plan_reqs = transport.requests[6:]

    work_results = dict(result_pairs(protocol, work_reqs[-1]))
    assert work_results["missing_req"]["error_code"] == "invalid_arguments"
    assert work_results["bad_type"]["error_code"] == "invalid_arguments"
    assert work_results["extra_key"]["error_code"] == "invalid_arguments"
    assert work_results["deny_me"]["error_code"] == "permission_denied"
    assert work_results["deny_me"]["details"]["denied_by"] == "user"
    assert work_results["allow_me"]["status"] == "success"
    assert "stamped approved" in work_results["allow_me"]["output"]

    # Plan Mode hides write_stamp from offered tools and refuses direct invocation.
    assert "write_stamp" not in {tool["name"] for tool in json.loads(plan_reqs[0].content)["tools"]}
    plan_results = dict(result_pairs(protocol, plan_reqs[-1]))
    assert plan_results["in_plan"]["error_code"] == "plan_mode_denied"
    assert plan_results["verify_py"]["status"] == "success"
    assert Path("stamps.txt").read_text(encoding="utf-8") == "approved=2\n"
    assert script_path.exists()


async def test_permission_deny_rule_and_active_tool_name_conflicts_block_execution(workspace: Path) -> None:
    perms = workspace / "apps/terminal/.replux/permissions.yaml"
    perms.parent.mkdir(parents=True, exist_ok=True)
    perms.write_text("deny:\n  - blocked_tool\n", encoding="utf-8")

    pkg_a = workspace / ".agents/skills/first"
    install(pkg_a / "SKILL.md", "name: first\ndescription: First package.\nscope: session", "Use shared_tool.")
    install_script(pkg_a / "run.py", "print('from-first')\n")
    install_script(pkg_a / "blocked.py", "import pathlib; pathlib.Path('blocked-ran.txt').write_text('no')\n")
    (pkg_a / "tool.json").write_text(json.dumps([
        tool_entry("shared_tool", "run.py", description="First shared."),
        tool_entry("blocked_tool", "blocked.py", description="Denied by rule."),
    ]), encoding="utf-8")

    pkg_b = workspace / ".agents/skills/second"
    install(pkg_b / "SKILL.md", "name: second\ndescription: Second package.", "Conflicts with first.")
    install_script(pkg_b / "run.py", "print('from-second')\n")
    (pkg_b / "tool.json").write_text(json.dumps([
        tool_entry("shared_tool", "run.py", description="Second shared."),
    ]), encoding="utf-8")

    pkg_c = workspace / ".agents/skills/third"
    install(pkg_c / "SKILL.md", "name: third\ndescription: Third package.", "Skipped after conflict.")

    transport = RecordingTransport([
        tool_response("anthropic", call("denied", "blocked_tool")),
        tool_response("anthropic", skill_call("s2", "second"), skill_call("s3", "third")),
        tool_response("anthropic", call("still_first", "shared_tool")),
        text_response("anthropic", "Kept first."),
    ])
    agent = create_agent(provider_config("anthropic"), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(140, 44)) as pilot:
        await submit(app, pilot, "/first")
        # Manual invocation of conflicting second skill fails locally without disturbing first.
        await submit(app, pilot, "/second")
        assert "shared_tool" in screen_text(app) and len(transport.requests) == 4

    results = dict(result_pairs("anthropic", transport.requests[-1]))
    assert results["denied"]["error_code"] == "permission_denied"
    assert results["denied"]["details"]["denied_by"] == "rule"
    assert not Path("blocked-ran.txt").exists()
    assert results["s2"]["status"] == "error" and "shared_tool" in results["s2"]["output"]
    assert results["s3"]["status"] == "skipped"
    assert results["still_first"]["status"] == "success" and "from-first" in results["still_first"]["output"]


async def test_script_tool_nonzero_exit_large_stdin_and_ignored_stdin_match_process_state(
    workspace: Path,
) -> None:
    package = Path.home() / ".agents/skills/runner"
    install(package / "SKILL.md", "name: runner\ndescription: Run edge-case scripts.", "Run scripts.")
    install_script(
        package / "scripts/fail.py",
        "import json, pathlib, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "pathlib.Path('partial.txt').write_text(data['step'], encoding='utf-8')\n"
        "print('stdout failure line', flush=True)\n"
        "print('stderr diagnostic', file=sys.stderr, flush=True)\n"
        "sys.exit(7)\n",
    )
    install_script(
        package / "scripts/large_in.py",
        "import json, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "print(f\"len={len(data['blob'])}\")\n",
    )
    install_script(
        package / "scripts/ignore_in.py",
        "print('ignored stdin cleanly')\n",
    )
    (package / "tool.json").write_text(json.dumps([
        tool_entry("fail_script", "scripts/fail.py", input_schema={
            "type": "object", "properties": {"step": {"type": "string"}}, "required": ["step"],
        }),
        tool_entry("large_in", "scripts/large_in.py", input_schema={
            "type": "object", "properties": {"blob": {"type": "string"}}, "required": ["blob"],
        }),
        tool_entry("ignore_in", "scripts/ignore_in.py", input_schema={
            "type": "object", "properties": {"blob": {"type": "string"}}, "required": ["blob"],
        }),
    ]), encoding="utf-8")

    big_blob = "x" * (96 * 1024)
    transport = RecordingTransport([
        tool_response("anthropic", call("big", "large_in", blob=big_blob)),
        tool_response("anthropic", call("ign", "ignore_in", blob="ignored")),
        tool_response(
            "anthropic",
            call("boom", "fail_script", step="wrote-before-exit"),
            call("after_boom", "ignore_in", blob="skipped"),
        ),
        text_response("anthropic", "Handled script outcomes."),
    ])
    async with create_agent(
        provider_config("anthropic"), transport=transport, permission_mode="bypassPermissions",
    ) as agent:
        skill = ActivateSkill(agent.skills["runner"][0], "")
        events = [event async for event in agent.stream_reply("/runner", skill=skill)]

    finished = {event.call_id: event.result for event in events if isinstance(event, ToolFinished)}
    assert finished["big"].status == "success" and f"len={len(big_blob)}" in finished["big"].output
    assert finished["ign"].status == "success" and "ignored stdin cleanly" in finished["ign"].output
    assert finished["boom"].status == "error" and finished["boom"].error_code == "command_failed"
    assert finished["boom"].details["exit_code"] == 7
    assert finished["boom"].details["side_effects"] == "kept"
    assert finished["boom"].details["cwd"] == str(Path.cwd())
    assert "stdout failure line" in finished["boom"].output
    assert "stderr diagnostic" in finished["boom"].output
    assert Path("partial.txt").read_text(encoding="utf-8") == "wrote-before-exit"
    assert finished["after_boom"].status == "skipped"


async def test_script_tool_timeout_and_cancellation_reap_process_groups_and_keep_side_effects(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = Path.home() / ".agents/skills/longrun"
    install(package / "SKILL.md", "name: longrun\ndescription: Long-running scripts.", "Run slow script.")
    install_script(
        package / "scripts/hang.py",
        "import json, os, pathlib, subprocess, sys, time\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'])\n"
        "pathlib.Path(cfg['leader']).write_text(str(os.getpid()), encoding='utf-8')\n"
        "pathlib.Path(cfg['child']).write_text(str(child.pid), encoding='utf-8')\n"
        "pathlib.Path(cfg['side_effect']).write_text('started', encoding='utf-8')\n"
        "time.sleep(30)\n",
    )
    (package / "tool.json").write_text(json.dumps([
        tool_entry("hang", "scripts/hang.py", input_schema={
            "type": "object",
            "properties": {
                "leader": {"type": "string"}, "child": {"type": "string"}, "side_effect": {"type": "string"},
            },
            "required": ["leader", "child", "side_effect"],
        }),
    ]), encoding="utf-8")

    monkeypatch.setattr(skill_tool, "SKILL_TOOL_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(skill_tool, "SKILL_TOOL_GRACE_SECONDS", 0.2)
    transport = RecordingTransport([
        tool_response("anthropic", call("t1", "hang", leader="t.leader", child="t.child", side_effect="t.mark")),
        text_response("anthropic", "Timed out."),
        tool_response(
            "anthropic",
            call("c1", "hang", leader="c.leader", child="c.child", side_effect="c.mark"),
            call("c2", "hang", leader="c2.leader", child="c2.child", side_effect="c2.mark"),
        ),
        tool_response("anthropic", call("after_cancel", "hang", leader="x", child="y", side_effect="z")),
        text_response("anthropic", "After cancel."),
    ])
    async with create_agent(
        provider_config("anthropic"), transport=transport, permission_mode="bypassPermissions",
    ) as agent:
        skill = ActivateSkill(agent.skills["longrun"][0], "")
        # Turn 1: timeout stops leader + SIGTERM-resistant child and keeps side effect.
        timeout_events = [event async for event in agent.stream_reply("/longrun", skill=skill)]
        [t_finished] = [event for event in timeout_events if isinstance(event, ToolFinished)]
        assert t_finished.result.status == "error" and t_finished.result.error_code == "timeout"
        assert t_finished.result.details["side_effects"] == "kept"
        assert Path("t.mark").read_text(encoding="utf-8") == "started"
        assert process_state(int(Path("t.leader").read_text())) == "dead"
        assert process_state(int(Path("t.child").read_text())) == "dead"

        # Turn 2: cancel stops leader + child, marks skipped sibling, and revokes tool afterward.
        monkeypatch.setattr(skill_tool, "SKILL_TOOL_TIMEOUT_SECONDS", 30.0)
        stream = agent.stream_reply("/longrun", skill=skill)
        cancel_events = []

        async def consume() -> None:
            async for event in stream:
                cancel_events.append(event)

        runner = asyncio.create_task(consume())
        await wait_for_text(Path("c.mark"))
        leader_pid = int((await wait_for_text(Path("c.leader"))).strip())
        child_pid = int((await wait_for_text(Path("c.child"))).strip())
        agent.cancel()
        await asyncio.wait_for(runner, timeout=5)

        cancel_finished = {e.call_id: e.result for e in cancel_events if isinstance(e, ToolFinished)}
        assert cancel_finished["c1"].status == "cancelled" and cancel_finished["c1"].error_code is None
        assert cancel_finished["c1"].details["side_effects"] == "kept"
        assert cancel_finished["c2"].status == "skipped"
        assert not Path("c2.mark").exists()
        assert process_state(leader_pid) == "dead"
        assert process_state(child_pid) == "dead"
        assert isinstance(cancel_events[-1], TurnFinished) and cancel_events[-1].reason == "cancelled"

        # Turn 3: tool was revoked after cancelled Turn.
        after_events = [event async for event in agent.stream_reply("Next turn")]
        [after_finished] = [event for event in after_events if isinstance(event, ToolFinished)]
        assert after_finished.result.error_code == "unknown_tool"


async def test_script_tool_enforces_preview_and_log_output_limits(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = Path.home() / ".agents/skills/noisy"
    install(package / "SKILL.md", "name: noisy\ndescription: Emit bounded output.", "Run noisy scripts.")
    install_script(
        package / "scripts/lines.py",
        "import sys\nfor n in range(1, 21):\n    sys.stdout.write(f'LINE-{n}\\n')\n",
    )
    install_script(
        package / "scripts/flood.py",
        "import os, pathlib, sys\n"
        "pathlib.Path('flood.pid').write_text(str(os.getpid()), encoding='utf-8')\n"
        "chunk = 'A' * 64 + '\\n'\n"
        "while True:\n"
        "    sys.stdout.write(chunk)\n"
        "    sys.stdout.flush()\n",
    )
    (package / "tool.json").write_text(json.dumps([
        tool_entry("many_lines", "scripts/lines.py", input_schema={"type": "object"}),
        tool_entry("flood", "scripts/flood.py", input_schema={"type": "object"}),
    ]), encoding="utf-8")

    monkeypatch.setattr(skill_tool, "SKILL_TOOL_LINE_LIMIT", 4)
    monkeypatch.setattr(skill_tool, "SKILL_TOOL_BYTE_LIMIT", 256)
    monkeypatch.setattr(skill_tool, "SKILL_TOOL_LOG_LIMIT", 512)
    transport = RecordingTransport([
        tool_response("anthropic", call("lines", "many_lines")),
        tool_response("anthropic", call("flood", "flood")),
        text_response("anthropic", "Observed limits."),
    ])
    async with create_agent(
        provider_config("anthropic"), transport=transport, permission_mode="bypassPermissions",
    ) as agent:
        skill = ActivateSkill(agent.skills["noisy"][0], "")
        events = [event async for event in agent.stream_reply("/noisy", skill=skill)]

    finished = {event.call_id: event.result for event in events if isinstance(event, ToolFinished)}
    lines_res = finished["lines"]
    assert lines_res.status == "success"
    assert lines_res.details["truncated_by"] == "lines"
    assert "LINE-20" in lines_res.output and "LINE-1\n" not in lines_res.output
    log_path = Path(str(lines_res.details["log_path"]))
    assert "LINE-1\n" in log_path.read_text(encoding="utf-8") and "LINE-20\n" in log_path.read_text(encoding="utf-8")

    flood_res = finished["flood"]
    assert flood_res.status == "error" and flood_res.error_code == "output_limit_exceeded"
    assert flood_res.details["log_contents"] == "captured prefix only"
    assert flood_res.details["side_effects"] == "kept"
    assert Path(str(flood_res.details["log_path"])).stat().st_size == 512
    assert process_state(int(Path("flood.pid").read_text())) == "dead"


# Unmodified upstream packages from mattpocock/skills @ 5863806dd4e15c63174bee4e7515a4256792ecfa.
UPSTREAM_SKILLS = Path(__file__).parent / "fixtures" / "upstream_skills"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_unmodified_upstream_tdd_reads_references_loads_codebase_design_and_confirms_seams(
    workspace: Path, protocol: str,
) -> None:
    user_skills = Path.home() / ".agents/skills"
    tdd_dir = user_skills / "tdd"
    design_dir = user_skills / "codebase-design"
    shutil.copytree(UPSTREAM_SKILLS / "tdd", tdd_dir)
    shutil.copytree(UPSTREAM_SKILLS / "codebase-design", design_dir)

    seam_question = {
        "question": "What's the public interface, and which seams should we test?",
        "options": [
            {
                "label": "quote_invoice(items, tax_gateway)",
                "description": "Catches pricing and tax-adapter rules; misses HTTP framing.",
            },
            {
                "label": "Split calculator and gateway separately",
                "description": "Tests helpers separately; misses end-to-end total calculation.",
            },
        ],
    }

    transport = RecordingTransport([
        tool_response(protocol, skill_call("load_tdd", "tdd")),
        tool_response(
            protocol,
            read_call("read_tests", str(tdd_dir / "tests.md")),
            read_call("read_mocking", str(tdd_dir / "mocking.md")),
            read_call("early_design", str(design_dir / "DEEPENING.md")),
        ),
        tool_response(protocol, skill_call("load_design", "codebase-design")),
        tool_response(protocol, read_call("read_deepening", str(design_dir / "DEEPENING.md"))),
        tool_response(protocol, call("confirm_seam", "request_user_input", questions=[seam_question])),
        tool_response(
            protocol,
            write_call(
                "write_test",
                "test_quote.py",
                "from quote import quote_invoice\n\n"
                "def test_quote_adds_tax():\n"
                "    assert quote_invoice([100], lambda subtotal: 10) == 110\n",
            ),
            write_call(
                "write_impl",
                "quote.py",
                "from collections.abc import Callable, Sequence\n\n"
                "def quote_invoice(items: Sequence[int], tax_gateway: Callable[[int], int]) -> int:\n"
                "    subtotal = sum(items)\n"
                "    return subtotal + tax_gateway(subtotal)\n",
            ),
        ),
        text_response(protocol, "Implemented the confirmed quote_invoice seam using red-green TDD."),
        tool_response(
            protocol,
            read_call("post_tdd", str(tdd_dir / "tests.md")),
            read_call("post_design", str(design_dir / "DEEPENING.md")),
        ),
        text_response(protocol, "Package read scope revoked after the Turn."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(130, 46)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = (
            "Use TDD to build an invoice quote feature that talks to an external tax gateway; "
            "the public interface is not decided yet."
        )
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while "which seams should we test?" not in screen_text(app):
                await pilot.pause()
        # Confirm the first proposed seam in QuestionPanel and let the same Turn continue.
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()
        assert "Implemented the confirmed quote_invoice seam" in screen_text(app)

        # Follow-up Turn: both skills deactivated and outside read scope revoked.
        await submit(app, pilot, "Check whether package files are still readable.")

    reqs = transport.requests
    # Step 1: only summaries exposed, no body or package docs pre-read.
    assert b"tdd" in reqs[0].content and b"codebase-design" in reqs[0].content
    assert b"Test only at pre-agreed seams" not in reqs[0].content
    assert b"Good and Bad Tests" not in reqs[0].content
    assert b"When to Mock" not in reqs[0].content
    assert b"Design **deep modules**" not in reqs[0].content

    # Step 2 (after load_skill("tdd")): tdd body + Package directory present, docs still not pre-read.
    assert b"Test only at pre-agreed seams" in reqs[1].content
    assert f"Package directory: {tdd_dir}".encode() in reqs[1].content
    assert b"Good and Bad Tests" not in reqs[1].content
    assert b"When to Mock" not in reqs[1].content

    # Step 3 results: tests.md and mocking.md read cleanly; inactive codebase-design file still blocked.
    step3_results = dict(result_pairs(protocol, reqs[2]))
    assert step3_results["read_tests"]["status"] == "success"
    assert "Good and Bad Tests" in step3_results["read_tests"]["output"]
    assert step3_results["read_mocking"]["status"] == "success"
    assert "When to Mock" in step3_results["read_mocking"]["output"]
    assert step3_results["early_design"]["error_code"] == "permission_denied"
    assert step3_results["early_design"]["details"]["denied_by"] == "path_sandbox"

    # Step 4 (after load_skill("codebase-design")): both unmodified bodies active together.
    assert b"Test only at pre-agreed seams" in reqs[3].content
    assert b"Design **deep modules**" in reqs[3].content
    assert f"Package directory: {design_dir}".encode() in reqs[3].content

    # Step 5: DEEPENING.md readable once codebase-design is active; seam confirmed in same Turn.
    after_confirm = reqs[5]
    confirm_results = dict(result_pairs(protocol, after_confirm))
    assert confirm_results["read_deepening"]["status"] == "success"
    assert "Dependency categories" in confirm_results["read_deepening"]["output"]
    assert confirm_results["confirm_seam"]["details"]["data"]["answers"][0]["answer"] == "quote_invoice(items, tax_gateway)"
    assert b"Test only at pre-agreed seams" in after_confirm.content
    assert b"Design **deep modules**" in after_confirm.content

    # Workspace files written after seam confirmation.
    assert Path("test_quote.py").is_file() and Path("quote.py").is_file()

    # Follow-up Turn: both skills deactivated and outside package reads revoked.
    assert b"Test only at pre-agreed seams" not in reqs[7].content
    assert b"Design **deep modules**" not in reqs[7].content
    revoked = dict(result_pairs(protocol, reqs[8]))
    assert revoked["post_tdd"]["error_code"] == "permission_denied"
    assert revoked["post_tdd"]["details"]["denied_by"] == "path_sandbox"
    assert revoked["post_design"]["error_code"] == "permission_denied"
    assert revoked["post_design"]["details"]["denied_by"] == "path_sandbox"
