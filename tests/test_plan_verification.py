"""One-time Plan Mode verification through Agent events and native Tool Results."""

import os
from pathlib import Path
import shlex
import sys

import pytest

from replux.agent import create_agent
from replux.events import PermissionRequested, ToolStarted
from replux.permissions import PERMISSION_MODES, PermissionMode
from tests.support import RecordingTransport, provider_config
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_run_command import command_call
from tests.test_tool_batch import result_pairs
from tests.test_write_file import write_call


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", PERMISSION_MODES)
async def test_plan_checks_reads_and_asks_once_per_test_run_across_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, mode: PermissionMode,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    (tmp_path / "test_example.py").write_text(
        "from pathlib import Path\n"
        "def test_example():\n"
        "    with Path('runs').open('a') as f:\n"
        "        f.write('ran\\n')\n"
    )
    command = "python -m pytest -q"
    transport = RecordingTransport([
        tool_response(protocol, command_call("read", "pwd"), command_call("verify", command)),
        text_response(protocol, "Tests passed."),
        tool_response(protocol, command_call("repeat", command)),
        text_response(protocol, "Skipped the second run."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode=mode) as agent:
        agent.switch_mode("plan")
        if mode == "strict":
            events = await complete_turn(agent, "Check the project.", read="allow_once", verify="allow_once")
        else:
            events = await complete_turn(agent, "Check the project.", verify="allow_once")
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["read", "verify"]
        [request] = [e for e in events if isinstance(e, PermissionRequested) and e.call_id == "verify"]
        assert request.allowed_decisions == ("allow_once", "deny") and request.suggested_rule is None
        assert len(transport.requests) == 2
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["read"]["output"].endswith(f"{tmp_path}\n")
        assert "1 passed" in results["verify"]["output"]
        assert (tmp_path / "runs").read_text() == "ran\n"

        repeated = await complete_turn(agent, "Check again.", repeat="deny")
        assert not any(isinstance(e, ToolStarted) for e in repeated)
        assert agent.mode == "plan" and agent.permission_mode == mode
    assert len(transport.requests) == 4
    assert dict(result_pairs(protocol, transport.requests[-1]))["repeat"]["details"]["denied_by"] == "user"
    assert (tmp_path / "runs").read_text() == "ran\n"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", PERMISSION_MODES)
async def test_plan_never_offers_writes_or_denied_verification_even_with_a_local_allow(
    permission_project: Path, protocol: str, mode: PermissionMode,
) -> None:
    root = permission_project
    project = root / ".replux" / "permissions.yaml"
    project.write_text("deny: ['run_command(python -m pytest -q)']\n")
    local = root / ".replux" / "permissions.local.yaml"
    local.write_text("allow: [run_command]\n")
    bash = root / "record-bash"
    marker = root / "started"
    bash.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\n")
    bash.chmod(0o755)
    calls = [
        command_call("outside", "python -m pytest", cwd=".."),
        command_call("blocked", "python -m pytest -q"),
        command_call("write", "python -m pytest > guide.txt", purpose="Check the guide."),
        command_call("install", "python -m pip install example"),
        command_call("danger", "python -m pytest && mkfs.ext4 scratch.img"),
        write_call("overwrite", "guide.txt", "changed"),
        ("edit", "edit_file", ('{"path":"guide.txt","edits":[{"old_text":"guide","new_text":"index"}]}',)),
    ]
    transport = RecordingTransport([
        *(tool_response(protocol, call) for call in calls),
        tool_response(protocol, command_call("allowed", "python -m pytest")),
        text_response(protocol, "No changes."),
    ])
    async with create_agent(
        provider_config(protocol), transport=transport, permission_mode=mode, bash=str(bash),
    ) as agent:
        agent.switch_mode("plan")
        events = await complete_turn(agent, "Explore the project.", allowed="deny")
        assert agent.mode == "plan" and agent.permission_mode == mode
    assert not any(isinstance(e, ToolStarted) for e in events) and not marker.exists()
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["outside"]["details"]["denied_by"] == "path_sandbox"
    assert results["blocked"]["details"]["denied_by"] == "rule"
    for name in ("write", "install", "danger", "overwrite", "edit"):
        assert results[name]["error_code"] == "plan_mode_denied" and "Work Mode" in results[name]["output"]
    assert results["allowed"]["details"]["denied_by"] == "user"
    assert (root / "guide.txt").read_text() == "Project guide"
    assert local.read_text() == "allow: [run_command]\n"


@pytest.mark.parametrize("command", [
    "python3 --version",
    "pytest -q tests/test_parser.py -k 'empty or invalid'",
    "python3 -m unittest discover",
    "uv run --no-sync python -m pytest -x",
    "mypy src tests",
    "ruff check --no-fix --no-fix-only src",
    "npm test",
    "npm run typecheck",
    "make check",
    "./scripts/verify.sh",
])
async def test_plan_offers_a_single_exploration_or_project_check(command: str) -> None:
    transport = RecordingTransport([
        tool_response("anthropic", command_call("check", command)),
        text_response("anthropic", "No check ran."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="bypassPermissions") as agent:
        agent.switch_mode("plan")
        events = await complete_turn(agent, "Check the project.", check="deny")
    [prompt] = [e for e in events if isinstance(e, PermissionRequested)]
    assert prompt.allowed_decisions == ("allow_once", "deny")
    assert prompt.plan_verification is not None and prompt.plan_verification.purpose
    assert not any(isinstance(e, ToolStarted) for e in events)


@pytest.mark.parametrize("command", [
    "pytest ../outside/test_example.py",
    "pytest @options.txt",
    "pytest --log-file=src/main.py",
    "mypy --install-types",
    "ruff check src",
    "ruff check --no-fix src",
    "ruff check --fix src",
    "npm run lint -- --fix",
    "make test install",
    "uv run --no-sync python -m pip install example",
    "python -c 'open(\"src/main.py\", \"w\")'",
    "./scripts/deploy.sh",
    "pytest && touch changed",
    "pytest | cat",
    "pytest $(touch changed)",
])
async def test_a_stated_purpose_cannot_authorize_unsupported_commands_or_targets(command: str) -> None:
    transport = RecordingTransport([
        tool_response("anthropic", command_call("check", command, purpose="Check the parser.")),
        text_response("anthropic", "No check ran."),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="strict") as agent:
        agent.switch_mode("plan")
        events = await complete_turn(agent, "Check the project.")
    assert not any(isinstance(e, ToolStarted) for e in events)
    result = dict(result_pairs("anthropic", transport.requests[-1]))["check"]
    if command.startswith("pytest ../"):
        assert result["details"]["denied_by"] == "path_sandbox"
    else:
        assert result["error_code"] == "plan_mode_denied"
