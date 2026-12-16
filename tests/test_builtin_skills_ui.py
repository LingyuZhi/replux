"""Built-in Skills across TUI commands, model calls, and real worktrees."""

import asyncio
from collections.abc import Sequence
from importlib import resources
import json
from pathlib import Path
import subprocess

import httpx2 as httpx
import pytest
from textual.widgets import TextArea

from replux import skills
from replux.agent import create_agent
from replux.permissions import PermissionMode
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, TransportResponse, provider_config, request_messages
from tests.test_edit_file import edit_call
from tests.test_load_skill_ui import skill_call
from tests.test_mcp_tool_calls import call
from tests.test_mcp_ui import wait_for_approval
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_run_command import command_call
from tests.test_sessions_ui import submit
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_text


def _git(cwd: Path, *args: str) -> str:
    completed = subprocess.run(["git", *args], cwd=cwd, check=True, text=True, capture_output=True)
    return completed.stdout


def _allow_git_reads() -> None:
    """Allow read-only git inspection in user config so the Git worktree stays clean."""
    user_config = Path.home() / ".replux"
    user_config.mkdir(parents=True, exist_ok=True)
    (user_config / "permissions.yaml").write_text(
        "allow:\n"
        '  - "run_command(git status *)"\n'
        '  - "run_command(git diff *)"\n',
        encoding="utf-8",
    )


def _assert_inline_skill_lifecycle(
    requests: Sequence[httpx.Request], *, name: str, entry: str, body_marker: bytes,
) -> list[httpx.Request]:
    active_header = f"Active Skill: {name}".encode()
    if entry == "natural":
        assert active_header not in requests[0].content
        active = list(requests[1:-1])
    else:
        active = list(requests[:-1])
    for req in active:
        assert req.content.count(active_header) == 1
        assert body_marker in req.content
    assert active_header not in requests[-1].content
    assert body_marker not in requests[-1].content
    return active


def _init_repo_with_remote(tmp_path: Path, files: dict[str, str]) -> tuple[Path, Path, str]:
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Replux Test")
    _git(repo, "config", "user.email", "test@replux.example")
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "Initial commit")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "-u", "origin", "main")
    initial_head = _git(repo, "rev-parse", "HEAD").strip()
    return repo, remote, initial_head


def test_builtin_skills_are_distributed_inside_the_package() -> None:
    package = resources.files("replux").joinpath("builtin_skills")
    for name in ("commit", "review", "test"):
        assert package.joinpath(name, "SKILL.md").is_file()
        assert (skills.BUILTIN_SKILLS / name / "SKILL.md").is_file()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_builtin_skills_are_discovered_without_local_packages(protocol: str) -> None:
    transport = RecordingTransport(text_response(protocol, "Hello."))
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(140, 72)) as pilot:
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        for name, mode in (("commit", "inline"), ("review", "fork"), ("test", "inline")):
            assert f"{name} · available · built-in" in listing
            await submit(app, pilot, f"/skill info {name}")
            info = screen_text(app)
            assert f"builtin_skills/{name}/SKILL.md" in "".join(info.split())
            assert f"mode: {mode} · scope: turn" in info
            if name == "review":
                assert "allowedTools: [read_file, find_files, search_content, run_command]" in info
            assert "user-invocable: true · disable-model-invocation: false" in info

        await submit(app, pilot, "/help")
        help_text = screen_text(app)
        assert "/commit [arguments]" in help_text
        assert help_text.count("/review [focus]") == 1
        assert "/test [arguments]" in help_text
        await pilot.press("escape")

        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/comm"
        await pilot.press("tab")
        assert prompt.text == "/commit "
        prompt.text = "/rev"
        await pilot.pause()
        assert screen_text(app).count("/review [focus]") == 1
        await pilot.press("tab")
        assert prompt.text == "/review "
        prompt.text = "/te"
        await pilot.press("tab")
        assert prompt.text == "/test "
        assert not transport.requests

        await submit(app, pilot, "Hello")

    [request] = transport.requests
    loader, = [tool for tool in json.loads(request.content)["tools"] if tool["name"] == "load_skill"]
    summary = loader["description"]
    assert "- commit:" in summary and summary.count("- review:") == 1 and "- test:" in summary
    assert b"Active Skill: commit" not in request.content
    assert b"Active Skill: review" not in request.content
    assert b"Active Skill: test" not in request.content
    assert b"git status --short" not in request.content


async def test_project_and_user_definitions_override_builtin_commit_and_test(
    main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    subdir = main_checkout / "packages/core"
    subdir.mkdir(parents=True)
    monkeypatch.chdir(subdir)
    install(Path.home() / ".replux/skills/commit.md", "name: commit\ndescription: User commit flow.", "User commit SOP.")
    install(
        main_checkout / ".agents/skills/test/SKILL.md",
        "name: test\ndescription: Project test flow.",
        "Project test SOP.",
    )
    install(
        subdir / ".replux/skills/commit.md",
        "name: commit\ndescription: Subdir commit flow.",
        "Subdir commit SOP.",
    )
    transport = RecordingTransport([
        text_response("anthropic", "Committed with project override."),
        text_response("anthropic", "Tested with project override."),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(150, 56)) as pilot:
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "commit · available · project" in listing
        assert "commit · shadowed · user" in listing
        assert "commit · shadowed · built-in" in listing
        assert "test · available · project" in listing
        assert "test · shadowed · built-in" in listing

        await submit(app, pilot, "/commit")
        await submit(app, pilot, "/test")

        # Removing the local project override falls back to the user override for commit.
        (subdir / ".replux/skills/commit.md").unlink()
        await submit(app, pilot, "/skill reload")
        await submit(app, pilot, "/skill list")
        reloaded = screen_text(app)
        assert "commit · available · user" in reloaded
        assert "commit · shadowed · built-in" in reloaded

    first, second = transport.requests
    assert b"Subdir commit SOP." in first.content and b"User commit SOP." not in first.content
    assert b"git status --short" not in first.content
    assert b"Project test SOP." in second.content and b"Active Skill: test" in second.content
    assert request_messages("anthropic", first)[-1]["content"] == "/commit"
    assert request_messages("anthropic", second)[-1]["content"] == "/test"


async def test_broken_override_blocks_builtin_fallback(
    main_checkout: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(main_checkout)
    install(main_checkout / ".replux/skills/commit.md", 'name: commit\ndescription: "   "')
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(140, 44)) as pilot:
        await submit(app, pilot, "/skill list")
        listing = screen_text(app)
        assert "commit · error" in listing and "commit · shadowed · built-in" in listing
        assert "test · available · built-in" in listing
        await submit(app, pilot, "/commit")
        assert not transport.requests


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("entry", ["slash", "natural"])
async def test_commit_commits_only_staged_changes_without_pushing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, entry: str,
) -> None:
    repo, remote, initial_head = _init_repo_with_remote(tmp_path, {
        "staged.py": "greeting = 'hello v1'\n",
        "unstaged.py": "draft = 'v1'\n",
    })
    monkeypatch.chdir(repo)
    (repo / "staged.py").write_text("greeting = 'hello v2'\n", encoding="utf-8")
    _git(repo, "add", "staged.py")
    (repo / "unstaged.py").write_text("draft = 'wip'\n", encoding="utf-8")
    (repo / "untracked.py").write_text("scratch = True\n", encoding="utf-8")

    def summarize_commit(request: httpx.Request) -> ControlledSSE:
        results = dict(result_pairs(protocol, request))
        assert results["commit"]["status"] == "success"
        short_hash = _git(repo, "rev-parse", "--short", "HEAD").strip()
        assert short_hash in results["commit"]["output"]
        return text_response(
            protocol,
            f"Committed staged changes as {short_hash}: updated greeting to v2 in staged.py. Not pushed.",
        )

    steps: list[TransportResponse] = [
        *([] if entry == "slash" else [tool_response(protocol, skill_call("load", "commit"))]),
        tool_response(protocol, command_call("status", "git status --short --untracked-files=all")),
        tool_response(protocol, command_call("diff", "git diff --cached")),
        tool_response(protocol, command_call("commit", 'git commit -m "Update greeting to v2"')),
        summarize_commit,
        text_response(protocol, "unstaged.py and untracked.py remain uncommitted."),
    ]
    transport = RecordingTransport(steps)
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    user_input = "/commit" if entry == "slash" else "Please commit my staged changes."
    async with app.run_test(size=(130, 44)) as pilot:
        await submit(app, pilot, user_input)
        new_head = _git(repo, "rev-parse", "HEAD").strip()
        short_hash = _git(repo, "rev-parse", "--short", "HEAD").strip()
        assert new_head != initial_head
        assert short_hash in screen_text(app) and "Not pushed." in screen_text(app)
        await submit(app, pilot, "What else is left uncommitted?")

    # Verify real Git commit, index, working tree, and untouched remote.
    assert _git(repo, "show", "--format=%s", "--no-patch", "HEAD").strip() == "Update greeting to v2"
    assert _git(repo, "show", "--name-only", "--format=", "HEAD").strip().splitlines() == ["staged.py"]
    assert _git(repo, "diff", "--cached", "--name-only").strip() == ""
    remaining_status = _git(repo, "status", "--short", "--untracked-files=all").splitlines()
    assert remaining_status == [" M unstaged.py", "?? untracked.py"]
    assert (repo / "unstaged.py").read_text(encoding="utf-8") == "draft = 'wip'\n"
    assert (repo / "untracked.py").read_text(encoding="utf-8") == "scratch = True\n"
    assert _git(remote, "rev-parse", "refs/heads/main").strip() == initial_head

    _assert_inline_skill_lifecycle(
        transport.requests, name="commit", entry=entry, body_marker=b"Commit only the already-staged changes",
    )
    assert short_hash.encode() in transport.requests[-1].content
    assert [turn.user_input for turn in agent.session.read_turns()] == [user_input, "What else is left uncommitted?"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("entry", ["slash", "natural"])
async def test_commit_with_explicit_files_preserves_other_staged_unstaged_and_untracked_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, entry: str,
) -> None:
    repo, remote, initial_head = _init_repo_with_remote(tmp_path, {
        "target_mod.py": "value = 1\n",
        "other_unstaged.py": "keep = 1\n",
    })
    monkeypatch.chdir(repo)
    (repo / "already_staged.py").write_text("staged_before = True\n", encoding="utf-8")
    _git(repo, "add", "already_staged.py")
    (repo / "target_mod.py").write_text("value = 2\n", encoding="utf-8")
    (repo / "target_new.py").write_text("added = True\n", encoding="utf-8")
    (repo / "other_unstaged.py").write_text("keep = 2\n", encoding="utf-8")
    (repo / "other_untracked.py").write_text("untracked_other = True\n", encoding="utf-8")

    def summarize_commit(request: httpx.Request) -> ControlledSSE:
        results = dict(result_pairs(protocol, request))
        assert results["commit"]["status"] == "success"
        short_hash = _git(repo, "rev-parse", "--short", "HEAD").strip()
        return text_response(
            protocol,
            f"Committed target_mod.py and target_new.py as {short_hash}. Other changes kept intact.",
        )

    steps: list[TransportResponse] = [
        *([] if entry == "slash" else [
            tool_response(protocol, skill_call("load", "commit", arguments="target_mod.py target_new.py")),
        ]),
        tool_response(protocol, command_call("status", "git status --short --untracked-files=all")),
        tool_response(
            protocol,
            command_call("diff", "git diff HEAD -- target_mod.py"),
            read_call("read_new", "target_new.py"),
        ),
        tool_response(protocol, command_call("intent", "git add -N -- target_new.py")),
        tool_response(
            protocol,
            command_call("commit", 'git commit --only -m "Update target_mod and add target_new" -- target_mod.py target_new.py'),
        ),
        summarize_commit,
        text_response(protocol, "Continuing in the same conversation."),
    ]
    transport = RecordingTransport(steps)
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    user_input = (
        "/commit target_mod.py target_new.py"
        if entry == "slash"
        else "Commit only target_mod.py and target_new.py."
    )
    async with app.run_test(size=(130, 44)) as pilot:
        await submit(app, pilot, user_input)
        short_hash = _git(repo, "rev-parse", "--short", "HEAD").strip()
        assert short_hash in screen_text(app)
        await submit(app, pilot, "Continue.")

    assert _git(repo, "rev-parse", "HEAD").strip() != initial_head
    committed_files = sorted(_git(repo, "show", "--name-only", "--format=", "HEAD").strip().splitlines())
    assert committed_files == ["target_mod.py", "target_new.py"]
    assert _git(repo, "diff", "--cached", "--name-only").strip().splitlines() == ["already_staged.py"]
    status = _git(repo, "status", "--short", "--untracked-files=all")
    assert "A  already_staged.py" in status
    assert " M other_unstaged.py" in status
    assert "?? other_untracked.py" in status
    assert "target_mod.py" not in status and "target_new.py" not in status
    assert _git(remote, "rev-parse", "refs/heads/main").strip() == initial_head

    first_active = transport.requests[0 if entry == "slash" else 1]
    assert any(
        "Active Skill: commit" in item["content"] and "Task arguments:\ntarget_mod.py target_new.py" in item["content"]
        for item in request_messages(protocol, first_active) if isinstance(item.get("content"), str)
    )
    assert b"Active Skill: commit" not in transport.requests[-1].content
    assert short_hash.encode() in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_commit_asks_for_scope_when_nothing_is_staged_and_still_requires_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    repo, _, initial_head = _init_repo_with_remote(tmp_path, {"alpha.py": "x = 1\n"})
    monkeypatch.chdir(repo)
    _allow_git_reads()
    (repo / "alpha.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "beta.py").write_text("y = 1\n", encoding="utf-8")

    scope_question = {
        "question": "Nothing is staged. Which candidate changes should I commit?",
        "options": [
            {"label": "alpha.py only", "description": "Modified tracked file (M alpha.py)"},
            {"label": "alpha.py and beta.py", "description": "Include untracked file (?? beta.py)"},
        ],
    }

    def summarize(request: httpx.Request) -> ControlledSSE:
        results = dict(result_pairs(protocol, request))
        assert results["commit"]["status"] == "success"
        short_hash = _git(repo, "rev-parse", "--short", "HEAD").strip()
        return text_response(protocol, f"Committed alpha.py as {short_hash}.")

    transport = RecordingTransport([
        tool_response(protocol, command_call("status", "git status --short --untracked-files=all")),
        tool_response(protocol, call("choose_scope", "request_user_input", questions=[scope_question])),
        tool_response(protocol, command_call("diff", "git diff -- alpha.py")),
        tool_response(protocol, command_call("commit", 'git commit --only -m "Update alpha" -- alpha.py')),
        summarize,
        text_response(protocol, "beta.py is still untracked."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="default")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(130, 46)) as pilot:
        app.query_one("#prompt", TextArea).text = "/commit"
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while "Which candidate changes should I commit?" not in screen_text(app):
                await pilot.pause()

        # Before selecting a scope, candidates are visible and nothing has been staged or committed.
        panel = screen_text(app)
        assert "alpha.py" in panel and "beta.py" in panel
        assert _git(repo, "rev-parse", "HEAD").strip() == initial_head
        assert _git(repo, "diff", "--cached", "--name-only").strip() == ""

        # Choose "alpha.py only" in QuestionPanel; the same Turn continues.
        await pilot.press("enter")

        # Answering the scope question does not grant execution permission for git commit.
        approval = await wait_for_approval(app, pilot)
        assert "run_command" in approval and "git commit" in approval
        assert _git(repo, "rev-parse", "HEAD").strip() == initial_head

        # Approve git commit once.
        await pilot.press("1")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()

        short_hash = _git(repo, "rev-parse", "--short", "HEAD").strip()
        assert short_hash in screen_text(app)
        await submit(app, pilot, "What remains?")

    assert _git(repo, "show", "--name-only", "--format=", "HEAD").strip().splitlines() == ["alpha.py"]
    assert _git(repo, "status", "--short", "--untracked-files=all").strip() == "?? beta.py"
    # Active Skill persisted across request_user_input inside Turn 1, then cleared before Turn 2.
    for req in transport.requests[:-1]:
        assert req.content.count(b"Active Skill: commit") == 1
    assert b"Active Skill: commit" not in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("failure_mode", ["permission_denied", "hook_failed"])
async def test_commit_reports_incomplete_operation_when_denied_or_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, failure_mode: str,
) -> None:
    repo, _, initial_head = _init_repo_with_remote(tmp_path, {
        "staged.py": "ok = False\n",
        "unstaged.py": "note = 'old'\n",
    })
    monkeypatch.chdir(repo)
    _allow_git_reads()
    (repo / "staged.py").write_text("ok = True\n", encoding="utf-8")
    _git(repo, "add", "staged.py")
    (repo / "unstaged.py").write_text("note = 'new'\n", encoding="utf-8")

    if failure_mode == "hook_failed":
        hook = repo / ".git/hooks/pre-commit"
        hook.write_text("#!/bin/sh\necho 'pre-commit lint check failed' >&2\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)

    def report_incomplete(request: httpx.Request) -> ControlledSSE:
        result = dict(result_pairs(protocol, request))["commit"]
        assert result["status"] == "error"
        if failure_mode == "permission_denied":
            assert result["error_code"] == "permission_denied"
            return text_response(protocol, "Commit was not created because git commit permission was denied; staged.py remains staged.")
        assert result["error_code"] == "command_failed" and "pre-commit lint check failed" in result["output"]
        return text_response(protocol, "Commit failed in pre-commit hook (lint check failed); staged.py remains staged.")

    transport = RecordingTransport([
        tool_response(protocol, command_call("status", "git status --short --untracked-files=all")),
        tool_response(protocol, command_call("diff", "git diff --cached")),
        tool_response(protocol, command_call("commit", 'git commit -m "Enable ok flag"')),
        report_incomplete,
        text_response(protocol, "Ready to retry."),
    ])
    mode: PermissionMode = "default" if failure_mode == "permission_denied" else "bypassPermissions"
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode=mode)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(130, 44)) as pilot:
        if failure_mode == "permission_denied":
            app.query_one("#prompt", TextArea).text = "/commit"
            await pilot.press("enter")
            approval = await wait_for_approval(app, pilot)
            assert "git commit" in approval
            await pilot.press("escape")
            await asyncio.wait_for(app.workers.wait_for_complete(), 5)
            await pilot.pause()
        else:
            await submit(app, pilot, "/commit")

        screen = screen_text(app)
        assert "staged.py remains staged" in screen
        if failure_mode == "permission_denied":
            assert "permission was denied" in screen
        else:
            assert "pre-commit hook" in screen
        await submit(app, pilot, "Next step.")

    assert _git(repo, "rev-parse", "HEAD").strip() == initial_head
    assert _git(repo, "diff", "--cached", "--name-only").strip().splitlines() == ["staged.py"]
    status = _git(repo, "status", "--short", "--untracked-files=all")
    assert "M  staged.py" in status and " M unstaged.py" in status
    assert b"Active Skill: commit" not in transport.requests[-1].content


_CALC_SOURCE = (
    "def add(a: int, b: int) -> int:\n"
    "    return a + b\n\n"
    "def subtract(a: int, b: int) -> int:\n"
    "    return a + b\n"
)

_CALC_TESTS = (
    "import unittest\n"
    "from calc import add, subtract\n\n"
    "class CalcTests(unittest.TestCase):\n"
    "    def test_add_passes(self) -> None:\n"
    "        self.assertEqual(add(2, 3), 5)\n\n"
    "    def test_subtract_fails(self) -> None:\n"
    "        self.assertEqual(subtract(3, 2), 1)\n"
)

_OTHER_TESTS = (
    "import unittest\n\n"
    "class OtherTests(unittest.TestCase):\n"
    "    def test_other_suite(self) -> None:\n"
    "        self.assertTrue(True)\n"
)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("entry", ["slash", "natural"])
async def test_test_skill_runs_specified_scope_and_reports_known_pass_and_fail_without_editing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, entry: str,
) -> None:
    repo, _, _ = _init_repo_with_remote(tmp_path, {
        ".gitignore": "__pycache__/\n",
        "calc.py": _CALC_SOURCE,
        "test_calc.py": _CALC_TESTS,
        "test_other.py": _OTHER_TESTS,
    })
    monkeypatch.chdir(repo)

    command = "python3 -m unittest -v test_calc.py"

    def summarize_test_run(request: httpx.Request) -> ControlledSSE:
        result = dict(result_pairs(protocol, request))["run_tests"]
        assert result["status"] == "error" and result["details"]["exit_code"] == 1
        output = result["output"]
        assert "test_add_passes" in output and "ok" in output
        assert "test_subtract_fails" in output and "FAIL" in output
        assert "AssertionError: 5 != 1" in output and "Ran 2 tests" in output
        assert "test_other_suite" not in output
        return text_response(
            protocol,
            f"Command: `{command}`\n"
            "Confirmed: 1 passed (`test_add_passes`), 1 failed (`test_subtract_fails`: AssertionError: 5 != 1).\n"
            "Unverified: `test_other.py` was not run.",
        )

    transport = RecordingTransport([
        *([] if entry == "slash" else [tool_response(protocol, skill_call("load", "test", arguments="test_calc.py"))]),
        tool_response(protocol, command_call("run_tests", command)),
        summarize_test_run,
        text_response(protocol, "subtract returns a + b instead of a - b."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    user_input = "/test test_calc.py" if entry == "slash" else "Run the tests in test_calc.py."
    async with app.run_test(size=(130, 44)) as pilot:
        await submit(app, pilot, user_input)
        screen = screen_text(app)
        assert command in screen
        assert "test_add_passes" in screen and "AssertionError: 5 != 1" in screen
        assert "test_other.py" in screen
        await submit(app, pilot, "Why did subtract fail?")

    # Pure test request leaves source, test files, and Git status unchanged.
    assert (repo / "calc.py").read_text(encoding="utf-8") == _CALC_SOURCE
    assert (repo / "test_calc.py").read_text(encoding="utf-8") == _CALC_TESTS
    assert (repo / "test_other.py").read_text(encoding="utf-8") == _OTHER_TESTS
    assert _git(repo, "status", "--short", "--untracked-files=all").strip() == ""

    active_reqs = _assert_inline_skill_lifecycle(
        transport.requests, name="test", entry=entry, body_marker=b"do not edit source files",
    )
    assert any(
        "Active Skill: test" in item["content"] and "Task arguments:\ntest_calc.py" in item["content"]
        for item in request_messages(protocol, active_reqs[0]) if isinstance(item.get("content"), str)
    )
    assert b"AssertionError: 5 != 1" in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("entry", ["slash", "natural"])
async def test_test_skill_selects_tests_from_project_instructions_and_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, entry: str,
) -> None:
    parser_tests = (
        "import unittest\n"
        "from parser_mod import parse_pair\n\n"
        "class ParserTests(unittest.TestCase):\n"
        "    def test_parse_pair_basic(self) -> None:\n"
        "        self.assertEqual(parse_pair('a=1'), ('a', '1'))\n\n"
        "    def test_parse_pair_strips_spaces(self) -> None:\n"
        "        self.assertEqual(parse_pair(' k = v '), ('k', 'v'))\n"
    )
    repo, _, _ = _init_repo_with_remote(tmp_path, {
        ".gitignore": "__pycache__/\n",
        "AGENTS.md": "Run targeted Python tests with `python3 -m unittest -v <test_file>`.\n",
        "parser_mod.py": "def parse_pair(text: str) -> tuple[str, str]:\n    k, v = text.split('=', 1)\n    return k, v\n",
        "test_parser.py": parser_tests,
        "test_other.py": _OTHER_TESTS,
    })
    monkeypatch.chdir(repo)
    updated_parser = (
        "def parse_pair(text: str) -> tuple[str, str]:\n"
        "    k, v = text.split('=', 1)\n"
        "    return k.strip(), v.strip()\n"
    )
    (repo / "parser_mod.py").write_text(updated_parser, encoding="utf-8")

    command = "python3 -m unittest -v test_parser.py"

    def summarize_passing(request: httpx.Request) -> ControlledSSE:
        results = dict(result_pairs(protocol, request))
        assert "parser_mod.py" in results["changes"]["output"]
        test_res = results["run_tests"]
        assert test_res["status"] == "success" and test_res["details"]["exit_code"] == 0
        assert "Ran 2 tests" in test_res["output"] and "OK" in test_res["output"]
        return text_response(
            protocol,
            f"Command: `{command}`\nConfirmed: 2 passed (0 failed).\nUnverified: `test_other.py` was not run.",
        )

    transport = RecordingTransport([
        *([] if entry == "slash" else [tool_response(protocol, skill_call("load", "test"))]),
        tool_response(protocol, command_call("changes", "git status --short")),
        tool_response(protocol, command_call("run_tests", command)),
        summarize_passing,
        text_response(protocol, "No files were changed by the test run."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    user_input = "/test" if entry == "slash" else "Run the tests relevant to my current changes."
    async with app.run_test(size=(130, 44)) as pilot:
        await submit(app, pilot, user_input)
        screen = screen_text(app)
        assert command in screen and "2 passed" in screen and "test_other.py" in screen
        await submit(app, pilot, "Continue.")

    assert (repo / "parser_mod.py").read_text(encoding="utf-8") == updated_parser
    assert (repo / "test_parser.py").read_text(encoding="utf-8") == parser_tests
    assert _git(repo, "status", "--short", "--untracked-files=all").splitlines() == [" M parser_mod.py"]
    assert b"Run targeted Python tests" in transport.requests[0].content
    assert b"Active Skill: test" not in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("entry", ["slash", "natural"])
@pytest.mark.parametrize("approve", [True, False], ids=["approved", "denied"])
async def test_test_skill_in_plan_mode_enforces_verification_approval_and_write_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, entry: str, approve: bool,
) -> None:
    repo, _, _ = _init_repo_with_remote(tmp_path, {
        ".gitignore": "__pycache__/\n",
        "calc.py": _CALC_SOURCE,
        "test_calc.py": _CALC_TESTS,
    })
    monkeypatch.chdir(repo)

    command = "python3 -m unittest -v test_calc.py"
    purpose = "Verify current calc test results before planning a fix."

    def summarize_plan_test(request: httpx.Request) -> ControlledSSE:
        results = dict(result_pairs(protocol, request))
        assert results["try_write"]["error_code"] == "plan_mode_denied"
        assert results["try_edit"]["error_code"] == "plan_mode_denied"
        assert results["try_install"]["error_code"] == "plan_mode_denied"
        assert results["status"]["status"] == "success"
        verify = results["verify"]
        if approve:
            assert verify["status"] == "error" and verify["details"]["exit_code"] == 1
            assert "Ran 2 tests" in verify["output"] and "AssertionError: 5 != 1" in verify["output"]
            return text_response(
                protocol,
                f"Command: `{command}`\nConfirmed: 1 passed, 1 failed (AssertionError: 5 != 1).",
            )
        assert verify["error_code"] == "permission_denied"
        return text_response(
            protocol,
            f"Approval denied for `{command}`.\nUnverified: test_calc.py was not run.",
        )

    transport = RecordingTransport([
        *([] if entry == "slash" else [tool_response(protocol, skill_call("load", "test", arguments="test_calc.py"))]),
        tool_response(protocol, write_call("try_write", "calc.py", "edited = True\n")),
        tool_response(
            protocol,
            edit_call("try_edit", "calc.py", [{"old_text": "return a + b", "new_text": "return a - b"}]),
        ),
        tool_response(protocol, command_call("try_install", "pip install fake-pkg")),
        tool_response(protocol, command_call("status", "git status --short")),
        tool_response(protocol, command_call("verify", command, purpose=purpose)),
        summarize_plan_test,
        text_response(protocol, "Still in Plan Mode."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test")
    user_input = "/test test_calc.py" if entry == "slash" else "Run test_calc.py to see what fails."
    async with app.run_test(size=(130, 48)) as pilot:
        await submit(app, pilot, "/plan")
        assert agent.mode == "plan"

        app.query_one("#prompt", TextArea).text = user_input
        await pilot.press("enter")

        # Even under bypassPermissions, Plan Mode verification requires one-time approval only.
        panel = await wait_for_approval(app, pilot)
        assert purpose in panel and "Allow once" in panel and "Deny" in panel
        assert "Allow for session" not in panel and "Always allow" not in panel

        await pilot.press("1" if approve else "escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), 5)
        await pilot.pause()

        screen = screen_text(app)
        if approve:
            assert "AssertionError: 5 != 1" in screen
        else:
            assert "test_calc.py was not run" in screen
        assert agent.mode == "plan"
        await submit(app, pilot, "Continue planning.")

    # Source files and Git status remain untouched in both approved and denied runs.
    assert (repo / "calc.py").read_text(encoding="utf-8") == _CALC_SOURCE
    assert (repo / "test_calc.py").read_text(encoding="utf-8") == _CALC_TESTS
    assert _git(repo, "status", "--short", "--untracked-files=all").strip() == ""

    active_req = transport.requests[0 if entry == "slash" else 1]
    offered = {tool["name"] for tool in json.loads(active_req.content)["tools"]}
    assert "write_file" not in offered and "edit_file" not in offered
    assert b"Active Skill: test" not in transport.requests[-1].content
