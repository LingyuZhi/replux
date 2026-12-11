"""Layer 2 path sandbox, symlink escape prevention, and SessionDirectory isolation."""

import json
from pathlib import Path
import shlex
import shutil
import sys

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.events import AgentEvent, PermissionRequested, ReplyCompleted, ToolFinished, ToolStarted, TurnFinished
from replux.llm import create_client
from replux.permissions import PERMISSION_MODES, PathSandbox, PermissionChecker, PermissionMode
from replux.tools import ToolCategory
from replux.tools.session import SessionDirectory
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, read_call, result_pairs


def test_path_sandbox_allows_root_and_extra_allowed_paths_with_tilde_and_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    shared_home = home / "shared"
    shared_home.mkdir(parents=True)
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    lookalike = tmp_path / "project-evil"
    lookalike.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))

    sandbox = PathSandbox(project, allowed_paths=("~/shared", "../sibling"))

    assert sandbox.root == project.resolve()
    assert sandbox.writable_roots == (
        project.resolve(),
        shared_home.resolve(),
        sibling.resolve(),
    )

    # Inside startup root
    assert sandbox.check_path(".") is None
    assert sandbox.check_path("notes.txt") is None
    assert sandbox.check_path("sub/deep/new.txt") is None
    assert sandbox.check_path("sub/../notes.txt") is None
    assert sandbox.check_path(str(project / "notes.txt")) is None

    # Inside extra allowed_paths (both ~ expanded and relative to root)
    assert sandbox.check_path(str(shared_home / "doc.md")) is None
    assert sandbox.check_path("../sibling/lib.py") is None
    assert sandbox.check_path(str(sibling / "nested" / "file.py")) is None

    # Outside startup root and allowed_paths
    for denied in (
        "../outside/secret.txt",
        "sub/../../outside/secret.txt",
        str(outside / "secret.txt"),
        "../project-evil/secret.txt",
        str(lookalike / "secret.txt"),
        "/etc/passwd",
    ):
        reason = sandbox.check_path(denied)
        assert reason is not None and reason.strip()


def test_path_sandbox_blocks_symlink_escapes_missing_ancestors_and_symlink_loops(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret\n", encoding="utf-8")

    project = tmp_path / "project"
    inside_dir = project / "inside"
    inside_dir.mkdir(parents=True)
    (inside_dir / "ok.txt").write_text("ok\n", encoding="utf-8")

    # Symlinks staying inside the project are allowed.
    (project / "link_in_file").symlink_to(inside_dir / "ok.txt")
    (project / "link_in_dir").symlink_to(inside_dir)

    # Symlinks escaping outside the project (file, dir, relative, dangling, chained).
    (project / "link_out_file").symlink_to(outside / "secret.txt")
    (project / "link_out_dir").symlink_to(outside)
    (project / "link_rel_out").symlink_to("../outside/secret.txt")
    (project / "link_broken_file").symlink_to(outside / "future.txt")
    (project / "link_broken_dir").symlink_to(outside / "future_dir")
    (inside_dir / "chained_out").symlink_to(project / "link_out_dir")

    # Symlink loops (self-loop, mutual loop, expanding loop).
    (project / "self_loop").symlink_to("self_loop")
    (project / "loop_a").symlink_to(project / "loop_b")
    (project / "loop_b").symlink_to(project / "loop_a")
    (project / "exp_a").symlink_to("exp_b")
    (project / "exp_b").symlink_to("exp_a/sub")

    sandbox = PathSandbox(project)

    # Safe internal symlinks and non-existent nested targets inside project
    assert sandbox.check_path("link_in_file") is None
    assert sandbox.check_path("link_in_dir/ok.txt") is None
    assert sandbox.check_path("link_in_dir/new_parent/deep/file.txt") is None
    assert sandbox.check_path("uncreated/a/b/c.txt") is None

    # Symlink escapes, including multi-level non-existent parents under escaping symlink ancestor
    for escaping in (
        "link_out_file",
        "link_out_dir/secret.txt",
        "link_out_dir/new_a/new_b/file.txt",
        "link_rel_out",
        "link_broken_file",
        "link_broken_dir/new_a/new_b/file.txt",
        "inside/chained_out/deep/new.txt",
        "link_in_dir/../../outside/secret.txt",
    ):
        reason = sandbox.check_path(escaping)
        assert reason is not None and "outside" in reason.lower()

    # Symlink loops (direct and with non-existent descendant segments)
    for loop_path in (
        "self_loop",
        "loop_a",
        "loop_a/nonexistent/child.txt",
        "exp_a",
        "exp_a/child.txt",
    ):
        reason = sandbox.check_path(loop_path)
        assert reason is not None and "symlink loop" in reason.lower()

    # Invalid embedded NUL path is rejected cleanly instead of crashing
    nul_reason = sandbox.check_path("notes\x00.txt")
    assert nul_reason is not None and nul_reason.strip()

    # Symlink loop followed by '..' is still rejected as a symlink loop
    for loop_dotdot in ("loop_a/../notes.txt", "self_loop/../notes.txt"):
        read_reason = sandbox.check_path(loop_dotdot, read_only=True)
        assert read_reason is not None and "symlink loop" in read_reason.lower()
        write_reason = sandbox.check_path(loop_dotdot, read_only=False)
        assert write_reason is not None and "symlink loop" in write_reason.lower()

    # Non-existent parents outside writable roots cannot be traversed with '..' for writes
    for bounce_escape in (
        "../outside/new_dir/../../project/ok.txt",
        "link_out_dir/new_dir/../../project/ok.txt",
        "link_broken_dir/../project/ok.txt",
    ):
        bounce_reason = sandbox.check_path(bounce_escape, read_only=False)
        assert bounce_reason is not None and bounce_reason.strip()


def test_path_sandbox_rejects_single_string_or_path_for_allowed_paths(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(TypeError, match="allowed_paths"):
        PathSandbox(project, allowed_paths="/tmp/extra")
    with pytest.raises(TypeError, match="allowed_paths"):
        PathSandbox(project, allowed_paths=project)  # type: ignore[arg-type]


def test_path_sandbox_grants_read_only_access_to_session_directory_lazily(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    session = SessionDirectory()
    try:
        sandbox = PathSandbox(project, session=session)
        # Attaching SessionDirectory must not eagerly create a temp directory on disk.
        assert session.existing_path is None
        assert sandbox.read_only_roots == ()

        log_path = session.create_log()
        log_path.write_text("command output line\n", encoding="utf-8")
        assert session.existing_path is not None
        assert sandbox.read_only_roots == (session.existing_path.resolve(),)

        # Read-only access to SessionDirectory is allowed.
        assert sandbox.check_path(log_path, read_only=True) is None
        assert sandbox.check_path(session.path, read_only=True) is None

        # Symlink inside workspace pointing to the session log follows the same read-only split.
        link_to_log = project / "last.log"
        link_to_log.symlink_to(log_path)
        assert sandbox.check_path("last.log", read_only=True) is None
        write_via_link = sandbox.check_path("last.log", read_only=False)
        assert write_via_link is not None and "read-only" in write_via_link.lower()

        # Writable access to SessionDirectory is rejected.
        write_session = sandbox.check_path(log_path, read_only=False)
        assert write_session is not None and "read-only" in write_session.lower()
        cwd_session = sandbox.check_path(session.path, read_only=False)
        assert cwd_session is not None and "read-only" in cwd_session.lower()

        # Even if an ancestor of SessionDirectory (e.g. TMPDIR) is in allowed_paths,
        # SessionDirectory itself stays strictly read-only.
        nested_sandbox = PathSandbox(project, allowed_paths=(session.path.parent,), session=session)
        assert nested_sandbox.check_path(log_path, read_only=True) is None
        assert nested_sandbox.check_path(log_path, read_only=False) is not None
        assert nested_sandbox.check("run_command", {"command": "ls", "cwd": str(session.path)}) is not None

        session.cleanup()
        assert session.existing_path is None
        assert sandbox.read_only_roots == ()
        assert sandbox.check_path(log_path, read_only=True) is not None
    finally:
        session.cleanup()


def test_path_sandbox_check_covers_five_file_tools_and_run_command_cwd_only(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    session = SessionDirectory()
    try:
        log_path = session.create_log()
        sandbox = PathSandbox(project, session=session)

        # 3 read-only file tools: allowed in project and SessionDirectory, denied outside
        for tool_name in ("read_file", "find_files", "search_content"):
            assert sandbox.check(tool_name, {"path": "notes.txt"}) is None
            assert sandbox.check(tool_name, {"path": str(log_path)}) is None
            assert sandbox.check(tool_name, {"path": str(session.path)}) is None
            assert sandbox.check(tool_name, {"path": str(outside / "secret.txt")}) is not None
            assert sandbox.check(tool_name, {"path": "../outside"}) is not None

        # find_files and search_content default path to "." when omitted
        assert sandbox.check("find_files", {"pattern": "*.py"}) is None
        assert sandbox.check("search_content", {"pattern": "TODO"}) is None

        # 2 write file tools: allowed in project, denied in SessionDirectory and outside
        for tool_name in ("write_file", "edit_file"):
            assert sandbox.check(tool_name, {"path": "out.txt"}) is None
            assert sandbox.check(tool_name, {"path": str(log_path)}) is not None
            assert sandbox.check(tool_name, {"path": str(outside / "out.txt")}) is not None

        # run_command: checks cwd only, never extracts paths from command text
        assert sandbox.check("run_command", {"command": "cat /etc/passwd"}) is None
        assert sandbox.check("run_command", {"command": "cat /etc/passwd", "cwd": None}) is None
        assert sandbox.check("run_command", {"command": "ls", "cwd": "."}) is None
        assert sandbox.check("run_command", {"command": "ls", "cwd": str(session.path)}) is not None
        assert sandbox.check("run_command", {"command": "ls", "cwd": str(outside)}) is not None
        assert sandbox.check("run_command", {"command": "ls", "cwd": "../outside"}) is not None

        # Unrelated custom tool is ignored
        assert sandbox.check("custom_tool", {"path": "/etc/passwd"}) is None

        # Invalid parameter shapes fail fast
        with pytest.raises(KeyError):
            sandbox.check("read_file", {})
        with pytest.raises(TypeError, match="path"):
            sandbox.check("write_file", {"path": 123})
        with pytest.raises(TypeError, match="path"):
            sandbox.check("find_files", {"path": None})
        with pytest.raises(TypeError, match="cwd"):
            sandbox.check("run_command", {"command": "ls", "cwd": 42})
    finally:
        session.cleanup()


@pytest.mark.parametrize("mode", PERMISSION_MODES)
async def test_permission_checker_enforces_path_sandbox_across_all_modes(
    tmp_path: Path, mode: PermissionMode,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    session = SessionDirectory()
    try:
        log_path = session.create_log()
        checker = PermissionChecker(PathSandbox(project, session=session))

        # Layer 2 denies out-of-sandbox file paths and run_command.cwd in every mode.
        outside_cases: tuple[tuple[str, dict[str, object], ToolCategory], ...] = (
            ("read_file", {"path": "../outside/secret.txt"}, "read"),
            ("write_file", {"path": str(outside / "new.txt"), "content": "x"}, "write"),
            ("edit_file", {"path": str(outside / "edit.txt"), "edits": []}, "write"),
            ("find_files", {"pattern": "*", "path": str(outside)}, "read"),
            ("search_content", {"pattern": "x", "path": str(outside)}, "read"),
            ("run_command", {"command": "ls", "cwd": str(outside)}, "execute"),
        )
        for tool_name, params, category in outside_cases:
            decision = await checker.check(tool_name, params, category=category, mode=mode)
            assert decision.effect == "deny"
            assert decision.layer == "path_sandbox"
            assert decision.reason

        # SessionDirectory is allowed for read tools and denied for write tools and run_command.cwd.
        for tool_name, read_params in (
            ("read_file", {"path": str(log_path)}),
            ("find_files", {"pattern": "*.log", "path": str(session.path)}),
            ("search_content", {"pattern": "x", "path": str(log_path)}),
        ):
            allowed = await checker.check(tool_name, read_params, category="read", mode=mode)
            assert allowed.effect == ("ask" if mode == "strict" else "allow")

        session_write_cases: tuple[tuple[str, dict[str, object], ToolCategory], ...] = (
            ("write_file", {"path": str(log_path), "content": "overwrite"}, "write"),
            ("edit_file", {"path": str(log_path), "edits": []}, "write"),
            ("run_command", {"command": "ls", "cwd": str(session.path)}, "execute"),
            ("run_command", {"command": "ls", "cwd": str(session.path)}, "read"),
        )
        for tool_name, params, category in session_write_cases:
            denied = await checker.check(tool_name, params, category=category, mode=mode)
            assert denied.effect == "deny"
            assert denied.layer == "path_sandbox"

        # Layer 1 takes precedence over Layer 2 when a command is both dangerous and outside cwd.
        both = await checker.check(
            "run_command", {"command": "rm -rf /", "cwd": str(outside)}, category="execute", mode=mode,
        )
        assert both.effect == "deny"
        assert both.layer == "dangerous_command"

        # Layer 2 does not regex-parse command text for paths.
        cmd_with_abs_arg = await checker.check(
            "run_command", {"command": "echo /etc/passwd", "cwd": None}, category="execute", mode=mode,
        )
        assert cmd_with_abs_arg.effect == ("allow" if mode == "bypassPermissions" else "ask")
    finally:
        session.cleanup()


def _tool_call(call_id: str, name: str, payload: dict[str, object]) -> tuple[str, str, tuple[str, ...]]:
    return (call_id, name, (json.dumps(payload),))


def _assert_sandbox_denied(event: ToolFinished) -> None:
    assert event.duration_seconds is None
    assert event.result.status == "error"
    assert event.result.error_code == "permission_denied"
    assert event.result.details["denied_by"] == "path_sandbox"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", PERMISSION_MODES)
async def test_agent_hard_denies_path_escape_skips_later_groups_and_continues_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, mode: PermissionMode,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / "notes.txt").write_text("inside\n", encoding="utf-8")
    (project / "escape_dir").symlink_to(outside)
    monkeypatch.chdir(project)

    calls = (
        read_call("read_ok", "notes.txt"),
        _tool_call("write_escape", "write_file", {"path": "escape_dir/new_a/new_b/pwn.txt", "content": "bad"}),
        _tool_call("write_after", "write_file", {"path": "after.txt", "content": "must skip"}),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)),
        ControlledSSE(reply_events(protocol, text="Stayed inside workspace.")),
    ])
    async with create_agent(
        provider_config(protocol), transport=transport, permission_mode=mode,
    ) as agent:
        # Moving process cwd after startup must not change sandbox anchoring.
        monkeypatch.chdir(tmp_path)
        events: list[AgentEvent] = []
        async for event in agent.stream_reply("write files"):
            events.append(event)
            if isinstance(event, PermissionRequested):
                assert event.call_id == "read_ok"
                agent.resolve_permission(event.request_id, "allow_once")

    assert not (outside / "new_a").exists()
    assert not (project / "after.txt").exists()
    assert [event.call_id for event in events if isinstance(event, ToolStarted)] == ["read_ok"]
    finished = {event.call_id: event for event in events if isinstance(event, ToolFinished)}
    assert finished["read_ok"].result.status == "success"
    _assert_sandbox_denied(finished["write_escape"])
    assert finished["write_after"].duration_seconds is None
    assert finished["write_after"].result.status == "skipped"
    assert [event.text for event in events if isinstance(event, ReplyCompleted)] == ["Stayed inside workspace."]
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"

    fed_back = dict(result_pairs(protocol, transport.requests[1]))
    assert fed_back["read_ok"]["status"] == "success"
    assert fed_back["write_escape"]["error_code"] == "permission_denied"
    assert fed_back["write_escape"]["details"]["denied_by"] == "path_sandbox"
    assert fed_back["write_after"]["status"] == "skipped"


async def test_agent_parallel_read_group_keeps_allowed_read_and_skips_later_write_on_sandbox_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / "notes.txt").write_text("inside\n", encoding="utf-8")
    (outside / "secret.txt").write_text("secret\n", encoding="utf-8")
    (project / "loop_a").symlink_to(project / "loop_b")
    (project / "loop_b").symlink_to(project / "loop_a")
    monkeypatch.chdir(project)

    calls = (
        read_call("read_ok", "notes.txt"),
        read_call("read_escape", "../outside/secret.txt"),
        read_call("read_loop", "loop_a"),
        _tool_call("write_after", "write_file", {"path": "after.txt", "content": "must skip"}),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", calls)),
        ControlledSSE(reply_events("anthropic", text="Recovered from read denial.")),
    ])
    async with create_agent(provider_config("anthropic"), transport=transport) as agent:
        events = [event async for event in agent.stream_reply("inspect files")]

    assert not (project / "after.txt").exists()
    assert [event.call_id for event in events if isinstance(event, ToolStarted)] == ["read_ok"]
    finished = {event.call_id: event for event in events if isinstance(event, ToolFinished)}
    assert finished["read_ok"].result.status == "success"
    for denied_id in ("read_escape", "read_loop"):
        _assert_sandbox_denied(finished[denied_id])
    assert finished["write_after"].duration_seconds is None
    assert finished["write_after"].result.status == "skipped"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_agent_allows_reading_truncated_session_log_and_blocks_modifying_session_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    script = project / "emit.py"
    script.write_text(
        "import sys\nfor n in range(1, 2005):\n    sys.stdout.write(f'LINE-{n}\\n')\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project)

    requests: list[httpx.Request] = []
    captured_log: list[Path] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        step = len(requests)
        calls: tuple[tuple[str, str, tuple[str, ...]], ...]
        if step == 1:
            calls = (command_call("cmd", f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"),)
            stream = ControlledSSE(batch_events(protocol, calls))
        elif step == 2:
            pairs = dict(result_pairs(protocol, request))
            log_path = Path(str(pairs["cmd"]["details"]["log_path"]))
            captured_log.append(log_path)
            calls = (
                _tool_call("read_log", "read_file", {"path": str(log_path), "offset": 1, "limit": 2}),
                _tool_call("find_log", "find_files", {"pattern": "*.log", "path": str(log_path.parent)}),
                _tool_call("search_log", "search_content", {"pattern": "LINE-1$", "path": str(log_path)}),
            )
            stream = ControlledSSE(batch_events(protocol, calls))
        elif step == 3:
            log_path = captured_log[0]
            calls = (_tool_call("write_session", "write_file", {"path": str(log_path.parent / "evil.txt"), "content": "no"}),)
            stream = ControlledSSE(batch_events(protocol, calls))
        elif step == 4:
            log_path = captured_log[0]
            calls = (
                _tool_call(
                    "edit_log",
                    "edit_file",
                    {"path": str(log_path), "edits": [{"old_text": "LINE-1", "new_text": "HACKED"}]},
                ),
            )
            stream = ControlledSSE(batch_events(protocol, calls))
        elif step == 5:
            log_path = captured_log[0]
            calls = (_tool_call("cwd_session", "run_command", {"command": "pwd", "cwd": str(log_path.parent)}),)
            stream = ControlledSSE(batch_events(protocol, calls))
        else:
            stream = ControlledSSE(reply_events(protocol, text="Read log and respected read-only boundary."))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    async with create_agent(
        provider_config(protocol), transport=httpx.MockTransport(respond), permission_mode="bypassPermissions",
    ) as agent:
        events = [event async for event in agent.stream_reply("run noisy command and inspect log")]

    assert len(captured_log) == 1
    finished = {event.call_id: event for event in events if isinstance(event, ToolFinished)}
    started = [event.call_id for event in events if isinstance(event, ToolStarted)]

    # Read tools succeeded on SessionDirectory
    assert finished["read_log"].result.status == "success"
    assert "LINE-1" in finished["read_log"].result.output
    assert finished["find_log"].result.status == "success"
    assert captured_log[0].name in finished["find_log"].result.output
    assert finished["search_log"].result.status == "success"
    assert "LINE-1" in finished["search_log"].result.output
    for read_id in ("cmd", "read_log", "find_log", "search_log"):
        assert read_id in started

    # Write tools and run_command.cwd were hard-denied without starting
    for denied_id in ("write_session", "edit_log", "cwd_session"):
        assert denied_id not in started
        _assert_sandbox_denied(finished[denied_id])


async def test_agent_supports_allowed_paths_and_does_not_block_command_text_or_search_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home_docs = home / "docs"
    home_docs.mkdir(parents=True)
    (home_docs / "guide.txt").write_text("guide content\n", encoding="utf-8")
    sibling = tmp_path / "shared"
    sibling.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret\n", encoding="utf-8")

    project = tmp_path / "project"
    project.mkdir()
    (project / "local.txt").write_text("hello world\n", encoding="utf-8")
    # Symlink to outside exists inside project; search/find on "." still works while input path escape is blocked.
    (project / "link_outside").symlink_to(outside)

    bash = shutil.which("bash")
    assert bash is not None
    wrapper = project / "record-bash"
    wrapper.write_text(f'#!/bin/sh\ntouch bash-ran.txt\nexec {shlex.quote(bash)} "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)

    calls_step1 = (
        _tool_call("read_home", "read_file", {"path": str(home_docs / "guide.txt")}),
        _tool_call("find_root", "find_files", {"pattern": "*.txt", "path": "."}),
        _tool_call("search_root", "search_content", {"pattern": "hello", "path": "."}),
        _tool_call("write_shared", "write_file", {"path": "../shared/out.txt", "content": "shared ok\n"}),
        command_call("cmd_text", "printf '/etc/passwd'"),
    )
    calls_step2 = (
        _tool_call("find_escape", "find_files", {"pattern": "*", "path": "link_outside"}),
    )
    calls_step3 = (
        _tool_call("search_escape", "search_content", {"pattern": "secret", "path": "link_outside"}),
    )
    calls_step4 = (
        _tool_call("cwd_escape", "run_command", {"command": "pwd", "cwd": "../outside"}),
    )
    calls_step5 = (
        _tool_call(
            "bounce_escape",
            "write_file",
            {"path": "../outside/new_dir/../../project/ok.txt", "content": "should not create outside dir"},
        ),
    )

    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", calls_step1)),
        ControlledSSE(batch_events("anthropic", calls_step2)),
        ControlledSSE(batch_events("anthropic", calls_step3)),
        ControlledSSE(batch_events("anthropic", calls_step4)),
        ControlledSSE(batch_events("anthropic", calls_step5)),
        ControlledSSE(reply_events("anthropic", text="All checks verified.")),
    ])
    async with create_client(
        provider_config("anthropic"),
        transport=transport,
        bash=str(wrapper),
        permission_mode="bypassPermissions",
        allowed_paths=("~/docs", "../shared"),
    ) as agent:
        events = [event async for event in agent.stream_reply("run mixed sandbox checks")]

    finished = {event.call_id: event for event in events if isinstance(event, ToolFinished)}
    started = [event.call_id for event in events if isinstance(event, ToolStarted)]

    assert finished["read_home"].result.status == "success"
    assert "guide content" in finished["read_home"].result.output
    assert finished["find_root"].result.status == "success"
    assert "local.txt" in finished["find_root"].result.output
    assert finished["search_root"].result.status == "success"
    assert "hello world" in finished["search_root"].result.output
    assert finished["write_shared"].result.status == "success"
    assert (sibling / "out.txt").read_text(encoding="utf-8") == "shared ok\n"
    assert finished["cmd_text"].result.status == "success"
    assert "/etc/passwd" in finished["cmd_text"].result.output
    assert (project / "bash-ran.txt").exists()
    assert not (outside / "new_dir").exists()
    assert not (project / "ok.txt").exists()

    for denied_id in ("find_escape", "search_escape", "cwd_escape", "bounce_escape"):
        assert denied_id not in started
        _assert_sandbox_denied(finished[denied_id])





