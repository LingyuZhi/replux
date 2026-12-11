"""Layered YAML permissions configuration and Layer 3 rule engine."""

import asyncio
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import traceback

import pytest
from textual.widgets import Static, TextArea

from replux.agent import create_agent
from replux.cli import create_app
from replux.config import ConfigError, load_permissions_config
from replux.events import AgentEvent, PermissionRequested, ReplyCompleted, ToolFinished, ToolStarted, TurnFinished
from replux.llm import create_client
from replux.permissions import (
    PERMISSION_MODES,
    PathSandbox,
    PermissionChecker,
    PermissionLayerConfig,
    PermissionMode,
    PermissionsConfig,
    RuleEngine,
    RuleMatch,
    parse_rule,
)
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_config import VALID_YAML
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, read_call, result_pairs


@pytest.mark.parametrize(
    ("raw", "expected_tool", "expected_pattern"),
    [
        ("*", "*", None),
        ("read_file", "read_file", None),
        ("custom-tool_2", "custom-tool_2", None),
        ("read_file(**/.env*)", "read_file", "**/.env*"),
        ("read_file(.)", "read_file", "."),
        ("read_file(a/b/file(1).txt)", "read_file", "a/b/file(1).txt"),
        ('run_command(python -c "print(1)")', "run_command", 'python -c "print(1)"'),
        ('run_command(python -c "print((1 + 2))")', "run_command", 'python -c "print((1 + 2))"'),
        ("run_command(echo \\*)", "run_command", "echo \\*"),
        ("run_command(pytest*)", "run_command", "pytest*"),
    ],
)
def test_parse_rule_accepts_wildcard_tool_and_pattern_forms(
    raw: str, expected_tool: str, expected_pattern: str | None,
) -> None:
    parsed = parse_rule(raw)
    assert parsed.raw == raw
    assert parsed.tool_name == expected_tool
    assert parsed.pattern == expected_pattern


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "   ",
        " *",
        "* ",
        "**",
        " read_file",
        "read_file ",
        "read_*",
        "read file",
        "read_file()",
        "read_file(   )",
        "read_file(foo",
        "read_file)",
        "read_file(foo)bar",
        "read_file(foo) ",
        "(foo)",
        "*(foo)",
        "read file(foo)",
        "read_file\n(foo)",
        "read_file(a\x00b)",
        "a" * 65,
    ],
)
def test_parse_rule_rejects_malformed_syntax(invalid: str) -> None:
    with pytest.raises(ValueError):
        parse_rule(invalid)


@pytest.mark.parametrize(
    ("pattern", "target_path", "should_match"),
    [
        # * does not cross /
        ("*.py", "app.py", True),
        ("*.py", "src/app.py", False),
        ("src/*.py", "src/app.py", True),
        ("src/*.py", "src/sub/app.py", False),
        ("*", "README.md", True),
        ("*", ".", True),
        ("*", "src/app.py", False),
        # ** crosses zero or more directories
        ("**/.env*", ".env", True),
        ("**/.env*", ".env.local", True),
        ("**/.env*", "sub/.env", True),
        ("**/.env*", "a/b/c/.env.prod", True),
        ("**/.env*", "my.env", False),
        ("**/.env*", "a/my.env", False),
        ("**/.env*", ".env/child", False),
        ("src/**/test_*.py", "src/test_a.py", True),
        ("src/**/test_*.py", "src/unit/test_a.py", True),
        ("src/**/test_*.py", "src/a/b/test_a.py", True),
        ("src/**/test_*.py", "src2/test_a.py", False),
        ("src/**/test_*.py", "test_a.py", False),
        ("secrets/**", "secrets/key.pem", True),
        ("secrets/**", "secrets/a/b/key.pem", True),
        ("secrets/**", "secrets", False),
        ("secrets/**", "secrets2/key.pem", False),
        ("**", ".", True),
        ("**", "a/b/c.txt", True),
        ("**/**/*.py", "app.py", True),
        ("**/**/*.py", "a/b/app.py", True),
        ("a/**/**/b", "a/b", True),
        ("a/**/**/b", "a/x/y/b", True),
        ("a**/**b", "ab", False),
        ("a**/**b", "a/b", True),
        ("a**/**b", "ax/yb", True),
        # ? matches a single non-/ character
        ("src/a?c.py", "src/abc.py", True),
        ("src/a?c.py", "src/a/c.py", False),
        ("src/a?c.py", "src/ac.py", False),
        # Root directory normalizes to "."
        (".", ".", True),
        (".", "./", True),
        (".", "sub/..", True),
        (".", "a", False),
        # Backslash escapes literal wildcards and backslash
        (r"notes\*.txt", "notes*.txt", True),
        (r"notes\*.txt", "notes1.txt", False),
        (r"what\?.txt", "what?.txt", True),
        (r"what\?.txt", "what1.txt", False),
        (r"*\*", "foo*", True),
        (r"*\*", "a/foo*", False),
        (r"\**", "*foo", True),
        (r"\**", "*foo/bar", False),
        (r"\*\*/.env", "**/.env", True),
        (r"\*\*/.env", ".env", False),
        # Regex metacharacters and brackets are literal characters
        ("pages/[id].tsx", "pages/[id].tsx", True),
        ("pages/[id].tsx", "pages/i.tsx", False),
        ("docs/a+b$1^2{3}|4.txt", "docs/a+b$1^2{3}|4.txt", True),
        ("docs/report (final).md", "docs/report (final).md", True),
    ],
)
def test_rule_engine_path_glob_semantics_for_file_tools(
    tmp_path: Path, pattern: str, target_path: str, should_match: bool,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    engine = RuleEngine(project, project=PermissionLayerConfig(deny=(f"read_file({pattern})",)))

    match = engine.evaluate("read_file", {"path": target_path})
    if should_match:
        assert match == RuleMatch(effect="deny", scope="project", rule=f"read_file({pattern})")
    else:
        assert match is None


def test_rule_engine_normalizes_file_tool_paths_symlinks_defaults_and_external_roots(tmp_path: Path) -> None:
    project = tmp_path / "project"
    sub = project / "sub"
    sub.mkdir(parents=True)
    (project / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (project / "env_link").symlink_to(project / ".env")

    external = tmp_path / "shared"
    external.mkdir()
    (external / ".env.prod").write_text("SECRET=2\n", encoding="utf-8")
    (external / "guide.md").write_text("hi\n", encoding="utf-8")

    external_resolved = external.resolve()
    engine = RuleEngine(
        project,
        project=PermissionLayerConfig(
            deny=(
                "read_file(**/.env*)",
                f"write_file({external_resolved.as_posix()}/*.md)",
                "find_files(.)",
                "search_content(.)",
                "edit_file(sub/*.py)",
            ),
        ),
    )

    # All five file tools normalize relative paths, ./, .., symlinks, default ".", and external abs paths.
    assert engine.evaluate("read_file", {"path": "./.env"}) == RuleMatch("deny", "project", "read_file(**/.env*)")
    assert engine.evaluate("read_file", {"path": "sub/../.env"}) == RuleMatch("deny", "project", "read_file(**/.env*)")
    assert engine.evaluate("read_file", {"path": "env_link"}) == RuleMatch("deny", "project", "read_file(**/.env*)")
    assert engine.evaluate("read_file", {"path": str(external / ".env.prod")}) == RuleMatch(
        "deny", "project", "read_file(**/.env*)",
    )
    assert engine.evaluate("write_file", {"path": str(external / "guide.md")}) == RuleMatch(
        "deny", "project", f"write_file({external_resolved.as_posix()}/*.md)",
    )
    assert engine.evaluate("write_file", {"path": str(external / "nested" / "guide.md")}) is None
    assert engine.evaluate("find_files", {"pattern": "*.py"}) == RuleMatch("deny", "project", "find_files(.)")
    assert engine.evaluate("search_content", {"pattern": "TODO"}) == RuleMatch("deny", "project", "search_content(.)")
    assert engine.evaluate("find_files", {"pattern": "*.py", "path": str(project)}) == RuleMatch(
        "deny", "project", "find_files(.)",
    )
    assert engine.evaluate("edit_file", {"path": "./sub/app.py"}) == RuleMatch("deny", "project", "edit_file(sub/*.py)")


@pytest.mark.parametrize(
    ("rule", "command", "should_match"),
    [
        ("run_command(pytest*)", "pytest", True),
        ("run_command(pytest*)", "  pytest tests/test_config.py  \n", True),
        ("run_command(pytest*)", "uv run pytest", False),
        ("run_command(git *)", "git diff src/a.py", True),
        ("run_command(git status)", "  git status  ", True),
        ("run_command(git status)", "git status -s", False),
        ('run_command(python -c "print(1)")', 'python -c "print(1)"', True),
        ('run_command(python -c "print(1)")', 'python -c "print(2)"', False),
        ("run_command(echo a?c)", "echo abc", True),
        ("run_command(echo a?c)", "echo a/c", True),
        ("run_command(echo a?c)", "echo a c", True),
        ("run_command(echo a?c)", "echo ac", False),
        (r"run_command(echo \*)", "echo *", True),
        (r"run_command(echo \*)", "echo hello", False),
        (r"run_command(echo a\?c)", "echo a?c", True),
        (r"run_command(echo a\?c)", "echo abc", False),
        (r"run_command(echo a\\b)", r"echo a\b", True),
        (r"run_command(echo a\\*)", r"echo a\xyz", True),
        (r"run_command(rg '\d+' src/)", r"rg '\d+' src/", True),
        ("run_command(*)", "line1\nline2", True),
        ("run_command(test [ -f a+b$1 ])", "test [ -f a+b$1 ]", True),
        ("run_command(test [ -f a+b$1 ])", "test - -f a+b$1 ]", False),
        ("run_command", "anything at all", True),
        ("*", "anything at all", True),
    ],
)
def test_rule_engine_string_glob_semantics_for_run_command(
    tmp_path: Path, rule: str, command: str, should_match: bool,
) -> None:
    engine = RuleEngine(tmp_path, project=PermissionLayerConfig(allow=(rule,)))
    match = engine.evaluate("run_command", {"command": command})
    if should_match:
        assert match == RuleMatch(effect="allow", scope="project", rule=rule)
    else:
        assert match is None


def test_rule_engine_enforces_four_layer_priority_and_same_layer_precedence(tmp_path: Path) -> None:
    engine = RuleEngine(
        tmp_path,
        user=PermissionLayerConfig(
            allow=("*",),
            ask=("run_command(git *)",),
            deny=("run_command(git push*)",),
        ),
        project=PermissionLayerConfig(
            allow=("read_file(**)", "run_command(git push origin feature)"),
            ask=("read_file(config/**)",),
            deny=("read_file(**/.env*)", "read_file(config/secret.yaml)"),
        ),
        local=PermissionLayerConfig(
            allow=("read_file(.env.local)",),
            ask=("read_file(config/dev.yaml)",),
            deny=("run_command(git status)",),
        ),
        session=PermissionLayerConfig(
            allow=("run_command(git status)",),
        ),
    )

    # Same layer: deny > ask > allow
    assert engine.evaluate("read_file", {"path": "config/secret.yaml"}) == RuleMatch(
        "deny", "project", "read_file(config/secret.yaml)",
    )
    assert engine.evaluate("read_file", {"path": "config/app.yaml"}) == RuleMatch(
        "ask", "project", "read_file(config/**)",
    )
    assert engine.evaluate("read_file", {"path": "README.md"}) == RuleMatch(
        "allow", "project", "read_file(**)",
    )
    assert engine.evaluate("run_command", {"command": "git push origin main"}) == RuleMatch(
        "deny", "user", "run_command(git push*)",
    )
    assert engine.evaluate("run_command", {"command": "git diff"}) == RuleMatch(
        "ask", "user", "run_command(git *)",
    )
    assert engine.evaluate("run_command", {"command": "pytest"}) == RuleMatch(
        "allow", "user", "*",
    )

    # Cross-layer: Session > Local > Project > User (first matching higher layer wins)
    assert engine.evaluate("run_command", {"command": "git push origin feature"}) == RuleMatch(
        "allow", "project", "run_command(git push origin feature)",
    )
    assert engine.evaluate("read_file", {"path": ".env.local"}) == RuleMatch(
        "allow", "local", "read_file(.env.local)",
    )
    assert engine.evaluate("read_file", {"path": ".env"}) == RuleMatch(
        "deny", "project", "read_file(**/.env*)",
    )
    assert engine.evaluate("run_command", {"command": "git status"}) == RuleMatch(
        "allow", "session", "run_command(git status)",
    )

    # Adding a session deny overrides session allow (same-layer deny > allow) and all lower layers.
    engine.add_session_rule("run_command(git status)", effect="deny")
    assert engine.evaluate("run_command", {"command": "git status"}) == RuleMatch(
        "deny", "session", "run_command(git status)",
    )

    # Cross-layer: higher layer ask overrides lower layer deny
    ask_over_deny = RuleEngine(
        tmp_path,
        user=PermissionLayerConfig(deny=("run_command(git push*)",)),
        project=PermissionLayerConfig(ask=("run_command(git push origin feature)",)),
    )
    assert ask_over_deny.evaluate("run_command", {"command": "git push origin feature"}) == RuleMatch(
        "ask", "project", "run_command(git push origin feature)",
    )

    # Unknown custom tool matches bare tool and *, not tool(pattern).
    custom_engine = RuleEngine(
        tmp_path,
        project=PermissionLayerConfig(deny=("custom_tool(abc)",), allow=("custom_tool",)),
    )
    assert custom_engine.evaluate("custom_tool", {"value": "abc"}) == RuleMatch("allow", "project", "custom_tool")

    # Invalid parameter shapes and invalid session rule inputs fail fast.
    with pytest.raises(KeyError):
        engine.evaluate("read_file", {})
    with pytest.raises(TypeError, match="path"):
        engine.evaluate("read_file", {"path": 123})
    with pytest.raises(TypeError, match="path"):
        engine.evaluate("find_files", {"path": None})
    with pytest.raises(TypeError, match="command"):
        engine.evaluate("run_command", {"command": 123})
    with pytest.raises(ValueError, match="effect"):
        engine.add_session_rule("read_file", effect="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        engine.add_session_rule("read_file()")


def test_load_permissions_config_reads_three_default_layers_and_treats_missing_as_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))

    # All three files missing -> empty config
    empty = load_permissions_config(project)
    assert empty == PermissionsConfig()
    assert empty.default_mode is None
    assert empty.allowed_paths == ()

    # User layer only
    user_file = home / ".replux" / "permissions.yaml"
    user_file.parent.mkdir()
    user_file.write_text(
        "mode: strict\n"
        "allowed_paths:\n"
        "  - ~/shared\n"
        "deny:\n"
        "  - read_file(**/.env*)\n",
        encoding="utf-8",
    )
    loaded = load_permissions_config(project)
    assert loaded.default_mode == "strict"
    assert loaded.allowed_paths == ("~/shared",)
    assert loaded.user.deny == ("read_file(**/.env*)",)
    assert loaded.project == PermissionLayerConfig()
    assert loaded.local == PermissionLayerConfig()

    # Add project layer (overrides user mode, unions allowed_paths)
    project_file = project / ".replux" / "permissions.yaml"
    project_file.parent.mkdir()
    project_file.write_text(
        "mode: acceptEdits\n"
        "allowed_paths:\n"
        "  - ../team-shared\n"
        "allow:\n"
        "  - run_command(pytest*)\n"
        "ask:\n"
        "  - run_command(git push*)\n",
        encoding="utf-8",
    )
    loaded = load_permissions_config(project)
    assert loaded.default_mode == "acceptEdits"
    assert loaded.allowed_paths == ("~/shared", "../team-shared")
    assert loaded.project.allow == ("run_command(pytest*)",)
    assert loaded.project.ask == ("run_command(git push*)",)

    # Add local layer (overrides project and user mode, unions allowed_paths)
    local_file = project / ".replux" / "permissions.local.yaml"
    local_file.write_text(
        "mode: default\n"
        "allowed_paths:\n"
        "  - ../personal\n"
        "allow:\n"
        "  - read_file(.env.local)\n",
        encoding="utf-8",
    )
    loaded = load_permissions_config(project)
    assert loaded.default_mode == "default"
    assert loaded.allowed_paths == ("~/shared", "../team-shared", "../personal")
    assert loaded.local.allow == ("read_file(.env.local)",)


def test_load_permissions_config_explicit_paths_isolate_from_host_home_and_accept_empty_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Point HOME at an unreadable/invalid file to prove explicit user_path never touches HOME.
    host_home = tmp_path / "host_home"
    host_perm = host_home / ".replux" / "permissions.yaml"
    host_perm.parent.mkdir(parents=True)
    host_perm.write_text("invalid: [broken\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(host_home))

    project = tmp_path / "project"
    project.mkdir()
    (project / ".replux").mkdir()
    (project / ".replux" / "permissions.yaml").write_text("invalid: [broken\n", encoding="utf-8")

    explicit_user = tmp_path / "explicit-user.yaml"
    explicit_project = tmp_path / "explicit-project.yaml"
    explicit_local = tmp_path / "explicit-local.yaml"
    explicit_user.write_text("# comment-only permissions file\n", encoding="utf-8")
    explicit_project.write_text("{}\n", encoding="utf-8")
    # explicit_local intentionally missing

    loaded = load_permissions_config(
        project,
        user_path=explicit_user,
        project_path=explicit_project,
        local_path=explicit_local,
    )
    assert loaded == PermissionsConfig()

    # Zero-byte empty file is also valid empty configuration.
    explicit_user.write_text("", encoding="utf-8")
    assert load_permissions_config(
        project,
        user_path=explicit_user,
        project_path=explicit_project,
        local_path=explicit_local,
    ) == PermissionsConfig()


@pytest.mark.parametrize("layer_name", ["user", "project", "local"])
@pytest.mark.parametrize(
    "document",
    [
        "null\n",
        "~\n",
        "[]\n",
        "- read_file(secret-never-display)\n",
        '"secret-never-display"\n',
        "42\n",
        "true\n",
        "allow: [secret-never-display\n",
        "mode: strict\n---\nmode: default\n",
        "mode: strict\nmode: default\n",
        "allow:\n  - read_file(a)\nallow:\n  - read_file(duplicate-secret)\n",
        "secret-never-display: []\n",
        "? [secret-never-display]\n: []\n",
        "mode: !!timestamp 2026-01-01\n",
        "mode: null\n",
        "mode: true\n",
        "mode: 42\n",
        "mode: []\n",
        "mode: ''\n",
        "mode: secret-never-display\n",
        "allowed_paths: null\n",
        "allowed_paths: /tmp/secret-never-display\n",
        "allowed_paths: {}\n",
        "allowed_paths: [null]\n",
        "allowed_paths: [123]\n",
        "allowed_paths: ['']\n",
        "allowed_paths: ['   ']\n",
        'allowed_paths: ["secret-never-display\\0"]\n',
        "allow: null\n",
        "allow: 'read_file(*)'\n",
        "allow: {}\n",
        "allow: [123]\n",
        "allow: [null]\n",
        "allow: ['']\n",
        "allow: ['read_file()']\n",
        "allow: ['read_file(   )']\n",
        "allow: ['read_file(secret-never-display']\n",
        "allow: ['*(secret-never-display)']\n",
        "allow: ['bad tool(secret-never-display)']\n",
        "ask: ['read_file(secret-never-display)trailing']\n",
        "deny: ['**']\n",
        "deny: ['read_file)']\n",
    ],
)
def test_load_permissions_config_rejects_invalid_yaml_without_leaking_values(
    tmp_path: Path, layer_name: str, document: str,
) -> None:
    paths = {
        "user": tmp_path / "user.yaml",
        "project": tmp_path / "project.yaml",
        "local": tmp_path / "local.yaml",
    }
    paths[layer_name].write_text(document, encoding="utf-8")

    with pytest.raises(ConfigError) as caught:
        load_permissions_config(
            tmp_path,
            user_path=paths["user"],
            project_path=paths["project"],
            local_path=paths["local"],
        )

    displayed = "".join(traceback.format_exception(caught.value))
    assert layer_name in str(caught.value).lower()
    assert "secret-never-display" not in displayed
    assert "duplicate-secret" not in displayed


def test_load_permissions_config_rejects_unreadable_directory_invalid_utf8_and_broken_symlink(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.yaml"

    # Directory in place of file
    dir_path = tmp_path / "as_dir.yaml"
    dir_path.mkdir()
    with pytest.raises(ConfigError, match="user"):
        load_permissions_config(tmp_path, user_path=dir_path, project_path=missing, local_path=missing)

    # Invalid UTF-8 bytes
    bad_utf8 = tmp_path / "bad_utf8.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00secret-never-display")
    with pytest.raises(ConfigError) as utf8_err:
        load_permissions_config(tmp_path, user_path=missing, project_path=bad_utf8, local_path=missing)
    assert "secret-never-display" not in "".join(traceback.format_exception(utf8_err.value))

    # Broken symlink
    broken_link = tmp_path / "broken.yaml"
    broken_link.symlink_to(tmp_path / "nonexistent.yaml")
    with pytest.raises(ConfigError, match="local"):
        load_permissions_config(tmp_path, user_path=missing, project_path=missing, local_path=broken_link)

    # Unreadable file (skip if running as root where chmod 000 is still readable)
    if os.geteuid() != 0:
        unreadable = tmp_path / "unreadable.yaml"
        unreadable.write_text("mode: strict\n", encoding="utf-8")
        unreadable.chmod(0)
        try:
            with pytest.raises(ConfigError, match="project"):
                load_permissions_config(tmp_path, user_path=missing, project_path=unreadable, local_path=missing)
        finally:
            unreadable.chmod(stat.S_IRUSR | stat.S_IWUSR)


@pytest.mark.parametrize("mode", PERMISSION_MODES)
async def test_permission_checker_orders_layer1_layer2_before_layer3_and_hard_denies_rules(
    tmp_path: Path, mode: PermissionMode,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    rules = RuleEngine(
        project,
        session=PermissionLayerConfig(allow=("run_command(rm -rf /)", "read_file(**)")),
        project=PermissionLayerConfig(
            deny=("read_file(**/.env*)",),
            ask=("run_command(git push*)",),
            allow=("run_command(pytest*)",),
        ),
    )
    checker = PermissionChecker(PathSandbox(project), rules)

    # Layer 1 cannot be bypassed by session allow.
    danger = await checker.check("run_command", {"command": "rm -rf /"}, category="execute", mode=mode)
    assert danger.effect == "deny"
    assert danger.layer == "dangerous_command"

    # Layer 2 cannot be bypassed by session allow.
    escape = await checker.check("read_file", {"path": str(outside / "secret.txt")}, category="read", mode=mode)
    assert escape.effect == "deny"
    assert escape.layer == "path_sandbox"

    # Layer 3 winning deny hard-denies in all five modes (including bypassPermissions).
    deny_only = PermissionChecker(
        PathSandbox(project),
        RuleEngine(project, project=PermissionLayerConfig(deny=("read_file(**/.env*)",))),
    )
    denied = await deny_only.check("read_file", {"path": "sub/.env.local"}, category="read", mode=mode)
    assert denied.effect == "deny"
    assert denied.layer == "rule"
    assert ".env" in denied.reason

    # Layer 3 ask and allow verdicts surface from rule layer (bypassPermissions overrides ask to allow).
    asked = await checker.check("run_command", {"command": "git push origin main"}, category="execute", mode=mode)
    if mode == "bypassPermissions":
        assert asked.effect == "allow"
        assert asked.layer == "mode"
    else:
        assert asked.effect == "ask"
        assert asked.layer == "rule"

    allowed = await checker.check("run_command", {"command": "pytest tests/"}, category="execute", mode=mode)
    if mode == "strict":
        assert allowed.effect == "ask"
        assert allowed.layer == "mode"
    else:
        assert allowed.effect == "allow"
        assert allowed.layer == "rule"


async def test_cli_create_app_mode_precedence_and_invalid_permissions_exit_code_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    provider = tmp_path / "provider.yaml"
    provider.write_text(VALID_YAML, encoding="utf-8")

    user_perm = tmp_path / "user.yaml"
    project_perm = tmp_path / "project.yaml"
    local_perm = tmp_path / "local.yaml"

    async def active_mode(extra_argv: list[str] = []) -> str:
        transport = RecordingTransport(ControlledSSE())
        app = create_app(
            ["--config", str(provider), *extra_argv],
            transport=transport,
            user_path=user_perm,
            project_path=project_perm,
            local_path=local_perm,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            return str(app.query_one("#permission-mode", Static).content)

    # Fallback default is "default" when no file sets mode
    assert await active_mode() == "default"

    # User mode applies when project and local are absent
    user_perm.write_text("mode: strict\n", encoding="utf-8")
    assert await active_mode() == "strict"

    # Project mode overrides user mode
    project_perm.write_text("mode: acceptEdits\n", encoding="utf-8")
    assert await active_mode() == "acceptEdits"

    # Local mode overrides project and user modes
    local_perm.write_text("mode: default\n", encoding="utf-8")
    assert await active_mode() == "default"

    # CLI --permission-mode overrides all three YAML layers
    assert await active_mode(["--permission-mode", "auto"]) == "auto"

    # Invalid permissions YAML exits with code 2, sends no requests, and leaks no config values
    project_perm.write_text("deny:\n  - read_file(secret-never-display\n", encoding="utf-8")
    bad_transport = RecordingTransport(ControlledSSE())
    with pytest.raises(SystemExit) as caught:
        create_app(
            ["--config", str(provider)],
            transport=bad_transport,
            user_path=user_perm,
            project_path=project_perm,
            local_path=local_perm,
        )
    assert caught.value.code == 2
    assert bad_transport.requests == []
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "secret-never-display" not in captured.err
    assert "\x1b[?1049h" not in captured.out


def _tool_call(call_id: str, name: str, payload: dict[str, object]) -> tuple[str, str, tuple[str, ...]]:
    return (call_id, name, (json.dumps(payload),))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("mode", PERMISSION_MODES)
async def test_agent_hard_denies_winning_rule_skips_later_groups_and_feeds_back_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, mode: PermissionMode,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.txt").write_text("public\n", encoding="utf-8")
    (project / ".env").write_text("API_SECRET=topsecret\n", encoding="utf-8")
    monkeypatch.chdir(project)

    user_perm = tmp_path / "user.yaml"
    project_perm = tmp_path / "project.yaml"
    local_perm = tmp_path / "local.yaml"
    project_perm.write_text("deny:\n  - read_file(**/.env*)\n", encoding="utf-8")

    calls = (
        read_call("read_ok", "notes.txt"),
        read_call("read_env", ".env"),
        _tool_call("write_after", "write_file", {"path": "after.txt", "content": "must skip"}),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)),
        ControlledSSE(reply_events(protocol, text="Skipped secret file per rule.")),
    ])
    async with create_agent(
        provider_config(protocol),
        transport=transport,
        permission_mode=mode,
        user_path=user_perm,
        project_path=project_perm,
        local_path=local_perm,
    ) as agent:
        events: list[AgentEvent] = []
        async for event in agent.stream_reply("inspect workspace"):
            events.append(event)
            if isinstance(event, PermissionRequested):
                assert event.call_id == "read_ok"
                agent.resolve_permission(event.request_id, "allow_once")

    assert not (project / "after.txt").exists()
    assert [event.call_id for event in events if isinstance(event, ToolStarted)] == ["read_ok"]
    finished = {event.call_id: event for event in events if isinstance(event, ToolFinished)}
    assert finished["read_ok"].result.status == "success"
    assert finished["read_env"].duration_seconds is None
    assert finished["read_env"].result.status == "error"
    assert finished["read_env"].result.error_code == "permission_denied"
    assert finished["read_env"].result.details["denied_by"] == "rule"
    assert "API_SECRET" not in finished["read_env"].result.output
    assert finished["write_after"].duration_seconds is None
    assert finished["write_after"].result.status == "skipped"
    assert [event.text for event in events if isinstance(event, ReplyCompleted)] == ["Skipped secret file per rule."]
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"

    fed_back = dict(result_pairs(protocol, transport.requests[1]))
    assert fed_back["read_env"]["error_code"] == "permission_denied"
    assert fed_back["read_env"]["details"]["denied_by"] == "rule"
    assert fed_back["write_after"]["status"] == "skipped"


async def test_agent_merges_three_layer_allowed_paths_and_applies_cross_layer_rule_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    user_shared = home / "user_shared"
    user_shared.mkdir(parents=True)
    (user_shared / "u.txt").write_text("from user\n", encoding="utf-8")
    (user_shared / ".env").write_text("USER_SECRET=1\n", encoding="utf-8")

    project_shared = tmp_path / "project_shared"
    project_shared.mkdir()
    (project_shared / "p.txt").write_text("from project\n", encoding="utf-8")

    local_shared = tmp_path / "local_shared"
    local_shared.mkdir()
    (local_shared / "l.txt").write_text("from local\n", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "o.txt").write_text("outside\n", encoding="utf-8")

    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("ROOT_SECRET=1\n", encoding="utf-8")
    (project / ".env.local").write_text("LOCAL_OK=1\n", encoding="utf-8")

    bash = shutil.which("bash")
    assert bash is not None
    wrapper = project / "record-bash"
    wrapper.write_text(f'#!/bin/sh\ntouch bash-ran.txt\nexec {shlex.quote(bash)} "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)

    user_perm = tmp_path / "user.yaml"
    project_perm = tmp_path / "project.yaml"
    local_perm = tmp_path / "local.yaml"
    user_perm.write_text(
        "allowed_paths:\n  - ~/user_shared\n"
        "deny:\n  - run_command(echo denied*)\n",
        encoding="utf-8",
    )
    project_perm.write_text(
        "allowed_paths:\n  - ../project_shared\n"
        "ask:\n  - run_command(echo ask-allowed-in-bypass)\n"
        "deny:\n  - read_file(**/.env*)\n"
        "allow:\n  - run_command(echo denied-override)\n",
        encoding="utf-8",
    )
    local_perm.write_text(
        "allowed_paths:\n  - ../local_shared\n"
        "allow:\n  - read_file(.env.local)\n",
        encoding="utf-8",
    )

    step1 = (
        _tool_call("read_user_shared", "read_file", {"path": str(user_shared / "u.txt")}),
        _tool_call("read_project_shared", "read_file", {"path": "../project_shared/p.txt"}),
        _tool_call("read_local_shared", "read_file", {"path": "../local_shared/l.txt"}),
        _tool_call("read_env_local", "read_file", {"path": ".env.local"}),
    )
    step2 = (
        command_call("cmd_override", "echo denied-override"),
        command_call("cmd_ask_bypass", "echo ask-allowed-in-bypass"),
    )
    step3 = (
        _tool_call("read_user_env", "read_file", {"path": str(user_shared / ".env")}),
    )
    step4 = (
        _tool_call("read_outside", "read_file", {"path": str(outside / "o.txt")}),
    )
    step5 = (
        command_call("cmd_denied", "echo denied-still"),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", step1)),
        ControlledSSE(batch_events("anthropic", step2)),
        ControlledSSE(batch_events("anthropic", step3)),
        ControlledSSE(batch_events("anthropic", step4)),
        ControlledSSE(batch_events("anthropic", step5)),
        ControlledSSE(reply_events("anthropic", text="Verified all layers.")),
    ])
    async with create_client(
        provider_config("anthropic"),
        transport=transport,
        bash=str(wrapper),
        permission_mode="bypassPermissions",
        user_path=user_perm,
        project_path=project_perm,
        local_path=local_perm,
    ) as agent:
        events = [event async for event in agent.stream_reply("run layered checks")]

    finished = {event.call_id: event for event in events if isinstance(event, ToolFinished)}
    started = [event.call_id for event in events if isinstance(event, ToolStarted)]

    for ok_id in (
        "read_user_shared",
        "read_project_shared",
        "read_local_shared",
        "read_env_local",
        "cmd_override",
        "cmd_ask_bypass",
    ):
        assert ok_id in started
        assert finished[ok_id].result.status == "success"
    assert "LOCAL_OK=1" in finished["read_env_local"].result.output
    assert (project / "bash-ran.txt").exists()

    # External allowed dir still respects rule engine deny (**/.env*)
    assert "read_user_env" not in started
    assert finished["read_user_env"].result.error_code == "permission_denied"
    assert finished["read_user_env"].result.details["denied_by"] == "rule"

    # Unlisted outside dir is still denied by path_sandbox
    assert "read_outside" not in started
    assert finished["read_outside"].result.error_code == "permission_denied"
    assert finished["read_outside"].result.details["denied_by"] == "path_sandbox"

    # User deny not overridden by project still denies command without starting bash
    assert "cmd_denied" not in started
    assert finished["cmd_denied"].result.error_code == "permission_denied"
    assert finished["cmd_denied"].result.details["denied_by"] == "rule"


async def test_plan_mode_run_command_rule_matches_original_command_not_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.txt").write_text("secret\n", encoding="utf-8")
    monkeypatch.setenv("PLAN_TARGET", "notes.txt")
    monkeypatch.chdir(project)

    user_perm = tmp_path / "user.yaml"
    project_perm = tmp_path / "project.yaml"
    local_perm = tmp_path / "local.yaml"
    project_perm.write_text('deny:\n  - \'run_command(cat "$PLAN_TARGET")\'\n', encoding="utf-8")

    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (command_call("plan_cmd", 'cat "$PLAN_TARGET"'),))),
        ControlledSSE(reply_events("anthropic", text="Command denied by rule in plan mode.")),
    ])
    async with create_agent(
        provider_config("anthropic"),
        transport=transport,
        user_path=user_perm,
        project_path=project_perm,
        local_path=local_perm,
    ) as agent:
        agent.switch_mode("plan")
        events = [event async for event in agent.stream_reply("inspect notes")]

    assert [event for event in events if isinstance(event, ToolStarted)] == []
    [finished] = [event for event in events if isinstance(event, ToolFinished)]
    assert finished.duration_seconds is None
    assert finished.result.status == "error"
    assert finished.result.error_code == "permission_denied"
    assert finished.result.details["denied_by"] == "rule"


async def test_create_app_loads_default_three_layer_files_and_enforces_rules_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    (home / ".replux").mkdir(parents=True)
    (project / ".replux").mkdir(parents=True)
    (project / ".env").write_text("SECRET=1\n", encoding="utf-8")
    provider = tmp_path / "provider.yaml"
    provider.write_text(VALID_YAML, encoding="utf-8")

    (home / ".replux" / "permissions.yaml").write_text("mode: strict\n", encoding="utf-8")
    (project / ".replux" / "permissions.yaml").write_text(
        "mode: acceptEdits\ndeny:\n  - read_file(**/.env*)\n",
        encoding="utf-8",
    )
    (project / ".replux" / "permissions.local.yaml").write_text(
        "mode: default\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)

    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (read_call("read_env", ".env"),))),
        ControlledSSE(reply_events("anthropic", text="Blocked by project deny rule.")),
    ])
    app = create_app(["--config", str(provider)], transport=transport)
    async with app.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        assert str(app.query_one("#permission-mode", Static).content) == "default"
        app.query_one("#prompt", TextArea).text = "read env"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()

    assert len(transport.requests) == 2
    fed_back = dict(result_pairs("anthropic", transport.requests[1]))
    assert fed_back["read_env"]["status"] == "error"
    assert fed_back["read_env"]["error_code"] == "permission_denied"
    assert fed_back["read_env"]["details"]["denied_by"] == "rule"



