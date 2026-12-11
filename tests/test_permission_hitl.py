"""Layer 4 static mode matrix, Agent HITL confirmation protocol, and local rule writeback."""

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest

from replux.agent import Agent, create_agent
from replux.config import load_permissions_config
from replux.events import (
    AgentEvent,
    PermissionRequested,
    ReplyCompleted,
    ToolFinished,
    ToolStarted,
    TurnFinished,
)
from replux.llm import AnthropicAdapter
from replux.permissions import (
    PathSandbox,
    PermissionChecker,
    PermissionEffect,
    PermissionLayer,
    PermissionLayerConfig,
    PermissionMode,
    PermissionResolution,
    RuleEngine,
    parse_rule,
)
from replux.tools.base import Tool, ToolCategory, ToolParams, ToolResult
from replux.tools import create_default_registry
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_run_command import command_call
from tests.test_tool_batch import batch_events, read_call, result_pairs


@pytest.mark.parametrize(
    ("mode", "category", "rule_kind", "expected_effect", "expected_layer", "expect_suggested"),
    [
        # strict overrides allow rules and forces ask on every category without suggested_rule
        ("strict", "read", "allow", "ask", "mode", False),
        ("strict", "read", "ask", "ask", "rule", False),
        ("strict", "read", "none", "ask", "mode", False),
        ("strict", "write", "none", "ask", "mode", False),
        ("strict", "execute", "none", "ask", "mode", False),
        ("strict", "read", "deny", "deny", "rule", False),
        # bypassPermissions overrides ask rules and allows every category except deny
        ("bypassPermissions", "execute", "ask", "allow", "mode", False),
        ("bypassPermissions", "execute", "allow", "allow", "rule", False),
        ("bypassPermissions", "read", "none", "allow", "mode", False),
        ("bypassPermissions", "write", "none", "allow", "mode", False),
        ("bypassPermissions", "execute", "none", "allow", "mode", False),
        ("bypassPermissions", "execute", "deny", "deny", "rule", False),
        # default adopts allow/ask rules; otherwise allows read and asks write/execute
        ("default", "write", "allow", "allow", "rule", False),
        ("default", "read", "ask", "ask", "rule", True),
        ("default", "read", "none", "allow", "mode", False),
        ("default", "write", "none", "ask", "mode", True),
        ("default", "execute", "none", "ask", "mode", True),
        ("default", "write", "deny", "deny", "rule", False),
        # acceptEdits adopts allow/ask rules; otherwise allows read/write and asks execute
        ("acceptEdits", "execute", "allow", "allow", "rule", False),
        ("acceptEdits", "write", "ask", "ask", "rule", True),
        ("acceptEdits", "read", "none", "allow", "mode", False),
        ("acceptEdits", "write", "none", "allow", "mode", False),
        ("acceptEdits", "execute", "none", "ask", "mode", True),
        ("acceptEdits", "write", "deny", "deny", "rule", False),
        # A standalone checker without a classifier asks for unmatched commands in auto mode.
        ("auto", "execute", "allow", "allow", "rule", False),
        ("auto", "write", "ask", "ask", "rule", True),
        ("auto", "read", "none", "allow", "mode", False),
        ("auto", "write", "none", "allow", "mode", False),
        ("auto", "execute", "none", "ask", "auto_classifier", True),
        ("auto", "execute", "deny", "deny", "rule", False),
    ],
)
async def test_permission_checker_static_mode_matrix(
    tmp_path: Path,
    mode: PermissionMode,
    category: ToolCategory,
    rule_kind: str,
    expected_effect: PermissionEffect,
    expected_layer: PermissionLayer,
    expect_suggested: bool,
) -> None:
    tool_by_category: dict[ToolCategory, tuple[str, dict[str, Any], str]] = {
        "read": ("read_file", {"path": "notes.txt"}, "read_file(notes.txt)"),
        "write": ("write_file", {"path": "out.txt", "content": "hi"}, "write_file(out.txt)"),
        "execute": ("run_command", {"command": "pytest -q"}, "run_command(pytest -q)"),
    }
    tool_name, params, exact = tool_by_category[category]
    layer_cfg = PermissionLayerConfig(
        allow=(exact,) if rule_kind == "allow" else (),
        ask=(exact,) if rule_kind == "ask" else (),
        deny=(exact,) if rule_kind == "deny" else (),
    )
    checker = PermissionChecker(PathSandbox(tmp_path), RuleEngine(tmp_path, project=layer_cfg))

    decision = await checker.check(tool_name, params, category=category, mode=mode)
    assert decision.effect == expected_effect
    assert decision.layer == expected_layer
    assert decision.reason
    if expect_suggested:
        assert decision.suggested_rule == exact
    else:
        assert decision.suggested_rule is None


@pytest.mark.parametrize(
    ("mode", "expected_effect"),
    [
        ("strict", "ask"),
        ("default", "allow"),
        ("acceptEdits", "allow"),
        ("auto", "allow"),
        ("bypassPermissions", "allow"),
    ],
)
async def test_permission_checker_treats_plan_mode_readonly_command_as_read_category(
    tmp_path: Path,
    mode: PermissionMode,
    expected_effect: PermissionEffect,
) -> None:
    checker = PermissionChecker(PathSandbox(tmp_path), RuleEngine(tmp_path))
    decision = await checker.check("run_command", {"command": "git status"}, category="read", mode=mode)
    assert decision.effect == expected_effect


@pytest.mark.parametrize(
    ("tool_name", "params", "expected_rule", "sibling_params"),
    [
        (
            "write_file",
            {"path": "./src/../dir/a*b?c\\d.txt", "content": "x"},
            r"write_file(dir/a\*b\?c\\d.txt)",
            {"path": "dir/aXbYc\\d.txt", "content": "x"},
        ),
        (
            "edit_file",
            {"path": "docs/foo**bar.md", "edits": []},
            r"edit_file(docs/foo\*\*bar.md)",
            {"path": "docs/foo/sub/bar.md", "edits": []},
        ),
        (
            "run_command",
            {"command": "  pytest tests/test_a.py -k 'foo*bar?\\z'  "},
            r"run_command(pytest tests/test_a.py -k 'foo\*bar\?\\z')",
            {"command": "pytest tests/test_a.py -k 'fooXYZbarW\\z'"},
        ),
        (
            "run_command",
            {"command": '  python -c "print(1)"  '},
            'run_command(python -c "print(1)")',
            {"command": 'python -c "print(2)"'},
        ),
    ],
)
async def test_suggested_rule_escapes_literal_glob_metacharacters_and_matches_only_exact_target(
    tmp_path: Path,
    tool_name: str,
    params: dict[str, Any],
    expected_rule: str,
    sibling_params: dict[str, Any],
) -> None:
    rules = RuleEngine(tmp_path)
    checker = PermissionChecker(PathSandbox(tmp_path), rules)
    category: ToolCategory = "execute" if tool_name == "run_command" else "write"

    decision = await checker.check(tool_name, params, category=category, mode="default")
    assert decision.effect == "ask"
    assert decision.suggested_rule == expected_rule
    parsed = parse_rule(expected_rule)
    assert parsed.raw == expected_rule

    rules.add_session_rule(expected_rule, effect="allow")
    exact_again = await checker.check(tool_name, params, category=category, mode="default")
    assert exact_again.effect == "allow"
    assert exact_again.layer == "rule"

    sibling = await checker.check(tool_name, sibling_params, category=category, mode="default")
    assert sibling.effect == "ask"


async def test_suggested_rule_uses_resolved_absolute_path_for_external_allowed_dir_and_none_for_blank_command(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    shared = tmp_path / "shared"
    project.mkdir()
    shared.mkdir()
    sandbox = PathSandbox(project, allowed_paths=(shared,))
    rules = RuleEngine(project)
    checker = PermissionChecker(sandbox, rules)

    external_target = shared / "a*b?.txt"
    decision = await checker.check(
        "write_file", {"path": "../shared/a*b?.txt", "content": "ok"}, category="write", mode="default",
    )
    resolved_dir = shared.resolve(strict=False).as_posix()
    assert decision.effect == "ask"
    assert decision.suggested_rule == f"write_file({resolved_dir}/a\\*b\\?.txt)"

    rules.add_session_rule(decision.suggested_rule, effect="allow")
    allowed = await checker.check(
        "write_file", {"path": str(external_target), "content": "ok"}, category="write", mode="default",
    )
    assert allowed.effect == "allow"
    sibling = await checker.check(
        "write_file", {"path": str(shared / "aXbY.txt"), "content": "ok"}, category="write", mode="default",
    )
    assert sibling.effect == "ask"

    blank_cmd = await checker.check("run_command", {"command": "   "}, category="execute", mode="default")
    assert blank_cmd.effect == "ask"
    assert blank_cmd.suggested_rule is None


def _tool_call(call_id: str, name: str, payload: dict[str, object]) -> tuple[str, str, tuple[str, ...]]:
    return (call_id, name, (json.dumps(payload),))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_agent_hitl_allow_once_suspends_executes_and_asks_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    step1 = (_tool_call("w1", "write_file", {"path": "out.txt", "content": "v1"}),)
    step2 = (_tool_call("w2", "write_file", {"path": "out.txt", "content": "v2"}),)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, step1)),
        ControlledSSE(batch_events(protocol, step2)),
        ControlledSSE(reply_events(protocol, text="Wrote both versions.")),
    ])
    requests: list[PermissionRequested] = []
    events: list[AgentEvent] = []
    async with create_agent(
        provider_config(protocol), transport=transport, permission_mode="default",
    ) as agent:
        async for event in agent.stream_reply("write twice"):
            events.append(event)
            if isinstance(event, PermissionRequested):
                requests.append(event)
                # Tool execution must remain suspended until resolve_permission is called.
                if event.call_id == "w1":
                    assert not (tmp_path / "out.txt").exists()
                    with pytest.raises(ValueError, match="permission request"):
                        agent.resolve_permission("unknown-id", "allow_once")
                    with pytest.raises(ValueError, match="permission decision"):
                        agent.resolve_permission(event.request_id, cast(PermissionResolution, "bogus"))
                else:
                    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "v1"
                agent.resolve_permission(event.request_id, "allow_once")
                with pytest.raises(ValueError, match="already resolved|Unknown"):
                    agent.resolve_permission(event.request_id, "allow_once")

    assert len(requests) == 2
    assert requests[0].turn_id == 1 and requests[0].step == 1
    assert requests[0].call_id == "w1"
    assert requests[0].tool_name == "write_file"
    assert requests[0].suggested_rule == "write_file(out.txt)"
    assert requests[0].allowed_decisions == ("allow_once", "allow_session", "allow_always", "deny")
    assert requests[0].request_id != requests[1].request_id
    assert requests[1].turn_id == 1 and requests[1].step == 2
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "v2"
    assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["w1", "w2"]
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_agent_hitl_deny_skips_later_groups_and_feeds_back_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("before\n", encoding="utf-8")
    calls = (
        read_call("r1", "notes.txt"),
        _tool_call("w1", "write_file", {"path": "blocked.txt", "content": "no"}),
        _tool_call("w2", "write_file", {"path": "later.txt", "content": "skip"}),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)),
        ControlledSSE(reply_events(protocol, text="Understood, skipped writing.")),
    ])
    events: list[AgentEvent] = []
    async with create_agent(
        provider_config(protocol), transport=transport, permission_mode="default",
    ) as agent:
        async for event in agent.stream_reply("read then write"):
            events.append(event)
            if isinstance(event, PermissionRequested):
                assert event.call_id == "w1"
                agent.resolve_permission(event.request_id, "deny")

    assert not (tmp_path / "blocked.txt").exists()
    assert not (tmp_path / "later.txt").exists()
    assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["r1"]
    finished = {e.call_id: e for e in events if isinstance(e, ToolFinished)}
    assert finished["r1"].result.status == "success"
    assert finished["w1"].duration_seconds is None
    assert finished["w1"].result.status == "error"
    assert finished["w1"].result.error_code == "permission_denied"
    assert finished["w1"].result.details["denied_by"] == "user"
    assert finished["w2"].duration_seconds is None
    assert finished["w2"].result.status == "skipped"
    assert [e.text for e in events if isinstance(e, ReplyCompleted)] == ["Understood, skipped writing."]
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"

    fed_back = dict(result_pairs(protocol, transport.requests[1]))
    assert fed_back["w1"]["error_code"] == "permission_denied"
    assert fed_back["w1"]["details"]["denied_by"] == "user"
    assert fed_back["w2"]["status"] == "skipped"


async def test_agent_strict_mode_restricts_decisions_and_overrides_allow_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("strict content\n", encoding="utf-8")
    project_perm = tmp_path / "project.yaml"
    project_perm.write_text("allow:\n  - read_file(notes.txt)\n", encoding="utf-8")

    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (read_call("r1", "notes.txt"),))),
        ControlledSSE(reply_events("anthropic", text="Read in strict mode.")),
    ])
    requests: list[PermissionRequested] = []
    async with create_agent(
        provider_config("anthropic"),
        transport=transport,
        permission_mode="strict",
        project_path=project_perm,
    ) as agent:
        async for event in agent.stream_reply("read notes"):
            if isinstance(event, PermissionRequested):
                requests.append(event)
                assert event.allowed_decisions == ("allow_once", "deny")
                assert event.suggested_rule is None
                with pytest.raises(ValueError, match="not allowed"):
                    agent.resolve_permission(event.request_id, "allow_session")
                with pytest.raises(ValueError, match="not allowed"):
                    agent.resolve_permission(event.request_id, "allow_always")
                agent.resolve_permission(event.request_id, "allow_once")

    assert len(requests) == 1
    fed_back = dict(result_pairs("anthropic", transport.requests[1]))
    assert fed_back["r1"]["status"] == "success"
    assert "strict content" in fed_back["r1"]["output"]


async def test_agent_accept_edits_and_plan_mode_readonly_command_hitl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("plan data\n", encoding="utf-8")
    # acceptEdits allows read + write automatically, asks execute
    calls = (
        _tool_call("w1", "write_file", {"path": "draft.txt", "content": "auto-allowed"}),
        command_call("c1", "echo ran"),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", calls)),
        ControlledSSE(reply_events("anthropic", text="Done.")),
        ControlledSSE(batch_events("anthropic", (command_call("p1", "cat notes.txt"),))),
        ControlledSSE(reply_events("anthropic", text="Inspected in plan mode.")),
        ControlledSSE(batch_events("anthropic", (command_call("p2", "cat notes.txt"),))),
        ControlledSSE(reply_events("anthropic", text="Inspected in strict plan mode.")),
    ])
    asked_calls: list[str] = []
    async with create_agent(
        provider_config("anthropic"), transport=transport, permission_mode="acceptEdits",
    ) as agent:
        async for event in agent.stream_reply("edit and run"):
            if isinstance(event, PermissionRequested):
                asked_calls.append(event.call_id)
                agent.resolve_permission(event.request_id, "allow_once")
        assert asked_calls == ["c1"]
        assert (tmp_path / "draft.txt").read_text(encoding="utf-8") == "auto-allowed"

        # Plan Mode + default permission mode: read-only run_command is classified as read -> no ask
        agent.switch_permission_mode("default")
        agent.switch_mode("plan")
        plan_asks: list[PermissionRequested] = []
        async for event in agent.stream_reply("inspect"):
            if isinstance(event, PermissionRequested):
                plan_asks.append(event)
        assert plan_asks == []

        # Plan Mode + strict permission mode: still asks with strict decisions
        agent.switch_permission_mode("strict")
        strict_plan_asks: list[PermissionRequested] = []
        async for event in agent.stream_reply("inspect strictly"):
            if isinstance(event, PermissionRequested):
                strict_plan_asks.append(event)
                agent.resolve_permission(event.request_id, "allow_once")
        assert [req.call_id for req in strict_plan_asks] == ["p2"]
        assert strict_plan_asks[0].allowed_decisions == ("allow_once", "deny")


async def test_agent_hitl_allow_session_takes_immediate_effect_escapes_globs_and_survives_mode_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    step1 = (_tool_call("w1", "write_file", {"path": "a*b?.txt", "content": "v1"}),)
    step2 = (_tool_call("w2", "write_file", {"path": "a*b?.txt", "content": "v2"}),)
    step3 = (_tool_call("w3", "write_file", {"path": "aXbY.txt", "content": "sibling"}),)
    turn2_step1 = (_tool_call("w4", "write_file", {"path": "a*b?.txt", "content": "v3"}),)
    turn3_step1 = (_tool_call("w5", "write_file", {"path": "a*b?.txt", "content": "v4"}),)
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", step1)),
        ControlledSSE(batch_events("anthropic", step2)),
        ControlledSSE(batch_events("anthropic", step3)),
        ControlledSSE(reply_events("anthropic", text="Turn 1 done.")),
        ControlledSSE(batch_events("anthropic", turn2_step1)),
        ControlledSSE(reply_events("anthropic", text="Turn 2 done.")),
        ControlledSSE(batch_events("anthropic", turn3_step1)),
        ControlledSSE(reply_events("anthropic", text="Turn 3 done.")),
    ])
    async with create_agent(
        provider_config("anthropic"), transport=transport, permission_mode="default",
    ) as agent:
        t1_asked: list[PermissionRequested] = []
        async for event in agent.stream_reply("turn 1"):
            if isinstance(event, PermissionRequested):
                t1_asked.append(event)
                if event.call_id == "w1":
                    assert event.suggested_rule == r"write_file(a\*b\?.txt)"
                    agent.resolve_permission(event.request_id, "allow_session")
                else:
                    agent.resolve_permission(event.request_id, "allow_once")
        assert [req.call_id for req in t1_asked] == ["w1", "w3"]
        assert (tmp_path / "a*b?.txt").read_text(encoding="utf-8") == "v2"
        assert (tmp_path / "aXbY.txt").read_text(encoding="utf-8") == "sibling"
        assert not (tmp_path / ".replux" / "permissions.local.yaml").exists()

        # strict overrides session allow rule
        agent.switch_permission_mode("strict")
        t2_asked: list[str] = []
        async for event in agent.stream_reply("turn 2"):
            if isinstance(event, PermissionRequested):
                t2_asked.append(event.call_id)
                agent.resolve_permission(event.request_id, "allow_once")
        assert t2_asked == ["w4"]

        # Switching back to default retains session rules
        agent.switch_permission_mode("default")
        t3_asked: list[str] = []
        async for event in agent.stream_reply("turn 3"):
            if isinstance(event, PermissionRequested):
                t3_asked.append(event.call_id)
        assert t3_asked == []
        assert (tmp_path / "a*b?.txt").read_text(encoding="utf-8") == "v4"

    # A fresh Agent does not inherit memory-only session rules
    fresh_transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (_tool_call("w6", "write_file", {"path": "a*b?.txt", "content": "v5"}),))),
        ControlledSSE(reply_events("anthropic", text="Fresh done.")),
    ])
    fresh_asked: list[str] = []
    async with create_agent(
        provider_config("anthropic"), transport=fresh_transport, permission_mode="default",
    ) as fresh_agent:
        async for event in fresh_agent.stream_reply("fresh"):
            if isinstance(event, PermissionRequested):
                fresh_asked.append(event.call_id)
                fresh_agent.resolve_permission(event.request_id, "allow_once")
    assert fresh_asked == ["w6"]


async def test_agent_hitl_allow_always_creates_local_yaml_and_persists_across_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    local_file = project / ".replux" / "permissions.local.yaml"
    assert not local_file.parent.exists()

    cmd = r"echo 'a*b?\c'"
    expected_rule = r"run_command(echo 'a\*b\?\\c')"
    transport1 = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (command_call("c1", cmd),))),
        ControlledSSE(batch_events("anthropic", (command_call("c2", f"  {cmd}  "),))),
        ControlledSSE(batch_events("anthropic", (command_call("c3", r"echo 'aXbY\c'"),))),
        ControlledSSE(reply_events("anthropic", text="Session 1 complete.")),
    ])
    asked1: list[PermissionRequested] = []
    async with create_agent(
        provider_config("anthropic"), transport=transport1, permission_mode="default",
    ) as agent1:
        async for event in agent1.stream_reply("run commands"):
            if isinstance(event, PermissionRequested):
                asked1.append(event)
                if event.call_id == "c1":
                    assert event.suggested_rule == expected_rule
                    agent1.resolve_permission(event.request_id, "allow_always")
                else:
                    agent1.resolve_permission(event.request_id, "deny")

    # c2 was allowed immediately in the same session; c3 still asked because metacharacters were escaped
    assert [req.call_id for req in asked1] == ["c1", "c3"]
    assert local_file.exists()
    assert list(local_file.parent.glob(".replux-*.tmp")) == []
    loaded = load_permissions_config(project)
    assert loaded.local.allow == (expected_rule,)

    # A brand new Agent loads permissions.local.yaml and allows the persisted command without asking
    transport2 = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (command_call("c4", cmd),))),
        ControlledSSE(reply_events("anthropic", text="Session 2 complete.")),
    ])
    asked2: list[PermissionRequested] = []
    async with create_agent(
        provider_config("anthropic"), transport=transport2, permission_mode="default",
    ) as agent2:
        async for event in agent2.stream_reply("run again"):
            if isinstance(event, PermissionRequested):
                asked2.append(event)
    assert asked2 == []
    fed_back = dict(result_pairs("anthropic", transport2.requests[1]))
    assert fed_back["c4"]["status"] == "success"


async def test_agent_hitl_allow_always_preserves_other_fields_and_deduplicates_local_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    shared = tmp_path / "shared"
    project.mkdir()
    shared.mkdir()
    monkeypatch.chdir(project)

    local_file = tmp_path / "custom.local.yaml"
    local_file.write_text(
        "mode: default\n"
        "allowed_paths:\n"
        "  - ../shared\n"
        "ask:\n"
        "  - write_file(dup.txt)\n"
        "  - run_command(git push*)\n"
        "deny:\n"
        "  - read_file(**/.env*)\n"
        "allow:\n"
        "  - write_file(existing.txt)\n"
        "  - write_file(dup.txt)\n",
        encoding="utf-8",
    )

    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (_tool_call("w_new", "write_file", {"path": "new.txt", "content": "1"}),))),
        ControlledSSE(batch_events("anthropic", (_tool_call("w_dup", "write_file", {"path": "dup.txt", "content": "2"}),))),
        ControlledSSE(reply_events("anthropic", text="Persisted cleanly.")),
    ])
    async with create_agent(
        provider_config("anthropic"),
        transport=transport,
        local_path=local_file,
    ) as agent:
        async for event in agent.stream_reply("write two files"):
            if isinstance(event, PermissionRequested):
                agent.resolve_permission(event.request_id, "allow_always")

    loaded = load_permissions_config(project, local_path=local_file)
    assert loaded.local.mode == "default"
    assert loaded.local.allowed_paths == ("../shared",)
    assert loaded.local.ask == ("write_file(dup.txt)", "run_command(git push*)")
    assert loaded.local.deny == ("read_file(**/.env*)",)
    assert loaded.local.allow == (
        "write_file(existing.txt)",
        "write_file(dup.txt)",
        "write_file(new.txt)",
    )
    assert list(local_file.parent.glob(".replux-*.tmp")) == []


async def test_agent_hitl_serializes_concurrent_reads_and_skips_after_group_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text(f"content-{name}\n", encoding="utf-8")
    calls = (
        read_call("r1", "a.txt"),
        read_call("r2", "b.txt"),
        read_call("r3", "c.txt"),
        _tool_call("w1", "write_file", {"path": "after.txt", "content": "must skip"}),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", calls)),
        ControlledSSE(reply_events("anthropic", text="Handled parallel reads.")),
    ])
    received_queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    async with create_agent(
        provider_config("anthropic"), transport=transport, permission_mode="strict",
    ) as agent:
        stream = agent.stream_reply("read three then write")

        async def pump() -> None:
            async for ev in stream:
                await received_queue.put(ev)
            await received_queue.put(None)

        reader = asyncio.create_task(pump())
        events: list[AgentEvent] = []
        asked_ids: list[str] = []
        try:
            while True:
                ev = await asyncio.wait_for(received_queue.get(), timeout=3)
                if ev is None:
                    break
                events.append(ev)
                if isinstance(ev, PermissionRequested):
                    asked_ids.append(ev.call_id)
                    # While one PermissionRequested is pending, already-approved siblings may finish,
                    # but no second PermissionRequested and no execution of unapproved calls may arrive.
                    deadline = asyncio.get_running_loop().time() + 0.05
                    while True:
                        remaining = deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            break
                        try:
                            concurrent = await asyncio.wait_for(received_queue.get(), timeout=remaining)
                        except asyncio.TimeoutError:
                            break
                        assert concurrent is not None
                        assert not isinstance(concurrent, PermissionRequested)
                        if isinstance(concurrent, (ToolStarted, ToolFinished)):
                            assert concurrent.call_id != ev.call_id
                            assert concurrent.call_id in asked_ids
                        events.append(concurrent)
                    decision: PermissionResolution = "deny" if ev.call_id == "r2" else "allow_once"
                    agent.resolve_permission(ev.request_id, decision)
            await reader
        finally:
            await stream.aclose()

    assert set(asked_ids) == {"r1", "r2", "r3"}
    assert "w1" not in asked_ids
    assert not (tmp_path / "after.txt").exists()
    finished = {e.call_id: e for e in events if isinstance(e, ToolFinished)}
    assert finished["r1"].result.status == "success"
    assert finished["r2"].result.status == "error"
    assert finished["r2"].result.error_code == "permission_denied"
    assert finished["r2"].result.details["denied_by"] == "user"
    assert finished["r3"].result.status == "success"
    assert finished["w1"].result.status == "skipped"
    assert finished["w1"].duration_seconds is None
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"


async def test_agent_hitl_concurrent_reads_recheck_after_allow_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "same.txt").write_text("shared\n", encoding="utf-8")
    project_perm = tmp_path / "project.yaml"
    project_perm.write_text("ask:\n  - read_file(same.txt)\n", encoding="utf-8")

    calls = (read_call("r1", "same.txt"), read_call("r2", "same.txt"))
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", calls)),
        ControlledSSE(reply_events("anthropic", text="Read twice.")),
    ])
    asked: list[PermissionRequested] = []
    events: list[AgentEvent] = []
    async with create_agent(
        provider_config("anthropic"),
        transport=transport,
        permission_mode="default",
        project_path=project_perm,
    ) as agent:
        async for event in agent.stream_reply("read same file twice"):
            events.append(event)
            if isinstance(event, PermissionRequested):
                asked.append(event)
                agent.resolve_permission(event.request_id, "allow_session")

    assert len(asked) == 1
    finished = {e.call_id: e for e in events if isinstance(e, ToolFinished)}
    assert finished["r1"].result.status == "success"
    assert finished["r2"].result.status == "success"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_agent_hitl_cancel_while_waiting_commits_facts_and_finishes_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("known fact\n", encoding="utf-8")
    calls = (
        read_call("r1", "notes.txt"),
        _tool_call("w1", "write_file", {"path": "pending.txt", "content": "no"}),
        _tool_call("w2", "write_file", {"path": "later.txt", "content": "no"}),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)),
        ControlledSSE(reply_events(protocol, text="Resumed after cancel.")),
    ])
    async with create_agent(
        provider_config(protocol), transport=transport, permission_mode="default",
    ) as agent:
        stream = agent.stream_reply("read then write")
        events: list[AgentEvent] = []
        try:
            async for event in stream:
                events.append(event)
                if isinstance(event, PermissionRequested):
                    assert event.call_id == "w1"
                    # No automatic timeout while waiting for user input.
                    await asyncio.sleep(0.05)
                    assert not agent.is_idle
                    agent.cancel()
                    agent.cancel()
                    with pytest.raises(ValueError, match="Unknown|already resolved"):
                        agent.resolve_permission(event.request_id, "allow_once")
        finally:
            await stream.aclose()

        assert agent.is_idle
        assert not (tmp_path / "pending.txt").exists()
        assert not (tmp_path / "later.txt").exists()
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["r1"]
        finished = {e.call_id: e for e in events if isinstance(e, ToolFinished)}
        assert finished["r1"].result.status == "success"
        assert finished["w1"].result.status == "skipped" and finished["w1"].duration_seconds is None
        assert finished["w2"].result.status == "skipped" and finished["w2"].duration_seconds is None
        assert isinstance(events[-1], TurnFinished) and events[-1].reason == "cancelled"

        # Follow-up Turn sees committed executed + skipped facts in Conversation Context.
        _ = [event async for event in agent.stream_reply("next turn")]

    fed_back = dict(result_pairs(protocol, transport.requests[1]))
    assert fed_back["r1"]["status"] == "success"
    assert fed_back["w1"]["status"] == "skipped"
    assert fed_back["w2"]["status"] == "skipped"


async def test_agent_hitl_stream_aclose_and_agent_aclose_cancel_waiting_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")

    # 1) Closing the consumer stream cancels pending HITL + queued sibling and commits facts
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (read_call("r1", "a.txt"), read_call("r2", "b.txt")))),
        ControlledSSE(reply_events("anthropic", text="Recovered after stream close.")),
    ])
    async with create_agent(
        provider_config("anthropic"), transport=transport, permission_mode="strict",
    ) as agent:
        stream = agent.stream_reply("read two")
        first_request: PermissionRequested | None = None
        async for event in stream:
            if isinstance(event, PermissionRequested):
                first_request = event
                break
        assert first_request is not None
        await asyncio.wait_for(stream.aclose(), timeout=3)
        assert agent.is_idle
        with pytest.raises(ValueError, match="Unknown|already resolved"):
            agent.resolve_permission(first_request.request_id, "allow_once")

        _ = [event async for event in agent.stream_reply("after close")]

    fed_back = dict(result_pairs("anthropic", transport.requests[1]))
    assert fed_back["r1"]["status"] == "skipped"
    assert fed_back["r2"]["status"] == "skipped"

    # 2) Closing the Agent while awaiting HITL unblocks promptly and closes transport
    transport2 = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (_tool_call("w1", "write_file", {"path": "x.txt", "content": "no"}),))),
    ])
    agent2 = create_agent(provider_config("anthropic"), transport=transport2, permission_mode="default")
    stream2 = agent2.stream_reply("write x")
    req2: PermissionRequested | None = None
    async for event in stream2:
        if isinstance(event, PermissionRequested):
            req2 = event
            break
    assert req2 is not None
    await asyncio.wait_for(agent2.aclose(), timeout=3)
    assert transport2.closed
    assert not (tmp_path / "x.txt").exists()
    with pytest.raises(RuntimeError, match="closed"):
        agent2.resolve_permission(req2.request_id, "allow_once")


async def test_agent_hitl_cancel_with_parallel_running_read_records_cancelled_and_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ask.txt").write_text("guarded\n", encoding="utf-8")
    entered = asyncio.Event()

    class _SlowReadParams(ToolParams):
        tag: str

    class _SlowReadTool(Tool[_SlowReadParams]):
        name = "slow_read"
        description = "Read that blocks until cancelled."
        params_model = _SlowReadParams
        category: ToolCategory = "read"
        parallel_safe = True

        async def execute(self, params: _SlowReadParams) -> ToolResult:
            entered.set()
            await asyncio.Event().wait()
            return ToolResult("success", params.tag)

    registry = create_default_registry(tmp_path)
    registry.register(_SlowReadTool())
    rules = RuleEngine(tmp_path, project=PermissionLayerConfig(ask=("read_file(ask.txt)",)))
    checker = PermissionChecker(PathSandbox(tmp_path, session=registry.session), rules)
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (
            _tool_call("slow", "slow_read", {"tag": "wait"}),
            read_call("guarded", "ask.txt"),
            _tool_call("later", "write_file", {"path": "later.txt", "content": "no"}),
        ))),
        ControlledSSE(reply_events("anthropic", text="After mixed cancel.")),
    ])
    async with Agent(
        AnthropicAdapter(provider_config("anthropic"), transport=transport),
        registry,
        permission_mode="default",
        permissions=checker,
    ) as agent:
        events: list[AgentEvent] = []
        stream = agent.stream_reply("parallel read with hitl")
        try:
            async for event in stream:
                events.append(event)
                if isinstance(event, PermissionRequested):
                    await asyncio.wait_for(entered.wait(), timeout=2)
                    agent.cancel()
        finally:
            await stream.aclose()

        finished = {e.call_id: e for e in events if isinstance(e, ToolFinished)}
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["slow"]
        assert finished["slow"].result.status == "cancelled"
        assert finished["slow"].duration_seconds is not None
        assert finished["guarded"].result.status == "skipped"
        assert finished["guarded"].duration_seconds is None
        assert finished["later"].result.status == "skipped"
        assert finished["later"].duration_seconds is None
        assert isinstance(events[-1], TurnFinished) and events[-1].reason == "cancelled"

        _ = [event async for event in agent.stream_reply("follow up")]

    fed_back = dict(result_pairs("anthropic", transport.requests[1]))
    assert fed_back["slow"]["status"] == "cancelled"
    assert fed_back["guarded"]["status"] == "skipped"
    assert fed_back["later"]["status"] == "skipped"


async def test_agent_hitl_allow_always_keeps_relative_local_path_anchored_after_chdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(project)

    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (_tool_call("w1", "write_file", {"path": "out.txt", "content": "ok"}),))),
        ControlledSSE(reply_events("anthropic", text="Saved anchored local rule.")),
    ])
    async with create_agent(
        provider_config("anthropic"),
        transport=transport,
        local_path=Path("custom/local.yaml"),
    ) as agent:
        monkeypatch.chdir(elsewhere)
        async for event in agent.stream_reply("write file"):
            if isinstance(event, PermissionRequested):
                agent.resolve_permission(event.request_id, "allow_always")

    anchored = project / "custom" / "local.yaml"
    assert anchored.exists()
    assert not (elsewhere / "custom" / "local.yaml").exists()
    assert load_permissions_config(project, local_path=anchored).local.allow == ("write_file(out.txt)",)
