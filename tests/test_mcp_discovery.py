"""Exercise local discovery through the Agent and real stdio pipes."""

import asyncio
from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest
import yaml

from replux.agent import create_agent
from replux.config import load_config
from replux.events import TurnFinished
from tests.support import ControlledSSE, RecordingTransport, reply_events
from tests.test_config import PROVIDERS_YAML


def server(log: Path, *args: str, **settings: object) -> dict[str, object]:
    return {
        "command": sys.executable,
        "args": [str(Path(__file__).with_name("mcp_stdio_server.py")), str(log), *args],
        **settings,
    }


def config_file(
    path: Path, servers: dict[str, object], protocol: str = "anthropic", *, context_window: int | None = None,
) -> Path:
    provider = PROVIDERS_YAML.replace("protocol: anthropic", f"protocol: {protocol}")
    if context_window is not None:
        provider += f"    context_window: {context_window}\n"
    path.write_text(
        provider + yaml.safe_dump({"mcp_servers": servers}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def catalog(log: Path, *tools: Mapping[str, object], legacy: bool = False) -> dict[str, object]:
    log.with_suffix(".json").write_text(json.dumps(tools), encoding="utf-8")
    return server(log, "catalog", *(["legacy"] if legacy else []))


@pytest.mark.parametrize("legacy", [False, True])
async def test_discovery_reports_bad_input_schemas_without_losing_the_page(tmp_path: Path, legacy: bool) -> None:
    docs = catalog(
        tmp_path / "docs.jsonl",
        {"name": "ping", "inputSchema": {"type": "object"}},
        {"name": "missing"},
        {"name": "bad_description", "description": 42, "inputSchema": {"type": "object"}},
        {"name": "array", "inputSchema": {"type": "array"}},
        {"name": "invalid", "inputSchema": {"type": "object", "required": "id"}},
        {"name": "tuple_items", "inputSchema": {
            "type": "object", "properties": {"tuple": {"type": "array", "items": [{"type": "number"}]}},
        }},
        {"name": "future", "inputSchema": {"type": "object", "$schema": "urn:unknown"}},
        {"name": "external", "inputSchema": {"type": "object", "$ref": "https://example.invalid/schema"}},
        {"name": "broken", "inputSchema": {"type": "object", "$ref": "#/$defs/missing"}},
        {"name": "non_schema", "inputSchema": {
            "type": "object", "properties": {"path": {"type": "string"}, "value": {"$ref": "#/properties/path/type"}},
        }},
        {"name": "draft7", "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
            "properties": {"tuple": {"type": "array", "items": [{"type": "number"}]}},
        }},
        legacy=legacy,
    )
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    async with create_agent(config, transport=RecordingTransport(ControlledSSE())) as agent:
        _ = [event async for event in agent.stream_reply("List tools.")]
        status = agent.mcp_servers["docs"]
        assert status.state == "ready" and status.tools == ("ping", "draft7")
        for name, reason in (
            ("missing", "missing inputSchema"), ("array", "object"), ("invalid", "required"),
            ("bad_description", "description"), ("tuple_items", "items"),
            ("future", "unsupported"), ("external", "reference"), ("broken", "reference"), ("non_schema", "reference"),
        ):
            assert any(name in issue and reason in issue for issue in status.tool_errors)


async def test_invalid_tool_names_do_not_block_registration_or_overwrite_siblings(tmp_path: Path) -> None:
    docs = catalog(tmp_path / "docs.jsonl", *(
        {"name": name, "inputSchema": {"type": "object"}}
        for name in ("bad.name", "duplicate", "lookup", "duplicate")
    ))
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}))
    transport = RecordingTransport(ControlledSSE())
    async with create_agent(config, transport=transport) as agent:
        async with asyncio.timeout(3):
            while agent.mcp_servers["docs"].state == "starting":
                await asyncio.sleep(0.01)
        status = agent.mcp_servers["docs"]
        assert status.tools == ("lookup",)
        events = [event async for event in agent.stream_reply("List tools.")]
        assert events[-1] == TurnFinished("completed", turn_id=1, step=1)
        assert agent.mcp_servers["docs"] == status
        assert any("docs/bad.name" in issue and "tool_aliases" in issue for issue in status.tool_errors)
        repeated = [issue for issue in status.tool_errors if "docs/duplicate" in issue]
        assert len(repeated) == 2
        assert all("on the server" in issue and "tool_aliases" not in issue for issue in repeated)
    request, = transport.requests
    assert b"docs/lookup" in request.content
    assert b"docs/bad.name" not in request.content and b"docs/duplicate" not in request.content


async def test_registration_limits_apply_to_the_full_name_after_aliasing(tmp_path: Path) -> None:
    boundary = "A-0_" + "x" * 49  # 64 characters including mcp__docs__
    docs = catalog(tmp_path / "docs.jsonl", *(
        {"name": name, "inputSchema": {"type": "object"}}
        for name in ("valid.name", "too_long", "non_ascii")
    ))
    docs["tool_aliases"] = {"valid.name": boundary, "too_long": boundary + "x", "non_ascii": "café"}
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": docs, "bad.key": server(tmp_path / "other"),
    }))
    transport = RecordingTransport(ControlledSSE())
    async with create_agent(config, transport=transport) as agent:
        _ = [event async for event in agent.stream_reply("List tools.")]
        status = agent.mcp_servers["docs"]
        assert status.tools == ("valid.name",)
        assert any("docs/too_long" in error and "64" in error for error in status.tool_errors)
        assert any("docs/non_ascii" in error and "ASCII" in error for error in status.tool_errors)
        assert all("tool_aliases" in error for error in status.tool_errors)
        invalid = agent.mcp_servers["bad.key"]
        assert not invalid.tools
        error, = invalid.tool_errors
        assert "bad.key/lookup" in error and "server key" in error
    request, = transport.requests
    assert b"docs/valid.name" in request.content
    assert b"too_long" not in request.content and b"non_ascii" not in request.content and b"bad.key" not in request.content


async def wait_blocked(log: Path) -> None:
    async with asyncio.timeout(4):
        while not log.with_suffix(".blocked").exists():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_local_server_starts_once_with_exact_arguments_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALLOWED", "parent-secret")
    monkeypatch.setenv("NOT_ALLOWED", "private-value")
    log = tmp_path / "server.jsonl"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(log, "two words", "$HOME", "a;b", env={"KEY": "literal-secret"}, env_vars=["ALLOWED"]),
    }, protocol))
    transport = RecordingTransport([ControlledSSE(reply_events(protocol)) for _ in range(2)])
    async with create_agent(config, transport=transport) as agent:
        for turn_id in (1, 2):
            events = [event async for event in agent.stream_reply("hello")]
            assert events[-1] == TurnFinished("completed", turn_id=turn_id, step=1)
        assert agent.mcp_servers["docs"].tools == ("lookup",)
        assert len(transport.requests) == 2
        body = json.loads(transport.requests[0].content)
        assert {"read_file", "run_command"} <= {tool["name"] for tool in body["tools"]}
        assert "parent-secret" not in str(body) and "literal-secret" not in str(body)
    start, probe, listing, end = records(log)
    assert start["cwd"] == str(tmp_path)
    assert start["args"] == ["two words", "$HOME", "a;b"]
    # Python and macOS may set locale variables after exec.
    env = start["env"]
    assert env["PATH"] == os.environ["PATH"]
    assert env["KEY"] == "literal-secret" and env["ALLOWED"] == "parent-secret"
    assert env.keys() <= {"PATH", "KEY", "ALLOWED", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"}
    assert probe["method"] == "server/discover" and listing["method"] == "tools/list"
    meta = listing["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
    assert "io.modelcontextprotocol/clientCapabilities" in meta
    assert end == {"eof": True}
    with pytest.raises(ProcessLookupError):
        os.kill(start["pid"], 0)
    assert "server diagnostic" not in capfd.readouterr().out


async def test_legacy_handshake_lists_all_pages_despite_interleaved_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "legacy.jsonl"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "legacy": server(log, "legacy", "pages", cwd="docs"),
    }))
    transport = RecordingTransport(ControlledSSE())
    (tmp_path / "docs").mkdir()
    async with create_agent(config, transport=transport) as agent:
        events = [event async for event in agent.stream_reply("hello")]
        assert events[-1] == TurnFinished("completed", turn_id=1, step=1)
        assert agent.mcp_servers["legacy"].tools == ("lookup", "browse")
        assert not agent.mcp_servers["legacy"].tool_errors
    start, *requests, end = records(log)
    assert start["cwd"] == str(tmp_path / "docs")
    assert [item["method"] for item in requests] == [
        "server/discover", "initialize", "notifications/initialized", "tools/list", "tools/list",
    ]
    assert requests[1]["params"]["protocolVersion"] == "2025-11-25"
    assert requests[-1]["params"] == {"cursor": "opaque token"}
    assert requests[-1]["id"] != requests[-2]["id"]
    assert end == {"eof": True}


async def test_failed_and_disabled_servers_leave_other_servers_and_builtins_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MISSING_TOKEN", raising=False)
    config = load_config(config_file(tmp_path / "config.yaml", {
        "disabled": server(tmp_path / "disabled", enabled=False, env_vars=["MISSING_TOKEN"]),
        "missing": server(tmp_path / "missing", env_vars=["MISSING_TOKEN"]),
        "absent": {"command": str(tmp_path / "absent-secret")},
        "broken": server(tmp_path / "broken", "error", env={"KEY": "literal-secret"}),
        "incompatible": server(tmp_path / "incompatible", "legacy", "unsupported"),
        "empty": server(tmp_path / "empty", "no-tools"),
        "healthy": server(tmp_path / "healthy"),
    }))
    transport = RecordingTransport(ControlledSSE())
    async with create_agent(config, transport=transport) as agent:
        events = [event async for event in agent.stream_reply("hello")]
        assert events[-1] == TurnFinished("completed", turn_id=1, step=1)
        status = agent.mcp_servers
        assert status["disabled"].state == "disabled" and not status["disabled"].error
        assert not (tmp_path / "disabled").exists() and not (tmp_path / "missing").exists()
        for key, reason in (
            ("missing", "environment"), ("absent", "not found"),
            ("broken", "protocol"), ("incompatible", "protocol"),
        ):
            assert status[key].state == "failed" and not status[key].tools
            assert reason in (status[key].error or "").lower()
        assert status["healthy"].state == "ready" and status["healthy"].tools == ("lookup",)
        assert status["empty"].state == "ready" and not status["empty"].tools
        body = json.loads(transport.requests[0].content)
        assert "read_file" in {tool["name"] for tool in body["tools"]}
        assert "-secret" not in repr((events, status, body))
    assert records(tmp_path / "broken")[-1] == {"eof": True}
    assert records(tmp_path / "healthy")[-1] == {"eof": True}
    assert [item["method"] for item in records(tmp_path / "empty") if "method" in item] == ["server/discover"]


async def test_parallel_discovery_survives_cancelling_the_waiting_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    slow, fast = tmp_path / "slow", tmp_path / "fast"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "slow": server(slow, "pages", "gate"),
        "fast": server(fast),
    }))
    transport = RecordingTransport(ControlledSSE())
    async with create_agent(config, transport=transport) as agent:
        await wait_blocked(slow)
        async with asyncio.timeout(4):
            while agent.mcp_servers["fast"].state == "starting":
                await asyncio.sleep(0.01)
        assert agent.mcp_servers["fast"].tools == ("lookup",)
        assert agent.mcp_servers["slow"].state == "starting" and not agent.mcp_servers["slow"].tools

        cancelled = agent.stream_reply("discard this")
        await anext(cancelled)
        assert not transport.requests
        agent.cancel()
        remaining = [event async for event in cancelled]
        assert remaining[-1] == TurnFinished("cancelled", turn_id=1, step=0)
        assert not transport.requests

        retry = agent.stream_reply("keep this")
        await anext(retry)
        assert not transport.requests
        slow.with_suffix(".release").touch()
        events = [event async for event in retry]
        assert events[-1] == TurnFinished("completed", turn_id=2, step=1)
        assert agent.mcp_servers["slow"].tools == ("lookup", "browse")
        request, = transport.requests
        assert b"keep this" in request.content and b"discard this" not in request.content
    for log in (slow, fast):
        peer = records(log)
        assert sum("pid" in entry for entry in peer) == 1
        assert peer[-1] == {"eof": True}


async def test_startup_timeout_covers_the_whole_listing_and_only_one_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    slow = tmp_path / "slow"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "slow": server(slow, "pages", "slow", startup_timeout_seconds=0.9),
        "fast": server(tmp_path / "fast"),
    }))
    transport = RecordingTransport(ControlledSSE())
    async with create_agent(config, transport=transport) as agent:
        events = [event async for event in agent.stream_reply("hello")]
        assert events[-1] == TurnFinished("completed", turn_id=1, step=1)
        assert agent.mcp_servers["fast"].tools == ("lookup",)
        status = agent.mcp_servers["slow"]
        assert status.state == "failed" and not status.tools
        assert "timed out" in (status.error or "")
    entries = records(slow)
    assert sum(entry.get("method") == "tools/list" for entry in entries) == 2
    with pytest.raises(ProcessLookupError):
        os.kill(entries[0]["pid"], 0)


async def test_close_reaps_ready_and_still_discovering_processes(tmp_path: Path) -> None:
    slow, linger = tmp_path / "slow", tmp_path / "linger"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "slow": server(slow, "pages", "gate", startup_timeout_seconds=4),
        "linger": server(linger, "launcher"),
    }))
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(config, transport=transport)
    agent.start()
    try:
        await wait_blocked(slow)
        async with asyncio.timeout(3):
            while agent.mcp_servers["linger"].state == "starting":
                await asyncio.sleep(0.01)
    finally:
        async with asyncio.timeout(3.5):
            await agent.aclose()
    assert not transport.requests and transport.closed
    for log in (slow, linger):
        peer = records(log)
        assert peer[-1] == {"eof": True}
        for entry in peer:
            if "launcher" in entry or "pid" in entry:
                with pytest.raises(ProcessLookupError):
                    os.kill(entry.get("launcher") or entry["pid"], 0)


async def test_start_cannot_open_sessions_after_agent_close(tmp_path: Path) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": {"command": "missing-server"}}))
    agent = create_agent(config, transport=RecordingTransport(ControlledSSE()))
    await agent.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        agent.start()


async def test_protocol_failure_ends_the_startup_budget_before_process_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "failed"
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(log, "error", "linger", env={"KEY": "secret"}, startup_timeout_seconds=0.5),
    }))
    transport = RecordingTransport(ControlledSSE())
    async with asyncio.timeout(3):
        async with create_agent(config, transport=transport) as agent:
            events = [event async for event in agent.stream_reply("hello")]
            assert events[-1] == TurnFinished("completed", turn_id=1, step=1)
            assert "protocol" in (agent.mcp_servers["docs"].error or "").lower()
    with pytest.raises(ProcessLookupError):
        os.kill(records(log)[0]["pid"], 0)
