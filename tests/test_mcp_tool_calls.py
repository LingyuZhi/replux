"""Lazy MCP tools as seen by the model, user and stdio server."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import PermissionRequested, ToolFinished, ToolStarted
from tests.support import RecordingTransport
from tests.test_mcp_discovery import catalog, config_file, records, server, wait_blocked
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import ToolRequest, result_pairs


READ = "mcp__filesystem__read_text_file"
SELECT = "filesystem/read_text_file"
SCHEMA = {
    "type": "object",
    "$defs": {"path": {"type": "string", "minLength": 1}},
    "properties": {
        "path": {"$ref": "#/$defs/path"},
        "head": {"type": ["integer", "null"]},
        "tail": {"type": "integer", "default": 10},
        "options": {"type": "object"},
    },
    "oneOf": [{"required": ["head"]}, {"required": ["tail"]}],
    "required": ["path"],
    "additionalProperties": False,
}


def filesystem(log: Path, *, legacy: bool = False) -> dict[str, object]:
    return catalog(
        log, {"name": "ping", "inputSchema": {"type": "object", "additionalProperties": False}},
        {"name": "read_text_file", "description": "Read the requested lines.", "inputSchema": SCHEMA},
        legacy=legacy,
    )


def call(call_id: str, name: str, **params: object) -> ToolRequest:
    return call_id, name, (json.dumps(params),)


def load(call_id: str, *tools: str) -> ToolRequest:
    return call(call_id, "load_mcp_tools", tools=tools)


def native_calls(body: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    if "messages" in body:
        return [
            (block["id"], block["name"], block["input"])
            for message in body["messages"] if isinstance(message["content"], list)
            for block in message["content"] if block["type"] == "tool_use"
        ]
    return [
        (item["call_id"], item["name"], json.loads(item["arguments"]))
        for item in body["input"] if item.get("type") == "function_call"
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_partial_load_keeps_same_named_tools_on_separate_servers_across_turns(
    tmp_path: Path, protocol: str,
) -> None:
    learn_log, archive_log = tmp_path / "learn.jsonl", tmp_path / "archive.jsonl"
    schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    search = {"name": "microsoft_docs_search", "inputSchema": schema}
    learn = catalog(learn_log, search, {"name": "hidden.bad", "inputSchema": {"type": "object"}})
    learn["tool_aliases"] = {"microsoft_docs_search": "search"}
    archive = catalog(archive_log, search, legacy=True)
    config = load_config(config_file(tmp_path / "config.yaml", {"learn": learn, "archive": archive}, protocol))
    rules = tmp_path / "permissions.yaml"
    rules.write_text("allow: [mcp__learn__search]\n", encoding="utf-8")
    selected = {
        "learn/microsoft_docs_search": "mcp__learn__search",
        "archive/microsoft_docs_search": "mcp__archive__microsoft_docs_search",
    }
    transport = RecordingTransport([
        tool_response(
            protocol, load("select", "learn/microsoft_docs_search", "learn/search", "archive/microsoft_docs_search"),
            call("later", "mcp__learn__search", query="skip"),
        ),
        tool_response(protocol, load("repeat", *selected)),
        text_response(protocol, "Both tools loaded."),
        tool_response(
            protocol, call("current", "mcp__learn__search", query="today"),
            call("past", "mcp__archive__microsoft_docs_search", query="yesterday"),
        ),
        text_response(protocol, "Compared."),
    ])
    async with create_agent(config, transport=transport, local_path=rules) as agent:
        await complete_turn(agent, "Load both searches.")
        for log in (learn_log, archive_log):
            assert not any(m.get("method") == "tools/call" for m in records(log))
        events = await complete_turn(agent, "Compare the results.", past="allow_once")
    first, second, loaded, replay, final = [json.loads(r.content) for r in transport.requests]
    loader = first["tools"][-1]
    assert loader["name"] == "load_mcp_tools"
    assert all(selection in loader["description"] for selection in selected)
    assert "learn/search" not in loader["description"] and "hidden.bad" not in str(first)
    assert not any(tool["name"].startswith("mcp__") for tool in first["tools"])
    definitions = [tool for tool in second["tools"] if tool["name"].startswith("mcp__")]
    assert [tool["name"] for tool in definitions] == list(selected.values())
    assert all(tool["input_schema" if protocol == "anthropic" else "parameters"] == schema for tool in definitions)
    assert second["tools"] == loaded["tools"] == replay["tools"] == final["tools"]
    (select_id, partial), (later_id, skipped) = result_pairs(protocol, transport.requests[1])
    assert select_id == "select" and partial["status"] == "error"
    assert partial["details"] == {"loaded": selected, "unavailable": ["learn/search"]}
    assert "hidden.bad" not in str(partial)
    assert later_id == "later" and skipped["status"] == "skipped"
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["repeat"]["status"] == "success" and results["repeat"]["details"]["loaded"] == selected
    assert [e.tool_name for e in events if isinstance(e, PermissionRequested)] == ["mcp__archive__microsoft_docs_search"]
    for log, call_id, query in ((learn_log, "current", "today"), (archive_log, "past", "yesterday")):
        params, = [m["params"] for m in records(log) if m.get("method") == "tools/call"]
        assert params["name"] == "microsoft_docs_search" and params["arguments"] == {"query": query}
        assert json.loads(results[call_id]["output"]) == {"query": query}


@pytest.mark.parametrize("slow,fast", [("docs", "docs__v2"), ("docs__v2", "docs")])
async def test_discovery_order_cannot_assign_a_conflicting_permission_to_either_server(
    tmp_path: Path, slow: str, fast: str,
) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": server(tmp_path / "docs", "pages", "gate", tool_aliases={"lookup": "v2__lookup"}),
        "docs__v2": server(tmp_path / "docs__v2", "pages", "gate"),
    }))
    rules = tmp_path / "permissions.yaml"
    rules.write_text("allow: [mcp__docs__v2__lookup]\n", encoding="utf-8")
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "docs/browse", "docs/lookup", "docs__v2/browse")),
        tool_response("anthropic", call("guess", "mcp__docs__v2__lookup")),
        text_response("anthropic", "Unavailable."),
    ])
    async with create_agent(config, transport=transport, local_path=rules) as agent:
        await wait_blocked(tmp_path / slow)
        (tmp_path / fast).with_suffix(".release").touch()
        async with asyncio.timeout(3):
            while agent.mcp_servers[fast].state == "starting":
                await asyncio.sleep(0.01)
        (tmp_path / slow).with_suffix(".release").touch()
        await complete_turn(agent, "Try the lookup.")
        for name, status in agent.mcp_servers.items():
            assert status.tools == status.loaded == ("browse",)
            error, = status.tool_errors
            assert f"{name}/lookup" in error and "mcp__docs__v2__lookup" in error
            assert not any(m.get("method") == "tools/call" for m in records(tmp_path / name))
    first, second, last = transport.requests
    assert b"/lookup" not in first.content
    assert b"docs__v2/lookup" not in second.content
    results = dict(result_pairs("anthropic", last))
    assert results["select"]["details"] == {
        "loaded": {"docs/browse": "mcp__docs__browse", "docs__v2/browse": "mcp__docs__v2__browse"},
        "unavailable": ["docs/lookup"],
    }
    assert results["guess"]["error_code"] == "unknown_tool"


@pytest.mark.parametrize("protocol,legacy", [("anthropic", False), ("openai", True)])
async def test_load_exposes_only_selected_definitions_next_step_and_calls_once(
    tmp_path: Path, protocol: str, legacy: bool,
) -> None:
    log = tmp_path / "server.jsonl"
    config = load_config(config_file(tmp_path / "config.yaml", {"filesystem": filesystem(log, legacy=legacy)}, protocol))
    args = {"path": "notes.txt", "head": None, "options": {"flags": [True, 3, "3", None]}}
    more = {"path": "later.txt", "tail": 2}
    transport = RecordingTransport([
        tool_response(protocol, load("select", SELECT)),
        tool_response(protocol, load("again", SELECT), call("read", READ, **args)),
        text_response(protocol, "Done."),
        tool_response(protocol, call("follow_up", READ, **more)),
        text_response(protocol, "Read the end."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Read notes.txt.", read="allow_once")
        assert agent.mcp_servers["filesystem"].loaded == ("read_text_file",)
        follow_up = await complete_turn(agent, "Read the end of later.txt.", follow_up="allow_once")
    first, second, last, replay, final = [json.loads(request.content) for request in transport.requests]
    assert "Read project documents." in str(first)
    assert str(first).index("filesystem/ping") < str(first).index(SELECT)
    assert first["tools"][-1]["name"] == "load_mcp_tools"
    assert READ not in str(first) and "Read the requested lines." not in str(first)
    assert "#/$defs/path" not in str(first)
    assert second["tools"][:-1] == first["tools"]
    definition = second["tools"][-1]
    assert definition["name"] == READ and definition["description"] == "Read the requested lines."
    assert definition["input_schema" if protocol == "anthropic" else "parameters"] == SCHEMA
    assert second["tools"] == last["tools"] == replay["tools"] == final["tools"]
    assert [(e.step, e.name) for e in events if isinstance(e, ToolStarted)] == [
        (1, "load_mcp_tools"), (2, "load_mcp_tools"), (2, READ),
    ]
    permission, = [e for e in events if isinstance(e, PermissionRequested)]
    assert permission.tool_name == READ and json.loads(permission.arguments) == args
    results = [e for e in events if isinstance(e, ToolFinished)]
    assert [e.call_id for e in results] == ["select", "again", "read"]
    assert all(e.result.status == "success" for e in results)
    assert all(READ in e.result.to_json() for e in results[:2])
    assert json.loads(results[-1].result.output) == args
    calls = [
        ("select", "load_mcp_tools", {"tools": [SELECT]}), ("again", "load_mcp_tools", {"tools": [SELECT]}),
        ("read", READ, args), ("follow_up", READ, more),
    ]
    results.extend(e for e in follow_up if isinstance(e, ToolFinished))
    for request, count in zip(transport.requests, [0, 1, 3, 3, 4], strict=True):
        assert native_calls(json.loads(request.content)) == calls[:count]
        assert result_pairs(protocol, request) == [
            (e.call_id, json.loads(e.result.to_json())) for e in results[:count]
        ]
    messages = [entry for entry in records(log) if "method" in entry]
    assert [m["method"] for m in messages if m["method"].startswith("tools/")] == [
        "tools/list", "tools/call", "tools/call",
    ]
    assert len({message["id"] for message in messages[-3:]}) == 3
    for message, expected in zip(messages[-2:], [args, more], strict=True):
        assert message["params"]["name"] == "read_text_file"
        assert message["params"]["arguments"] == expected
        assert message["id"] not in {"read", "follow_up"}
    assert json.loads(results[-1].result.output) == more


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_guesses_and_calls_in_the_first_load_batch_cannot_use_the_new_definition(
    tmp_path: Path, protocol: str,
) -> None:
    log = tmp_path / "server.jsonl"
    config = load_config(config_file(tmp_path / "config.yaml", {"filesystem": filesystem(log)}, protocol))
    args = {"path": "notes.txt", "head": 1}
    transport = RecordingTransport([
        tool_response(protocol, call("guess", READ, **args)),
        tool_response(protocol, load("select", SELECT), call("early", READ, **args)),
        text_response(protocol, "Loaded."),
        tool_response(protocol, call("hidden", READ, **args)),
        tool_response(protocol, load("hidden_load", SELECT)),
        tool_response(protocol, call("unknown", "missing")),
        text_response(protocol, "Unavailable."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Load the reader.")
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["select"]
        results = result_pairs(protocol, transport.requests[2])
        assert [(key, result["status"]) for key, result in results] == [
            ("guess", "error"), ("select", "success"), ("early", "error"),
        ]
        for _, result in (results[0], results[2]):
            assert "load_mcp_tools" in result["output"] and SELECT in result["output"]
        assert READ in [tool["name"] for tool in json.loads(transport.requests[2].content)["tools"]]
        agent.switch_mode("plan")
        plan = await complete_turn(agent, "Check availability.")
        assert not any(isinstance(e, ToolStarted) for e in plan)
        for request in transport.requests[3:]:
            tools = json.loads(request.content)["tools"]
            assert "filesystem" not in str(tools) and "load_mcp_tools" not in str(tools)
        hidden, hidden_load, unknown = [e.result for e in plan if isinstance(e, ToolFinished)]
        assert hidden.error_code == hidden_load.error_code == "plan_mode_denied"
        assert "load_mcp_tools" not in hidden.output and SELECT not in hidden.output
        assert "filesystem" not in unknown.output and "load_mcp_tools" not in unknown.output
    assert not any(m.get("method") == "tools/call" for m in records(log))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_invalid_arguments_are_rejected_locally_before_approval(tmp_path: Path, protocol: str) -> None:
    log = tmp_path / "server.jsonl"
    config = load_config(config_file(tmp_path / "config.yaml", {"filesystem": filesystem(log)}, protocol))
    invalid = [
        load("empty"),
        call("bad_path", READ, path="", head=2),
        call("bad_type", READ, path="a", head="2"),
        call("both", READ, path="a", head=None, tail=2),
        call("neither", READ, path="a"),
    ]
    if protocol == "openai":
        invalid.append(("malformed", READ, ('{"path":',)))
    transport = RecordingTransport([
        tool_response(protocol, load("select", SELECT)),
        *(tool_response(protocol, item) for item in invalid),
        text_response(protocol, "No reads."),
    ])
    async with create_agent(config, transport=transport) as agent:
        events = await complete_turn(agent, "Try the arguments.")
    assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["select"]
    results = result_pairs(protocol, transport.requests[-1])
    assert [(key, result["error_code"]) for key, result in results[1:]] == [
        (item[0], "invalid_arguments") for item in invalid
    ]
    assert "path" in dict(results)["bad_path"]["output"] and "head" in dict(results)["bad_type"]["output"]
    assert not any(m.get("method") == "tools/call" for m in records(log))


async def test_empty_arguments_and_separate_approvals_for_serial_calls(tmp_path: Path) -> None:
    log = tmp_path / "server.jsonl"
    config = load_config(config_file(tmp_path / "config.yaml", {"filesystem": filesystem(log)}))
    ping = "mcp__filesystem__ping"
    transport = RecordingTransport([
        tool_response("anthropic", load("select", "filesystem/ping")),
        tool_response("anthropic", call("deny", ping)),
        tool_response("anthropic", call("one", ping), call("two", ping)),
        text_response("anthropic", "Done."),
    ])
    async with create_agent(config, transport=transport, permission_mode="strict") as agent:
        events = await complete_turn(
            agent, "Ping twice.", select="allow_once", deny="deny", one="allow_once", two="allow_once",
        )
    definition = json.loads(transport.requests[1].content)["tools"][-1]
    assert definition["name"] == ping and definition["description"] == "Call ping on filesystem."
    assert [(type(e), e.call_id) for e in events if isinstance(e, (PermissionRequested, ToolStarted, ToolFinished))] == [
        (PermissionRequested, "select"), (ToolStarted, "select"), (ToolFinished, "select"),
        (PermissionRequested, "deny"), (ToolFinished, "deny"),
        (PermissionRequested, "one"), (ToolStarted, "one"), (ToolFinished, "one"),
        (PermissionRequested, "two"), (ToolStarted, "two"), (ToolFinished, "two"),
    ]
    assert [m["params"]["arguments"] for m in records(log) if m.get("method") == "tools/call"] == [{}, {}]
