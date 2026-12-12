"""MCP tool visibility and approvals across Turns and modes."""

import asyncio
from contextlib import aclosing
from dataclasses import replace
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.config import load_config
from replux.events import PermissionRequested, ToolFinished, ToolStarted, TurnFinished
from replux.permissions import PermissionResolution
from tests.support import ControlledSSE, RecordingTransport, thinking_events, unfinished_events
from tests.test_mcp_discovery import catalog, config_file, records, server
from tests.test_mcp_tool_calls import call, load, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import result_pairs


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_enabled_tools_filters_original_names_before_alias_registration(tmp_path: Path, protocol: str) -> None:
    log = tmp_path / "docs.jsonl"
    docs = catalog(log, *(
        {"name": name, "inputSchema": {"type": "object"}} for name in ("search.v2", "search", "edit")
    ))
    docs.update(enabled_tools=["search.v2"], tool_aliases={"search.v2": "search"})
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": docs, "archive": server(tmp_path / "archive", enabled_tools=[]),
    }, protocol))
    transport = RecordingTransport([
        tool_response(protocol, load("select", "docs/search.v2", "docs/search", "docs/edit", "archive/lookup")),
        tool_response(protocol, call("disabled", "mcp__docs__edit")),
        tool_response(protocol, call("query", "mcp__docs__search", query="abc")),
        text_response(protocol, "Found it."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Search the docs.", query="allow_once")
        assert agent.mcp_servers["docs"].tools == ("search.v2",)
        assert not agent.mcp_servers["archive"].tools
    loader = json.loads(transport.requests[0].content)["tools"][-1]
    assert "docs/search.v2" in loader["description"]
    assert "docs/edit" not in loader["description"] and "archive" not in loader["description"]
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["select"]["details"] == {
        "loaded": {"docs/search.v2": "mcp__docs__search"},
        "unavailable": ["docs/search", "docs/edit", "archive/lookup"],
    }
    assert results["disabled"]["error_code"] == "unknown_tool"
    assert [m["params"]["name"] for m in records(log) if m.get("method") == "tools/call"] == ["search.v2"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_mode_limits_loads_definitions_hints_and_previously_approved_calls(
    tmp_path: Path, protocol: str,
) -> None:
    log = tmp_path / "docs.jsonl"
    schema = {"type": "object"}
    docs = catalog(
        log, {"name": "lookup.v2", "inputSchema": schema},
        {"name": "edit", "inputSchema": schema, "annotations": {"readOnlyHint": True}},
        {"name": "disabled", "inputSchema": schema},
    )
    docs.update(
        enabled_tools=["lookup.v2", "edit"], plan_tools=["lookup.v2", "disabled"],
        tool_aliases={"lookup.v2": "search"},
    )
    config = load_config(config_file(tmp_path / "config.yaml", {
        "docs": docs, "archive": server(tmp_path / "archive"),
    }, protocol))
    search, edit = "mcp__docs__search", "mcp__docs__edit"
    transport = RecordingTransport([
        tool_response(protocol, load("work_load", "docs/edit")),
        tool_response(protocol, call("work", edit, value=1)),
        text_response(protocol, "Saved version one."),
        tool_response(protocol, call("hidden", edit, value=2)),
        tool_response(protocol, call("guess", search)),
        tool_response(protocol, load("plan_load", "docs/edit", "docs/lookup.v2", "docs/disabled", "archive/lookup")),
        tool_response(protocol, call("unknown", "missing")),
        tool_response(protocol, call("lookup", search, query="facts")),
        text_response(protocol, "<plan>Review the facts.</plan>"),
        tool_response(protocol, call("resume", edit, value=3)),
        text_response(protocol, "Saved version three."),
    ])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Save the first version.", work="allow_session")
        agent.switch_mode("plan")
        plan_servers = agent.mcp_servers
        assert plan_servers["docs"].tools == ("lookup.v2",)
        assert not plan_servers["docs"].loaded and not plan_servers["archive"].tools
        events = await complete_turn(agent, "Check the facts.", lookup="allow_once")
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["plan_load", "lookup"]
        approval, = [e for e in events if isinstance(e, PermissionRequested)]
        assert approval.tool_name == search and "execute" in approval.reason
        results = {e.call_id: e.result for e in events if isinstance(e, ToolFinished)}
        assert results["hidden"].error_code == "plan_mode_denied"
        assert "load_mcp_tools" not in results["hidden"].output
        assert "docs/lookup.v2" in results["guess"].output
        assert results["plan_load"].details == {
            "loaded": {"docs/lookup.v2": search},
            "unavailable": ["docs/edit", "docs/disabled", "archive/lookup"],
        }
        assert search in results["unknown"].output and edit not in results["unknown"].output
        assert agent.mcp_servers["docs"].loaded == ("lookup.v2",)
        agent.switch_mode("work")
        work_servers = agent.mcp_servers
        assert work_servers["docs"].loaded == ("lookup.v2", "edit")
        await complete_turn(agent, "Apply the plan.")

    bodies = [json.loads(r.content) for r in transport.requests]
    for index, body in enumerate(bodies[3:9], 3):
        tools = body["tools"]
        loader, = [tool for tool in tools if tool["name"] == "load_mcp_tools"]
        assert "docs/lookup.v2" in loader["description"]
        assert all(name not in str(tools) for name in ("docs/edit", edit, "archive", "disabled"))
        assert (search in [tool["name"] for tool in tools]) == (index >= 6)
    resumed = bodies[9]
    assert [t["name"] for t in resumed["tools"] if t["name"].startswith("mcp__")] == [search, edit]
    assert "Saved version one." in str(resumed) and "<plan>Review the facts.</plan>" in str(resumed)
    assert ("tool-signature+/=" if protocol == "anthropic" else "opaque-offline-data") in str(resumed)
    ids = ["work_load", "work", "hidden", "guess", "plan_load", "unknown", "lookup"]
    assert [key for key, _, _ in native_calls(resumed)] == ids
    assert [key for key, _ in result_pairs(protocol, transport.requests[9])] == ids
    assert [(m["params"]["name"], m["params"]["arguments"]) for m in records(log) if m.get("method") == "tools/call"] == [
        ("edit", {"value": 1}), ("lookup.v2", {"query": "facts"}), ("edit", {"value": 3}),
    ]


async def test_anthropic_replays_only_thinking_from_the_current_tool_prefix(tmp_path: Path) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(tmp_path / "docs")}))
    transport = RecordingTransport([
        ControlledSSE(thinking_events()),
        tool_response("anthropic", load("load", "docs/lookup")),
        tool_response("anthropic", call("query", "mcp__docs__lookup", key="abc")),
        text_response("anthropic", "Found it."),
        ControlledSSE(thinking_events()),
        text_response("anthropic", "Back in work mode."),
    ])
    async with create_agent(replace(config, model="claude-opus-5-5"), transport=transport) as agent:
        await complete_turn(agent, "Remember this.")
        await complete_turn(agent, "Find abc.", query="allow_once")
        agent.switch_mode("plan")
        await complete_turn(agent, "Consider the result.")
        agent.switch_mode("work")
        await complete_turn(agent, "Continue.")

    bodies = [json.loads(r.content) for r in transport.requests]
    assert "opaque-signature" in str(bodies[1]) and "opaque-redacted" in str(bodies[1])
    for index in (2, 4, 5):
        assert not any(
            block["type"] in {"thinking", "redacted_thinking"}
            for message in bodies[index]["messages"] if message["role"] == "assistant"
            for block in message["content"]
        )
    assert str(bodies[3]["messages"]).count("tool-signature") == 1
    assert "Found it." in str(bodies[5])
    assert [key for key, _ in result_pairs("anthropic", transport.requests[5])] == ["load", "query"]


@pytest.mark.parametrize("failure", ["incomplete", "duplicate_id"])
async def test_failed_plan_request_keeps_work_mode_thinking_replayable(tmp_path: Path, failure: str) -> None:
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": server(tmp_path / "docs")}))
    failed = (
        ControlledSSE(unfinished_events("anthropic", "eof")) if failure == "incomplete"
        else tool_response("anthropic", call("same", "find_files"), call("same", "read_file"))
    )
    transport = RecordingTransport([
        ControlledSSE(thinking_events()), failed, text_response("anthropic", "Resumed."),
    ])
    async with create_agent(replace(config, model="claude-opus-5-5"), transport=transport) as agent:
        await complete_turn(agent, "Keep this.")
        agent.switch_mode("plan")
        events = [event async for event in agent.stream_reply("Interrupted question.")]
        assert isinstance(events[-1], TurnFinished) and events[-1].reason == "failed"
        agent.switch_mode("work")
        await complete_turn(agent, "Continue.")
    request = transport.requests[-1].content
    assert b"Interrupted question." not in request
    assert b"opaque-signature" in request and b"opaque-redacted" in request


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_strict_plan_approves_local_load_and_remote_call_separately(tmp_path: Path, protocol: str) -> None:
    log = tmp_path / "docs.jsonl"
    docs = server(log, plan_tools=["lookup"], tool_aliases={"lookup": "search"})
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}, protocol))
    name = "mcp__docs__search"
    args = {"topic": "test", "filters": [None, True, 3, "3"]}
    transport = RecordingTransport([
        tool_response(protocol, load("select", "docs/lookup")),
        tool_response(protocol, call("denied", name, topic="skip")),
        tool_response(protocol, call("approved", name, **args)),
        text_response(protocol, "Done."),
    ])
    async with create_agent(config, transport=transport, permission_mode="strict") as agent:
        agent.switch_mode("plan")
        order = []
        async with asyncio.timeout(5), aclosing(agent.stream_reply("Find the topic.")) as stream:
            async for event in stream:
                if isinstance(event, (PermissionRequested, ToolStarted, ToolFinished)):
                    order.append((type(event), event.call_id))
                if isinstance(event, PermissionRequested):
                    assert event.allowed_decisions == ("allow_once", "deny")
                    assert not any(m.get("method") == "tools/call" for m in records(log))
                    if event.call_id == "approved":
                        assert event.tool_name == name and json.loads(event.arguments) == args
                        assert event.mcp_selection == "docs/lookup"
                    agent.resolve_permission(event.request_id, "deny" if event.call_id == "denied" else "allow_once")
        assert isinstance(event, TurnFinished) and event.reason == "completed"
    assert order == [
        (PermissionRequested, "select"), (ToolStarted, "select"), (ToolFinished, "select"),
        (PermissionRequested, "denied"), (ToolFinished, "denied"),
        (PermissionRequested, "approved"), (ToolStarted, "approved"), (ToolFinished, "approved"),
    ]
    assert dict(result_pairs(protocol, transport.requests[-1]))["denied"]["error_code"] == "permission_denied"
    params, = [m["params"] for m in records(log) if m.get("method") == "tools/call"]
    assert params["name"] == "lookup" and params["arguments"] == args


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("grant", ["allow_once", "allow_session", "allow_always"])
async def test_approval_scope_follows_the_registered_name_across_arguments_and_sessions(
    tmp_path: Path, protocol: str, grant: PermissionResolution,
) -> None:
    log = tmp_path / "docs"
    docs = server(log, "pages", tool_aliases={"lookup": "search"})
    config = load_config(config_file(tmp_path / "config.yaml", {"docs": docs}, protocol))
    local = tmp_path / "permissions.local.yaml"
    name = "mcp__docs__search"
    transport = RecordingTransport([
        tool_response(protocol, load("select", "docs/lookup", "docs/browse")),
        tool_response(protocol, call("first", name, query="one")),
        text_response(protocol, "One."),
        tool_response(protocol, call("next", name, query="two"), call("other", "mcp__docs__browse")),
        text_response(protocol, "Two."),
    ])
    async with create_agent(config, transport=transport, local_path=local) as agent:
        events = await complete_turn(agent, "Search once.", first=grant)
        approval, = [e for e in events if isinstance(e, PermissionRequested)]
        assert approval.allowed_decisions == ("allow_once", "allow_session", "allow_always", "deny")
        assert approval.suggested_rule == name
        approvals: dict[str, PermissionResolution] = {"other": "deny"}
        if grant == "allow_once":
            approvals["next"] = "allow_once"
        events = await complete_turn(agent, "Search again, then browse.", **approvals)
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["next"]
    restart = RecordingTransport([
        tool_response(protocol, load("select", "docs/lookup")),
        tool_response(protocol, call("new", name, query="three")),
        text_response(protocol, "Three."),
    ])
    async with create_agent(config, transport=restart, local_path=local) as agent:
        approvals = {} if grant == "allow_always" else {"new": "allow_once"}
        await complete_turn(agent, "Search in a new session.", **approvals)
    assert [m["params"]["arguments"] for m in records(log) if m.get("method") == "tools/call"] == [
        {"query": "one"}, {"query": "two"}, {"query": "three"},
    ]
