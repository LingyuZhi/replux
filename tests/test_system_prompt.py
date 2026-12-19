"""System sections as assembled for maintainers and sent to model providers."""

import json
from typing import Any

from replux.agent import create_agent
from replux.prompt import Section, assemble_sections
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events


def test_sections_sort_by_priority_and_keep_registration_order_for_ties() -> None:
    sections = (
        Section("Report", 20, "Report the result.\n"),
        Section("Inspect", 10, "Read the relevant files."),
        Section("Explain", 20, "\nExplain what changed."),
    )

    assert assemble_sections(sections) == (
        "# Inspect\nRead the relevant files.\n\n"
        "# Report\nReport the result.\n\n"
        "# Explain\nExplain what changed."
    )


async def native_request(protocol: str) -> dict[str, Any]:
    transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        _ = [event async for event in agent.stream_reply("Find TODO in src.")]
    [request] = transport.requests
    body: dict[str, Any] = json.loads(request.content)
    return body


async def test_both_protocols_receive_the_same_seven_system_sections() -> None:
    messages = await native_request("anthropic")
    responses = await native_request("openai")
    assert messages["system"] == responses["instructions"]
    sections = messages["system"].removeprefix("# ").split("\n\n# ")
    assert [section.splitlines()[0] for section in sections] == [
        "Identity", "Behavior", "ToolUsage", "CodeQuality", "Security", "TaskPattern", "OutputStyle",
    ]
    assert all(section.partition("\n")[2].strip() for section in sections)
    tool_usage = sections[2].lower()
    for name in ("find_files", "search_content", "read_file", "edit_file", "write_file", "run_command"):
        assert name in tool_usage
    assert "only a goal" in tool_usage and "dedicated tool" in tool_usage
    assert "before changing an existing file" in tool_usage
    assert "command unchanged" in tool_usage
    output_style = sections[-1]
    assert "requested output language" in output_style and "language of the user's question" in output_style


async def test_both_protocols_explain_when_to_choose_each_tool_and_keep_its_parameters() -> None:
    messages = await native_request("anthropic")
    responses = await native_request("openai")
    tools = messages["tools"]
    assert [(tool["name"], tool["description"], tool["input_schema"]) for tool in tools] == [
        (tool["name"], tool["description"], tool["parameters"]) for tool in responses["tools"]
    ]
    assert {tool["name"]: set(tool["input_schema"]["properties"]) for tool in tools} == {
        "find_files": {"pattern", "path", "limit", "include_hidden", "include_ignored"},
        "search_content": {"pattern", "path", "literal", "include_hidden", "include_ignored", "limit"},
        "read_file": {"path", "offset", "limit", "column", "tail_lines"},
        "edit_file": {"path", "edits"},
        "write_file": {"path", "content"},
        "run_command": {"command", "cwd", "purpose", "timeout_seconds", "tail_lines"},
        "compact_context": {"focus"},
        "agent": {"action", "prompt", "subagent_type", "run_in_background", "task_ids"},
        "request_user_input": {"questions"},
        "load_skill": {"name", "arguments"},
    }
    descriptions = {tool["name"]: tool["description"].lower() for tool in tools}
    assert "glob" in descriptions["find_files"] and "search_content" in descriptions["find_files"]
    assert "matching lines" in descriptions["search_content"] and "run_command" in descriptions["search_content"]
    assert "before changing" in descriptions["read_file"]
    assert "read-only command" in descriptions["read_file"]
    assert "tail_lines" in descriptions["read_file"] and "tail_lines" in descriptions["run_command"]
    assert "read_file" in descriptions["edit_file"] and "local replacements" in descriptions["edit_file"]
    assert "read_file" in descriptions["write_file"] and "entire contents" in descriptions["write_file"]
    delegation = descriptions["agent"]
    assert all(role in delegation for role in ("explore", "plan", "general-purpose"))
    assert "read-only" in delegation and "fresh context" in delegation
    assert "request_user_input" in delegation and "each round" in delegation
    assert "simple reads" in delegation and "local edits" in delegation
    assert "explicit" in delegation and "forbid" in delegation
    schema = next(tool["input_schema"] for tool in tools if tool["name"] == "agent")
    assert schema["properties"]["action"]["default"] == "spawn"
    assert schema["properties"]["run_in_background"]["default"] is False
    assert schema["properties"]["action"]["enum"] == ["spawn", "wait"]
    assert "wait" in delegation and "task_ids" in delegation
    command = descriptions["run_command"]
    assert "work mode" in command and "unchanged" in command
    assert "plan mode" in command and "read-only" in command
