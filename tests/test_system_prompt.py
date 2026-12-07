"""System sections as assembled for maintainers and sent to model providers."""

import json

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


async def test_both_protocols_receive_the_same_seven_system_sections() -> None:
    prompts: list[str] = []
    for protocol, field in (("anthropic", "system"), ("openai", "instructions")):
        transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
        async with create_agent(provider_config(protocol), transport=transport) as agent:
            _ = [event async for event in agent.stream_reply("What can you help me with?")]
        [request] = transport.requests
        prompts.append(json.loads(request.content)[field])

    anthropic, openai = prompts
    assert anthropic == openai
    sections = anthropic.removeprefix("# ").split("\n\n# ")
    assert [section.splitlines()[0] for section in sections] == [
        "Identity", "Behavior", "ToolUsage", "CodeQuality", "Security", "TaskPattern", "OutputStyle",
    ]
    assert all(section.partition("\n")[2].strip() for section in sections)
    output_style = sections[-1]
    assert "requested output language" in output_style and "language of the user's question" in output_style
