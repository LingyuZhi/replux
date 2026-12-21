"""User-entered commands at the prompt and the model transport boundary."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import pytest
from textual.widgets import TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.config import load_config
from replux.tui import RepluxApp
from tests.support import (
    ControlledSSE, RecordingTransport, provider_config, reply_events, request_messages, thinking_events, turn_input,
)
from tests.test_context_budget import budgets
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_discovery import config_file, records, server
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_plan_delivery import plan_response
from tests.test_run_command import command_call
from tests.test_sessions_ui import memory_response, submit
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_write_file import write_call
from tests.tui_support import screen_lines, screen_text, text_position


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_only_a_command_at_the_start_of_the_input_is_local(protocol: str) -> None:
    messages = [
        "/Users/Me/Source/main.py  Check This\n    keep indentation  ",
        "Compare /help and /h.\n/plan\n    /work",
        "  /help",
        " /work ",
        "\t/plan",
        "/*\n    /h\n*/",
    ]
    transport = RecordingTransport([ControlledSSE(reply_events(protocol, text="/help")) for _ in messages])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        for message in messages:
            prompt.text = message
            await pilot.press("enter")
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
            assert request_messages(protocol, transport.requests[-1])[-1]["content"] == message
            assert prompt.has_focus and not prompt.text
        assert [turn.user_input for turn in agent.session.read_turns()] == messages
        assert len(transport.requests) == len(messages) and agent.mode == "work"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_mode_commands_send_only_the_optional_task_in_the_selected_mode(protocol: str) -> None:
    plan = "    Review  ApiV2\n        /work"
    work = "Update  Notes.txt\n    Keep ApiV2  "
    transport = RecordingTransport([plan_response(protocol), text_response(protocol, "Updated.")])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="strict")
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 45)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await submit(app, pilot, f"/PlAn\n{plan}")
        screen = screen_text(app)
        assert "Plan Mode" in screen and "Update the notes." in screen
        [request] = transport.requests
        assert request_messages(protocol, request)[-3:] == turn_input(plan, "plan")
        await pilot.press("escape")

        for command, indicator in (("/WORK\n  ", "Work Mode"), ("/plan", "Plan Mode")):
            await submit(app, pilot, command)
            screen = screen_text(app)
            assert indicator in screen and "strict" in screen and not prompt.text
            assert len(transport.requests) == len(agent.session.read_turns()) == 1

        await submit(app, pilot, f"/WoRk {work}")
        screen = screen_text(app)
        assert "Work Mode" in screen and "strict" in screen and screen.count("Updated.") == 1
        assert "/PlAn" not in screen and "/WoRk" not in screen and not prompt.text
        assert [(t.mode, t.user_input) for t in agent.session.read_turns()] == [("plan", plan), ("work", work)]
        assert len(transport.requests) == 2
        history = request_messages(protocol, transport.requests[-1])
        assert history[1:4] == turn_input(plan, "plan") and "Update the notes." in str(history)
        assert history[-3:] == turn_input(work, "work")


async def test_stale_session_keeps_the_entire_mode_command_without_submitting_its_task() -> None:
    config = provider_config()
    transport = RecordingTransport(plan_response("anthropic"))
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 32), notifications=True) as pilot:
        await submit(app, pilot, "/plan Review the notes.")
        await pilot.press("escape")
        async with create_agent(config, transport=RecordingTransport(ControlledSSE())) as other:
            other.switch_session(agent.session.meta.id)
            await complete_turn(other, "Updated elsewhere")

        prompt = app.query_one("#prompt", TextArea)
        for draft in ("/WoRk Update notes.", "/PlAn\n    Review again."):
            await submit(app, pilot, draft)
            assert "Session changed elsewhere" in screen_text(app)
            assert prompt.has_focus and prompt.text == draft
            assert agent.mode == "work" and len(transport.requests) == 1


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_compress_sends_multiline_focus_only_to_the_summary_request(protocol: str) -> None:
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY), text_response(protocol, "Recent reply."), text_response(protocol, RESPONSE),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Earlier")
        await submit(app, pilot, "Recent")
        focus = "    Keep  ApiNames\n        /help"
        await submit(app, pilot, f"/ComPress\n{focus}")
        assert "Context compacted (manual)" in screen_text(app) and len(transport.requests) == 3
        summary = request_messages(protocol, transport.requests[-1])[-1]["content"]
        assert summary.startswith("Do not call tools.")
        assert f"Focus: {focus}\n" in summary and "/ComPress" not in summary
        assert [turn.user_input for turn in agent.session.read_turns()] == ["Earlier", "Recent"]


@pytest.mark.parametrize(("protocol", "command"), [("anthropic", "/clear"), ("openai", "/NeW")])
async def test_clear_starts_fresh_and_keeps_the_old_session_and_attachments(protocol: str, command: str) -> None:
    subprocess.run(["git", "init", "-q"], check=True)
    extraction = memory_response(protocol)
    transport = RecordingTransport([
        tool_response(protocol, command_call("run", "printf 'archived\\nevidence'", tail_lines=1)),
        text_response(protocol, "Old reply."),
        extraction, text_response(protocol, "New reply."), memory_response(protocol),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 40)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await submit(app, pilot, "/permission bypassPermissions")
        await submit(app, pilot, "Old task")
        original = agent.session
        result = dict(result_pairs(protocol, transport.requests[-1]))["run"]
        log = Path(result["details"]["log_path"])
        await submit(app, pilot, "/plan")
        Path("AGENTS.md").write_text("Updated instructions.")
        (original.project_directory / "memories.md").write_text("Project note.")
        (Path.home() / ".replux/permissions.yaml").write_text("mode: strict\n")

        await submit(app, pilot, command)
        assert agent.session.meta.id != original.meta.id and not agent.session.read_turns()
        assert prompt.has_focus and not prompt.text
        screen = screen_text(app)
        assert "Work Mode" in screen and "strict" in screen
        assert "Old task" not in screen and "Old reply." not in screen and "evidence" not in screen
        await asyncio.wait_for(extraction.closing.wait(), 3)
        _, _, memory = transport.requests
        assert "tools" not in json.loads(memory.content) and b"Old task" in memory.content

        await submit(app, pilot, "New task")
        environment, instructions, note, *turn = request_messages(protocol, transport.requests[-1])
        assert f"Working directory: {Path.cwd()}" in environment["content"] and "?? AGENTS.md" in environment["content"]
        assert instructions["content"] == "Updated instructions." and note["content"] == "Project note."
        assert turn == turn_input("New task")

        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await pilot.pause()
        assert agent.session.meta.id == original.meta.id
        screen = screen_text(app)
        assert "Old task" in screen and "Old reply." in screen and "New task" not in screen
        assert log.read_text() == "archived\nevidence"
        assert all(command.encode() not in request.content for request in transport.requests)


@pytest.mark.parametrize(("protocol", "command"), [("anthropic", "/exit"), ("openai", "/QuIt")])
async def test_idle_exit_closes_background_extraction_and_transport(protocol: str, command: str) -> None:
    extraction = memory_response(protocol)
    extraction.gate_after = 0
    transport = RecordingTransport([text_response(protocol, "Done."), extraction])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await submit(app, pilot, "Remember this")
        await submit(app, pilot, "/clear")
        await asyncio.wait_for(extraction.blocked.wait(), 3)
        await pilot.press(*command, "enter")
        assert not app.is_running
    assert app.return_code == 0 and transport.closed
    assert extraction.cancelled.is_set() and extraction.closed
    assert len(transport.requests) == 2 and command.encode() not in transport.requests[-1].content


async def test_tool_output_thinking_plan_and_history_do_not_run_commands() -> None:
    Path("notes").write_text("/help")
    transport = RecordingTransport([
        ControlledSSE(batch_events("anthropic", (read_call("read", "notes"),))),
        ControlledSSE(thinking_events(("/h",), text="<plan>/work</plan>")),
    ])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(95, 42)) as pilot:
        await submit(app, pilot, "/plan")
        await submit(app, pilot, "Read and plan")
        assert agent.mode == "plan" and "/work" in screen_text(app) and app.query_one("#prompt", TextArea).has_focus
        assert b"/help" in transport.requests[-1].content
        await submit(app, pilot, "/session")
        await pilot.press("down", "enter")
        await pilot.pause()
        assert app.query_one("#prompt", TextArea).has_focus
        await pilot.click(offset=text_position(app, "Read notes"))
        screen = screen_text(app)
        assert "/help" in screen and "/work" in screen and "Show commands" not in screen
        assert len(transport.requests) == 2


@pytest.mark.parametrize("width", [56, 80, 120])
async def test_command_candidates_expand_above_the_prompt_without_moving_it(width: int) -> None:
    transport = RecordingTransport(ControlledSSE())
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(width, 24)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        y = prompt.region.y
        await pilot.press("/")
        lines = screen_lines(app)
        assert "Ready" in lines[y - 8] and "/help" in lines[y - 7] and "/status" in lines[y - 6]
        assert not lines[y - 1].strip() and "› /" in lines[y] and "Work Mode" in lines[-1]
        assert prompt.has_focus
        await pilot.press("s", "t")
        lines = screen_lines(app)
        assert "Ready" in lines[y - 3] and "/status" in lines[y - 2] and "› /st" in lines[y]
        await pilot.press("escape")
        lines = screen_lines(app)
        assert "Ready" in lines[y - 2] and "› /st" in lines[y]
        assert prompt.has_focus and prompt.cursor_location == (0, 3) and not transport.requests


@pytest.mark.parametrize("query", ["/h", "/"])
async def test_help_lists_current_commands_usage_and_argument_hints(query: str) -> None:
    transport = RecordingTransport(ControlledSSE())
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test(size=(100, 68)) as pilot:
        await pilot.press(*query, "enter")
        screen = screen_text(app)
        usages = [
            "/help (/h)", "/status", "/plan [task]", "/work [task]", "/review [focus] · idle only",
            "/compact [focus] (/compress)",
            "/session (/sessions)", "/memory", "/model [id [effort]] · idle only",
            "/permission [mode] (/permissions)", "/mcp",
            "/clear (/new) · idle only", "/exit (/quit) · idle only",
        ]
        commands = screen.split("Commands", 1)[1]
        positions = [commands.index(usage) for usage in usages]
        assert positions == sorted(positions)
        assert "acceptEdits" in screen and "tools <server>" in screen
        assert "Keyboard shortcuts" in screen and "Ctrl+J" in screen
        assert "Tab / click" in screen and "Complete a prefix" in screen
        await pilot.press("escape")
        assert not transport.requests and "Keyboard shortcuts" not in screen_text(app)


async def test_status_uses_the_current_model_and_workspace_after_resuming_a_session(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "initial"], check=True)
    config = load_config(config_file(tmp_path / "config.yaml", {"Team Docs": server(tmp_path / "docs")}))
    async with create_agent(provider_config(), transport=RecordingTransport(ControlledSSE())) as previous:
        previous.session.rename("Project notes")
        session_id = previous.session.meta.id

    config = replace(config, model="current-model", context_window=64_000)
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(config, transport=transport, permission_mode="strict")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(110, 34)) as pilot:
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        await submit(app, pilot, "/plan")
        subprocess.run(["git", "symbolic-ref", "HEAD", "refs/heads/feature/status"], check=True)
        budget = agent.context_budget()
        await submit(app, pilot, "/StAtUs")
        screen = screen_text(app)
        for item in (
            "Model: current-model", "Plan Mode", "strict", f"~{budget.input_tokens} / 64000 tokens",
            "Project notes", session_id, "Working directory", "/workspace", "Git branch: feature/status",
            "Team Docs (stdio) ready",
        ):
            assert item in screen
        assert provider_config().model not in screen
        await pilot.press("escape")
        assert "Project notes" not in screen_text(app)
        assert not agent.session.read_turns() and not transport.requests


@pytest.mark.parametrize(("draft", "feedback"), [
    ("/hepl", "Unknown command"),
    ("/H  More\n    Detail", "Usage: /help"),
    ("/status extra", "Usage: /status"),
    ("/sessions new", "Usage: /session"),
    ("/memory extract", "Usage: /memory"),
    ("/model first second", "Usage: /model"),
    ("/model first high extra", "Usage: /model"),
    ("/permissions strict extra", "Usage: /permission"),
    ("/mcp tools", "Usage: /mcp"),
    ("/mcp reconnect   ", "Usage: /mcp"),
    ("/mcp restart Docs", "Usage: /mcp"),
    ("/mcp tools My  Service", "Unknown MCP server: My  Service"),
    ("/mcp reconnect Missing", "Unknown MCP server: Missing"),
    ("/new extra", "Usage: /clear"),
    ("/quit now", "Usage: /exit"),
])
async def test_invalid_command_keeps_the_draft_for_correction(draft: str, feedback: str) -> None:
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = draft
        await pilot.press("enter")
        await pilot.pause()
        screen = screen_text(app)
        assert feedback in screen and "Keyboard shortcuts" not in screen
        if draft == "/hepl":
            assert "/help" in screen
        assert prompt.has_focus and prompt.text == draft
        assert not transport.requests and not agent.session.read_turns()


async def test_mcp_tools_and_reconnect_use_the_exact_configured_name(tmp_path: Path) -> None:
    selected, other = tmp_path / "selected", tmp_path / "other"
    name = " Team  Docs "
    config = load_config(config_file(tmp_path / "config.yaml", {
        name: server(selected, "issues"), "Team  Docs": server(other),
    }))
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(120, 36)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await asyncio.wait_for(agent.wait_for_mcp(), 3)
        await submit(app, pilot, "/MCP")
        assert screen_text(app).count("(stdio) ready") == 2
        await submit(app, pilot, "/mcp reconnect team  docs")
        assert prompt.text == "/mcp reconnect team  docs"
        assert "Unknown MCP server: team  docs" in screen_text(app)
        await submit(app, pilot, f"/mCp tools {name}")
        screen = screen_text(app)
        assert "create_issue" in screen and "lookup" not in screen
        assert not prompt.text
        await submit(app, pilot, f"/mcp reconnect {name}")
        await asyncio.wait_for(agent.wait_for_mcp(), 3)
        assert screen_text(app).count("Reconnecting to") == 1 and not prompt.text
        assert not transport.requests and not agent.session.read_turns()
    for log, count in ((selected, 2), (other, 1)):
        assert sum(entry.get("method") == "tools/list" for entry in records(log)) == count


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("cancel", [False, True], ids=["streaming", "cleanup"])
@pytest.mark.parametrize("commands", [
    [
        ("/review Check errors", "/review"), ("/session", "/session"), ("/memory", "/memory"),
        ("/permission strict", "/permission"),
        ("/mcp", "/mcp"), ("/clear", "/clear"), ("/exit", "/exit"),
    ],
    [
        ("/sessions", "/session"), ("/permissions auto", "/permission"), ("/new", "/clear"), ("/quit", "/exit"),
    ],
], ids=["names", "aliases"])
async def test_busy_management_commands_keep_the_draft_without_queuing(
    protocol: str, cancel: bool, commands: list[tuple[str, str]],
) -> None:
    stream = ControlledSSE(reply_events(protocol), gate_after=0)
    stream.release_close.clear()
    transport = RecordingTransport(stream)
    agent = create_agent(provider_config(protocol), transport=transport)
    session_id = agent.session.meta.id
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(110, 40), notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        try:
            await pilot.press(*"Ask", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            if cancel:
                await pilot.press("ctrl+c")
                await asyncio.wait_for(stream.closing.wait(), 3)
            for draft, command in commands:
                prompt.text = draft
                await pilot.press("enter")
                await pilot.pause()
                screen = screen_text(app)
                assert "Cancel the active Turn" in screen and f"{command}." in screen
                assert prompt.has_focus and prompt.text == draft
            assert app.is_running and not stream.closed and not agent.is_idle
        finally:
            stream.release.set()
            stream.release_close.set()
        if cancel:
            with pytest.raises(WorkerCancelled):
                await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        else:
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.pause()
        assert app.is_running and agent.session.meta.id == session_id
        assert stream.closed and stream.cancelled.is_set() == cancel
        assert agent.is_idle and agent.permission_mode == "default"
        assert prompt.has_focus and prompt.text == commands[-1][0]
        assert "No MCP servers configured" not in screen_text(app)
        assert len(transport.requests) == 1


@pytest.mark.parametrize(("query", "top", "bottom"), [
    ("/HeLp", "/help (/h)", "Ctrl+C"),
    ("/StAtUs", "Model: test", "No MCP servers configured."),
])
async def test_query_scrolls_independently_and_restores_the_transcript_and_prompt(
    query: str, top: str, bottom: str,
) -> None:
    answer = "  \n".join(f"Line {index:02}" for index in range(40))
    transport = RecordingTransport([ControlledSSE(reply_events(text=answer)), ControlledSSE()])
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(size=(60, 15)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        await pilot.press(*"List", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.press("tab", "home")
        await pilot.wait_for_scheduled_animations()
        await pilot.press("pagedown")
        await pilot.wait_for_scheduled_animations()
        await pilot.press("tab")
        before = text_position(app, "Line 05")
        await pilot.press(*query, "enter")
        await pilot.pause()
        screen = screen_text(app)
        assert top in screen and "Esc" in screen and bottom not in screen
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        assert bottom in screen_text(app)
        await pilot.press("escape")
        assert text_position(app, "Line 05") == before
        assert prompt.has_focus and not prompt.text
        assert bottom not in screen_text(app) and query not in screen_text(app)
        assert [turn.user_input for turn in agent.session.read_turns()] == ["List"]
        assert len(transport.requests) == 1
        await pilot.press(*"Next", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        assert len(transport.requests) == 2
        assert query.encode() not in transport.requests[-1].content


@pytest.mark.parametrize(("protocol", "gate"), [("anthropic", 2), ("openai", 4)])
async def test_help_and_status_do_not_interrupt_a_streaming_turn(protocol: str, gate: int) -> None:
    stream = ControlledSSE(reply_events(protocol), gate_after=gate)
    transport = RecordingTransport([stream, ControlledSSE(reply_events(protocol, text="Continued."))])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "Greet me"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            await pilot.pause()
            assert "你好" in screen_text(app) and "世界" not in screen_text(app)
            await pilot.press("/", "H", "enter")
            assert "/help (/h)" in screen_text(app) and not agent.is_idle
            assert "/plan [task] · idle only" in screen_text(app)
            await pilot.press("escape")
            assert prompt.has_focus and not prompt.text
            assert "你好" in screen_text(app) and len(transport.requests) == 1
            used, window = budgets(json.loads(transport.requests[0].content))[-1]
            prompt.text = "/status"
            await pilot.press("enter")
            assert f"~{used} / {window} tokens" in screen_text(app)
            await pilot.press("escape")
            assert prompt.has_focus and not prompt.text and "你好" in screen_text(app)
            assert len(transport.requests) == 1 and not agent.is_idle
            prompt.text = "/status"
            await pilot.press("enter")
            stream.release.set()
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
            assert "Session: Greet me" in screen_text(app)
            await pilot.press("escape")
        finally:
            stream.release.set()
        await pilot.pause()
        screen = screen_text(app)
        assert screen.count("你好，世界") == 1 and "Finished in" in screen and "Ready" in screen
        assert not stream.cancelled.is_set() and len(transport.requests) == 1
        assert [turn.user_input for turn in agent.session.read_turns()] == ["Greet me"]
        budget = screen.split("Context ~")[1].split(" / ")[0]
        prompt.text = "/help"
        await pilot.pause()
        assert f"Context ~{budget} / " in screen_text(app)
        prompt.clear()
        await pilot.press(*"Next", "enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        assert "Continued." in screen_text(app) and len(transport.requests) == 2
        history = request_messages(protocol, transport.requests[1])
        inputs = [item["content"] for item in history if item.get("role") == "user"]
        assert "Greet me" in inputs and "Next" in inputs
        assert "/help" not in inputs and "/H" not in inputs and "/status" not in inputs


async def test_status_can_wait_for_git_while_a_reply_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = ControlledSSE(gate_after=2)
    transport = RecordingTransport(stream)
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test() as pilot:
        await pilot.press("h", "i", "enter")
        await asyncio.wait_for(stream.blocked.wait(), 3)
        git = tmp_path / "git"
        git.write_text("#!/bin/sh\n: > queried\nwhile [ ! -e replied ]; do /bin/sleep 0.02; done\necho topic\n")
        git.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        app.query_one("#prompt", TextArea).text = "/status"
        query = asyncio.create_task(pilot.press("enter"))
        try:
            async with asyncio.timeout(4):
                while not Path("queried").exists():
                    await asyncio.sleep(0.01)
                stream.release.set()
                await agent.wait_idle()
                Path("replied").touch()
                await query
                await pilot.pause()
                assert "Git branch: topic" in screen_text(app)
                await pilot.press("escape")
                assert "你好，世界" in screen_text(app) and len(transport.requests) == 1
        finally:
            stream.release.set()


async def test_keys_in_help_do_not_answer_a_new_permission_request() -> None:
    call = write_call("write", "pending.txt", "pending")
    stream = ControlledSSE(batch_events("anthropic", (call,)), gate_after=0)
    transport = RecordingTransport([stream, ControlledSSE()])
    app = RepluxApp(create_agent(provider_config(), transport=transport), model="test")
    async with app.run_test() as pilot:
        try:
            await pilot.press(*"Save", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            await pilot.press("/", "h", "enter")
        finally:
            stream.release.set()
        await pilot.pause()
        assert "/help (/h)" in screen_text(app)
        await pilot.press("1", "escape")
        await pilot.pause()
        assert "Waiting for permission" in screen_text(app)
        assert not Path("pending.txt").exists() and len(transport.requests) == 1
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        assert not Path("pending.txt").exists() and len(transport.requests) == 2


@pytest.mark.parametrize("query", ["/h", "/status"])
async def test_ctrl_c_in_query_cancels_the_turn_and_keeps_cleanup_busy(query: str) -> None:
    stream = ControlledSSE(gate_after=0)
    stream.release_close.clear()
    transport = RecordingTransport(stream)
    agent = create_agent(provider_config(), transport=transport)
    app = RepluxApp(agent, model="test")
    async with app.run_test(notifications=True) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        try:
            await pilot.press(*"Ask", "enter")
            await asyncio.wait_for(stream.blocked.wait(), 3)
            await pilot.press(*query, "enter", "ctrl+c")
            await asyncio.wait_for(stream.closing.wait(), 3)
            await pilot.press("escape")
            prompt.text = "/PLAN"
            await pilot.press("enter")
            await pilot.pause()
            assert "cleanup" in screen_text(app) and prompt.text == "/PLAN"
            assert not agent.is_idle and agent.mode == "work"
        finally:
            stream.release_close.set()
        with pytest.raises(WorkerCancelled):
            await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        assert agent.is_idle and prompt.text == "/PLAN" and len(transport.requests) == 1
