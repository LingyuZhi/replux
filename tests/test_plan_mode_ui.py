"""Mode commands and continued clarification in the real application."""

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea
from textual.worker import WorkerCancelled

from replux.agent import create_agent
from replux.tui import RepluxApp, ToolCallView
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_plan_delivery import plan_response
from tests.test_tool_batch import batch_events, read_call, result_pairs
from tests.test_tool_ui import statuses, visible_text
from tests.test_run_command import command_call
from tests.tui_support import screen_text


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_allow_once_runs_only_the_selected_plan_verification(protocol: str) -> None:
    package = Path.cwd() / "package"
    package.mkdir()
    script = package / "verify.sh"
    script.write_text("#!/bin/sh\npwd >> runs\n")
    script.chmod(0o755)
    runs = package / "runs"
    transport = RecordingTransport([
        tool_response(protocol, *(command_call(key, "./verify.sh", cwd="package") for key in ("first", "repeat"))),
        text_response(protocol, "Verified once."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#prompt", TextArea).text = "/plan Check the package."
        await pilot.press("enter")
        await pilot.pause()
        assert "Command: ./verify.sh" in screen_text(app) and not runs.exists()
        await pilot.press("1")
        async with asyncio.timeout(5):
            while statuses(app) != ["Success"] or "2. Deny" not in screen_text(app):
                await pilot.pause()
        assert statuses(app) == ["Success"] and runs.read_text() == f"{package}\n"
        assert "1. Allow once" in screen_text(app) and "2. Deny" in screen_text(app)
        await pilot.press("2")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        assert agent.mode == "plan" and agent.permission_mode == "bypassPermissions"
    assert runs.read_text() == f"{package}\n"
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["first"]["details"]["cwd"] == str(package)
    assert results["repeat"]["details"]["denied_by"] == "user"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_verification_panel_shows_the_operation_and_cancels_before_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "package"
    project.mkdir()
    bash = tmp_path / "record-bash"
    bash.write_text("#!/bin/sh\ntouch bash-started\n")
    bash.chmod(0o755)
    command = (
        "python -m pytest -q tests/test_parser.py "
        "-k 'empty_input or blank_input or missing_value or unexpected_eof'"
    )
    purpose = "Check whether the parser handles empty input."
    transport = RecordingTransport([
        tool_response(
            protocol, read_call("read", "record-bash"), command_call("verify", command, cwd="package", purpose=purpose),
        ),
        tool_response(protocol, command_call("retry", command)),
        text_response(protocol, "Skipped the tests."),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, bash=str(bash), permission_mode="auto")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(160, 28)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan Check the parser."
        await pilot.press("enter")
        await pilot.pause()
        screen = screen_text(app)
        assert f"Command: {command}" in screen and f"Directory: {project}" in screen
        assert f"Purpose: {purpose}" in screen and "may write caches or other files" in screen
        assert "1. Allow once" in screen and "2. Deny" in screen
        assert all(label not in screen for label in ("Allow for session", "Always allow", "Suggested rule"))
        assert len(transport.requests) == 1 and statuses(app) == ["Success"]

        await pilot.press("ctrl+c")
        with suppress(WorkerCancelled):
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert statuses(app) == ["Success", "Skipped"] and "Cancelled after" in screen_text(app)
        assert not (project / "bash-started").exists()
        prompt.text = "Try again."
        await pilot.press("enter")
        await pilot.pause()
        assert f"Directory: {tmp_path}" in screen_text(app) and "Purpose: Run" in screen_text(app)
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        assert agent.mode == "plan" and agent.permission_mode == "auto"
        assert statuses(app) == ["Success", "Skipped", "Failed"] and not (tmp_path / "bash-started").exists()
    assert len(transport.requests) == 3
    assert [(key, result["status"]) for key, result in result_pairs(protocol, transport.requests[1])] == [
        ("read", "success"), ("verify", "skipped"),
    ]
    assert dict(result_pairs(protocol, transport.requests[-1]))["retry"]["details"]["denied_by"] == "user"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_plan_shows_expanded_pipelines_input_and_descriptor_results_after_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLAN_FIXTURE", "notes with spaces.txt")
    monkeypatch.setenv("PLAN_GREP", "grep")
    monkeypatch.setenv("PLAN_PATTERN", "TODO && literal")
    monkeypatch.setenv("PLAN_OUTPUT", "written.txt")
    monkeypatch.setenv("PLAN_DESCRIPTOR", "1")
    (tmp_path / "notes with spaces.txt").write_text("TODO && literal\nlast\n", encoding="utf-8")
    denied = 'pwd && cat <"$PLAN_FIXTURE" | grep TODO >"$PLAN_OUTPUT"'
    pipeline = 'cat <"$PLAN_FIXTURE" | "$PLAN_GREP" -nF "${PLAN_PATTERN}" | head -n 1'
    merge = 'ls missing.txt 2>&$PLAN_DESCRIPTOR | grep -F missing.txt'
    question = "Which file should the plan cover?"
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call("denied", denied),))),
        ControlledSSE(batch_events(protocol, (command_call("pipeline", pipeline),))),
        ControlledSSE(batch_events(protocol, (command_call("merge", merge),))),
        ControlledSSE(reply_events(protocol, text=question)),
    ])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(100, 60)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan"
        await pilot.press("enter")
        prompt.text = "explore without changing files"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert statuses(app) == ["Failed", "Success", "Success"]
        views = list(app.query(ToolCallView).results(ToolCallView))
        metadata = str(views[0].query_one(".tool-metadata", Static).content)
        assert "plan_mode_denied" in metadata and "Duration:" not in metadata
        assert "Redirection" in str(views[0].query_one(".tool-output", Static).content)
        output = str(views[1].query_one(".tool-output", Static).content)
        assert output == "Command finished with exit code 0.\n\n1:TODO && literal\n"
        assert "missing.txt" in str(views[2].query_one(".tool-output", Static).content)
        await pilot.click(views[1].query_one(".tool-heading"))
        assert views[1].query_one(".tool-details").display
        assert "1:TODO" in visible_text(app)
        assert visible_text(app).count(question) == 1
        assert app.query_one("#mode", Static).content == "Plan Mode"
        assert app.query_one("#status", Static).content == "Ready"
        assert agent.mode == "plan" and agent.is_idle
        assert not (tmp_path / "written.txt").exists()
        assert (tmp_path / "notes with spaces.txt").read_text(encoding="utf-8") == "TODO && literal\nlast\n"
        assert result_pairs(protocol, transport.requests[1])[-1][1]["error_code"] == "plan_mode_denied"
        assert result_pairs(protocol, transport.requests[2])[-1][1]["output"] == output
        assert "missing.txt" in result_pairs(protocol, transport.requests[3])[-1][1]["output"]
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_plan_explores_refuses_writes_and_continues_clarification_before_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("TODO\n", encoding="utf-8")
    write = ("write", "write_file", ('{"path":"saved.txt","content":"implemented"}',))
    question = "Which file should change?"
    plan = "Update notes.txt and verify the result. /work"
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call("read", "pwd && grep -n TODO notes.txt"),))),
        ControlledSSE(batch_events(protocol, (write,))),
        ControlledSSE(reply_events(protocol, text=question)),
        plan_response(protocol, plan),
        ControlledSSE(batch_events(protocol, (write,))),
        ControlledSSE(reply_events(protocol, text="Implemented.")),
    ])
    agent = create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(90, 50)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        assert "Work Mode" in screen_text(app)
        prompt.text = "/plan"
        await pilot.press("enter")
        await pilot.pause()
        assert "Plan Mode" in screen_text(app)
        assert not transport.requests and not app.query(".user-message")
        assert not prompt.text

        prompt.text = "explore and ask before implementation"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert statuses(app) == ["Success", "Failed"]
        views = list(app.query(ToolCallView).results(ToolCallView))
        assert "1:TODO" in str(views[0].query_one(".tool-output", Static).content)
        assert "plan_mode_denied" in str(views[1].query_one(".tool-metadata", Static).content)
        assert "Duration:" not in str(views[1].query_one(".tool-metadata", Static).content)
        assert visible_text(app).count(question) == 1
        assert len(transport.requests) == 3 and not (tmp_path / "saved.txt").exists()
        assert app.query_one("#mode", Static).content == "Plan Mode"

        prompt.text = "only notes.txt"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert agent.mode == "plan" and len(transport.requests) == 4
        assert "Copy plan" in screen_text(app) and plan in screen_text(app)
        await pilot.press("escape")
        assert len(app.query(".user-message")) == 2
        assert not (tmp_path / "saved.txt").exists()
        prompt.text = "/work "
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one("#mode", Static).content == "Work Mode"
        assert len(transport.requests) == 4 and len(app.query(".user-message")) == 2
        assert not (tmp_path / "saved.txt").exists() and not prompt.text

        prompt.text = "implement the plan"
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert (tmp_path / "saved.txt").read_text(encoding="utf-8") == "implemented"
        assert len(app.query(".user-message")) == 3 and statuses(app) == ["Success", "Failed", "Success"]
        assert visible_text(app).count("Implemented.") == 1
        assert question in transport.requests[4].content.decode()
        assert app.query_one("#status", Static).content == "Ready"
    assert result_pairs(protocol, transport.requests[2])[-1][1]["error_code"] == "plan_mode_denied"
    assert transport.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_tui_refuses_mode_switch_during_running_and_cleanup_without_queueing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    pending = ControlledSSE(reply_events(protocol), gate_after=0)
    pending.release_close.clear()
    transport = RecordingTransport([pending])
    agent = create_agent(provider_config(protocol), transport=transport)
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(90, 30)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/plan"
        await pilot.press("enter")
        prompt.text = "explore"
        try:
            await pilot.press("enter")
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            prompt.text = "/work"
            await pilot.press("enter")
            assert agent.mode == "plan" and prompt.text == "/work"
            await pilot.press("ctrl+c")
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            await pilot.press("enter")
            assert agent.mode == "plan" and not agent.is_idle
            assert app.query_one("#status", Static).content == "Cancelling…"
            pending.release_close.set()
            try:
                await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            except WorkerCancelled:
                pass
            await pilot.pause()
            assert agent.mode == "plan" and agent.is_idle and len(transport.requests) == 1
            assert app.query_one("#mode", Static).content == "Plan Mode"
            assert app.query_one("#status", Static).content == "Ready"
            assert prompt.text == "/work"
            await pilot.press("enter")
            assert app.query_one("#mode", Static).content == "Work Mode" and len(transport.requests) == 1
        finally:
            pending.release_close.set()
