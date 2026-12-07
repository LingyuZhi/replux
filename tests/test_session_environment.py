"""The startup environment in native requests and the user-visible Conversation."""

import asyncio
from datetime import UTC, datetime
import json
from pathlib import Path
import platform
import subprocess

import httpx2 as httpx
import pytest
from textual.widgets import Static, TextArea

from replux.agent import create_agent
from replux.reply import ReplyMessage
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, turn_input
from tests.tui_support import screen_text


async def first_environment_message() -> str:
    transport = RecordingTransport(ControlledSSE())
    async with create_agent(provider_config(), transport=transport) as agent:
        _ = [event async for event in agent.stream_reply("What is the Git status?")]
    [request] = transport.requests
    snapshot: str = json.loads(request.content)["messages"][0]["content"]
    return snapshot


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_first_request_describes_the_directory_where_each_agent_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "sample", str(repo)], check=True)
    project = repo / "src"
    project.mkdir()
    (repo / "notes.txt").write_text("staged\n", encoding="utf-8")
    subprocess.run(["git", "add", "notes.txt"], cwd=repo, check=True)
    plain = tmp_path / "plain"
    plain.mkdir()

    question = "What is the working directory?"
    prompts: list[str] = []
    for directory in (project, plain):
        monkeypatch.chdir(directory)
        transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
        before = datetime.now(UTC)
        async with create_agent(provider_config(protocol), transport=transport) as agent:
            started = datetime.now(UTC)
            monkeypatch.chdir(tmp_path)
            (directory / "after-start.txt").touch()
            _ = [event async for event in agent.stream_reply(question)]
        [request] = transport.requests
        body = json.loads(request.content)
        prompts.append(body["system" if protocol == "anthropic" else "instructions"])
        environment, *turn = body["messages" if protocol == "anthropic" else "input"]
        assert turn == turn_input(question)
        assert environment["role"] == "user"
        snapshot = environment["content"]
        assert f"Working directory: {directory}" in snapshot.splitlines()
        assert f"Operating system: {platform.system()} {platform.release()}" in snapshot.splitlines()
        [timestamp] = [
            line.removeprefix("Captured at: ") for line in snapshot.splitlines() if line.startswith("Captured at: ")
        ]
        assert before <= datetime.fromisoformat(timestamp) <= started
        if directory == project:
            assert "## No commits yet on sample" in snapshot and "A  notes.txt" in snapshot
            assert "after-start.txt" not in snapshot
        else:
            assert "not a git repository" in snapshot.lower()
    assert prompts[0] == prompts[1]


async def test_a_large_git_status_leaves_room_for_the_user_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q", "-b", "sample"], check=True)
    for index in range(200):
        (tmp_path / f"{index:03}-notes-for-the-status-preview.txt").touch()
    snapshot = await first_environment_message()
    assert "sample" in snapshot and "000-notes-for-the-status-preview.txt" in snapshot
    assert "199-notes-for-the-status-preview.txt" not in snapshot and "omitted" in snapshot


async def test_git_status_respects_a_disabled_clean_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / ".gitattributes").write_text("notes.txt filter=notes\n", encoding="utf-8")
    notes = tmp_path / "notes.txt"
    notes.write_text("first\n", encoding="utf-8")
    subprocess.run(["git", "add", "notes.txt"], check=True)
    subprocess.run(["git", "config", "--add", "filter.notes.clean", "cat"], check=True)
    subprocess.run(["git", "config", "--add", "filter.notes.clean", ""], check=True)
    notes.write_text("later\n", encoding="utf-8")
    assert "AM notes.txt" in await first_environment_message()


async def test_startup_status_includes_changes_inside_a_checked_out_submodule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = tmp_path / "library"
    project = tmp_path / "project"
    for root in (library, project):
        subprocess.run(["git", "init", "-q", str(root)], check=True)
    (library / "note.txt").write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "add", "note.txt"], cwd=library, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "-c", "commit.gpgSign=false",
         "commit", "-qm", "Add note"], cwd=library, check=True,
    )
    subprocess.run(
        ["git", "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(library), "lib"],
        cwd=project, check=True,
    )
    (project / "lib" / "note.txt").write_text("changed\n", encoding="utf-8")
    monkeypatch.chdir(project)
    snapshot = await first_environment_message()
    assert "Submodule lib:" in snapshot and " M note.txt" in snapshot


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_directory_question_displays_one_user_message_and_one_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    question = "Reply with the absolute path to the working directory."

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        environment, *turn = body["messages" if protocol == "anthropic" else "input"]
        assert turn == turn_input(question)
        [directory] = [
            line.removeprefix("Working directory: ") for line in environment["content"].splitlines()
            if line.startswith("Working directory: ")
        ]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            stream=ControlledSSE(reply_events(protocol, text=directory)),
        )

    agent = create_agent(provider_config(protocol), transport=httpx.MockTransport(answer))
    app = RepluxApp(agent, model="test-model")
    async with app.run_test(size=(160, 32)) as pilot:
        app.query_one("#prompt", TextArea).text = question
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        assert [item.content for item in app.query(".user").results(Static)] == [question]
        assert len(app.query(".turn-outcome")) == len(app.query(ReplyMessage)) == 1
        screen = screen_text(app)
        assert str(tmp_path) in screen.partition(question)[2]
        assert "Captured at:" not in screen
