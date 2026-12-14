"""Session archives and native requests across Agent lifetimes."""

import asyncio
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from replux.agent import create_agent
from replux.events import TurnFinished
from tests.support import (
    ControlledSSE, RecordingTransport, native_reply, provider_config, reply_events, thinking_events, turn_input,
)
from tests.test_permission_acceptance import complete_turn, tool_response
from tests.test_project_instructions import main_checkout as main_checkout
from tests.test_write_file import write_call


def records(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / "messages.jsonl").read_text().splitlines()]


FIRST = "\n  First task  \nwith details"


async def continue_in_another_process(protocol: str, session_id: str) -> None:
    config = replace(provider_config(protocol), model="another-model")
    transport = RecordingTransport([ControlledSSE(reply_events(protocol)) for _ in range(2)])
    field = "messages" if protocol == "anthropic" else "input"
    async with create_agent(config, transport=transport) as agent:
        assert agent.session.meta.id != session_id
        await complete_turn(agent, "Independent task")
        assert json.loads(transport.requests[0].content)[field][2:] == turn_input("Independent task")
        agent.switch_mode("plan")
        agent.switch_session(session_id)
        assert agent.session.meta.id == session_id and agent.mode == "work"
        assert len(transport.requests) == 1
        events = await complete_turn(agent, "Next task")
        assert events[-1] == TurnFinished("completed", turn_id=2, step=1)
    request = json.loads(transport.requests[1].content)
    assert request["model"] == "another-model"
    _, instructions, *history = request[field]
    assert instructions["content"] == "Fresh instructions."
    assert history == [*turn_input(FIRST), *native_reply(protocol), *turn_input("Next task")]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_resume_after_restart_appends_to_the_original_session(protocol: str) -> None:
    config = provider_config(protocol)
    transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, FIRST)
    [directory] = (Path.home() / ".replux/projects").glob("*/sessions/*")
    meta = json.loads((directory / "meta.json").read_text())
    assert meta["id"] == directory.name and meta["project"] and meta["cwd"] == str(Path.cwd())
    assert meta["protocol"] == protocol and meta["model"] == config.model
    assert meta["title"] == "First task" and not meta["manual_title"]
    assert meta["message_count"] == 2 and meta["summary"] == "" and meta["last_extracted_seq"] == 0
    user, reply, end = records(directory)
    assert user["role"] == "user" and user["content"] == FIRST
    assert reply["role"] == "assistant" and reply["content"] == "你好，世界\n"
    assert end["type"] == "turn_end" and end["reason"] == "completed" and end["duration_seconds"] >= 0
    assert all(item["turn_id"] == item["step"] == 1 for item in (user, reply, end))
    assert meta["created_at"] <= user["ts"] <= reply["ts"] <= end["ts"] == meta["last_active_at"]
    assert datetime.fromisoformat(end["ts"]).tzinfo is not None

    Path("AGENTS.md").write_text("Fresh instructions.")
    subprocess.run(
        [sys.executable, "-c",
         "import asyncio, sys; from tests.test_sessions import continue_in_another_process; "
         "asyncio.run(continue_in_another_process(*sys.argv[1:]))", protocol, directory.name],
        check=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
    )
    history = records(directory)
    assert history[:3] == [user, reply, end]
    assert [item["seq"] for item in history] == list(range(1, 7))
    assert [item["turn_id"] for item in history] == [1, 1, 1, 2, 2, 2]
    transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
    async with create_agent(config, transport=transport) as agent:
        agent.switch_session(directory.name)
        events = await complete_turn(agent, "Third task")
        assert events[-1] == TurnFinished("completed", turn_id=3, step=1)
    field = "messages" if protocol == "anthropic" else "input"
    assert json.loads(transport.requests[0].content)[field][2:] == [
        *turn_input(FIRST), *native_reply(protocol), *turn_input("Next task"), *native_reply(protocol),
        *turn_input("Third task"),
    ]


async def test_only_worktrees_of_the_same_local_repository_share_a_project(
    main_checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    linked = tmp_path / "linked"
    clone = tmp_path / "clone"
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(linked)], cwd=main_checkout, check=True)
    subprocess.run(["git", "clone", "-q", str(main_checkout), str(clone)], check=True)
    nested = main_checkout / "src"
    nested.mkdir()
    plain = tmp_path / "plain"
    plain.mkdir()
    projects = []
    for root in (main_checkout, linked, nested, clone, plain, tmp_path):
        monkeypatch.chdir(root)
        transport = RecordingTransport(ControlledSSE())
        async with create_agent(provider_config(), transport=transport) as agent:
            if root == main_checkout:
                (agent.session.path.parent.parent / "memories.md").write_text("Repository feedback.")
                (Path.home() / ".replux/memories.md").write_text("Personal preference.")
                agent.switch_session()
            elif root == plain:
                (agent.session.path.parent.parent / "memories.md").write_text("Plain project note.")
                agent.switch_session()
            await complete_turn(agent, root.name)
            assert agent.session.meta.cwd == str(root)
            projects.append((agent.session.path.parent, agent.session.meta.project))
            request = transport.requests[0].content
            assert b"Personal preference." in request
            assert (b"Repository feedback." in request) == (root in (main_checkout, linked, nested))
            assert (b"Plain project note." in request) == (root == plain)
    assert projects[0] == projects[1] == projects[2]
    assert len(set(projects)) == 4


async def test_sessions_reopen_from_nested_project_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "跨会话记忆研究" / "模型行为评估" / "实验记录和测试用例" / "原始数据与分析"
    project.mkdir(parents=True)
    monkeypatch.chdir(project)
    async with create_agent(provider_config(), transport=RecordingTransport(ControlledSSE())) as agent:
        await complete_turn(agent, "Original")
        session_id = agent.session.meta.id
    async with create_agent(provider_config(), transport=RecordingTransport([])) as agent:
        [turn] = agent.switch_session(session_id)
        assert turn.user_input == "Original"


async def test_initializing_git_in_the_working_directory_keeps_its_session_available() -> None:
    async with create_agent(provider_config(), transport=RecordingTransport(ControlledSSE())) as agent:
        await complete_turn(agent, "Initialize a repository")
        session_id = agent.session.meta.id
        subprocess.run(["git", "init", "-q"], check=True)
        [turn] = agent.switch_session(session_id)
        assert turn.user_input == "Initialize a repository"
    async with create_agent(provider_config(), transport=RecordingTransport([])) as agent:
        assert session_id in {item.meta.id for item in agent.session.list_sessions()}


async def test_a_stale_window_must_resume_before_it_can_append_another_turn() -> None:
    config = provider_config()
    transport = RecordingTransport([ControlledSSE(), ControlledSSE(), ControlledSSE()])
    async with create_agent(config, transport=transport) as first, create_agent(config, transport=transport) as second:
        await complete_turn(first, "First")
        directory = first.session.path
        second.switch_session(directory.name)
        await complete_turn(first, "Second")
        with pytest.raises(RuntimeError, match="/session"):
            await complete_turn(second, "Stale request")
        assert len(transport.requests) == 2
        second.switch_session(directory.name)
        await complete_turn(second, "Third")
    history = records(directory)
    assert [record["seq"] for record in history] == list(range(1, 10))
    assert [record["turn_id"] for record in history if record.get("role") == "user"] == [1, 2, 3]
    assert b"Second" in transport.requests[-1].content


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_closing_the_consumer_and_failing_a_reply_only_preserve_fragments_in_the_transcript(
    protocol: str,
) -> None:
    config = provider_config(protocol)
    good = thinking_events() if protocol == "anthropic" else reply_events(protocol)
    paused = ControlledSSE(reply_events(protocol, text="Cancelled fragment"), gate_after=3 if protocol == "anthropic" else 5)
    failed = ControlledSSE(reply_events(protocol, text="Failed fragment")[:-1])
    transport = RecordingTransport([ControlledSSE(good), paused, failed])
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Finished")
        directory = agent.session.path
        stream = agent.stream_reply("Cancel this")
        await asyncio.wait_for(paused.blocked.wait(), 2)
        assert records(directory)[-1]["content"] == "Cancel this"
        await asyncio.wait_for(stream.aclose(), 2)
        assert paused.closed
        assert records(directory)[-1]["reason"] == "cancelled"
        events = [event async for event in agent.stream_reply("Fail this")]
        assert events[-1] == TurnFinished("failed", turn_id=3, step=1)

    transport = RecordingTransport(ControlledSSE(reply_events(protocol)))
    async with create_agent(config, transport=transport) as agent:
        turns = agent.switch_session(directory.name)
        assert [(t.user_input, t.reply, t.reason) for t in turns] == [
            ("Finished", "你好，世界\n", "completed"), ("Cancel this", "Cancelled fragment", "cancelled"),
            ("Fail this", "Failed fragment", "failed"),
        ]
        if protocol == "anthropic":
            assert turns[0].thinking == "先分析\n再回答"
            assert "opaque-signature" in (directory / "messages.jsonl").read_text()
        events = await complete_turn(agent, "Try again")
        assert events[-1] == TurnFinished("completed", turn_id=4, step=1)
    field = "messages" if protocol == "anthropic" else "input"
    assert json.loads(transport.requests[0].content)[field][1:] == [
        *turn_input("Finished"), *native_reply(protocol), *turn_input("Try again"),
    ]


async def test_a_new_session_does_not_inherit_an_allow_for_session_decision() -> None:
    transport = RecordingTransport([
        tool_response("anthropic", write_call("first", "note.txt", "Approved")), ControlledSSE(),
        tool_response("anthropic", write_call("second", "note.txt", "Unapproved")), ControlledSSE(),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="default") as agent:
        await complete_turn(agent, "Save note", first="allow_session")
        agent.switch_session()
        await complete_turn(agent, "Replace note", second="deny")
    assert Path("note.txt").read_text() == "Approved"


async def test_a_tool_summary_without_its_calls_is_not_replayed_as_pure_chat() -> None:
    transport = RecordingTransport([
        ControlledSSE(reply_events(text="Wrote the note.")), ControlledSSE(), ControlledSSE(),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await complete_turn(agent, "Save note")
        # Older archives only marked the Turn as having tools.
        history = records(agent.session.path)
        history[-1].pop("committed")
        history[-1]["has_tools"] = True
        (agent.session.path / "messages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
        await complete_turn(agent, "Discuss the API")
        agent.switch_session(agent.session.meta.id)
        await complete_turn(agent, "Continue")
    assert json.loads(transport.requests[-1].content)["messages"][1:] == [
        *turn_input("Discuss the API"), *native_reply("anthropic"), *turn_input("Continue"),
    ]
