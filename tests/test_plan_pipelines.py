"""Plan Bash pipelines and redirections through real Agent tool execution."""

import asyncio
from collections.abc import Iterator
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Any

import pytest

from replux.agent import create_agent
from replux.events import ToolFinished, ToolStarted, TurnFinished
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_plan_mode import plan_command
from tests.test_run_command import Commands, command_call, process_state
from tests.test_tool_batch import batch_events, open_client, read_call, result_pairs


@pytest.fixture
def pipeline_commands(tmp_path: Path) -> Iterator[Commands]:
    commands = Commands(tmp_path)
    try:
        yield commands
    finally:
        commands.close()


async def pipeline_pids(leader: int) -> list[int]:
    for _ in range(100):
        snapshot = subprocess.run(["ps", "-axo", "pid=,pgid=,comm="], capture_output=True, text=True, check=True)
        members = [line.split(maxsplit=2) for line in snapshot.stdout.splitlines()]
        group = [(int(pid), Path(name).name) for pid, pgid, name in members if int(pgid) == leader]
        if {name for _, name in group} >= {"cat", "head"}:
            return [pid for pid, _ in group]
        await asyncio.sleep(0.02)
    raise AssertionError(f"Process group {leader} never started both pipeline commands")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_plan_runs_every_stage_of_a_literal_read_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes with spaces.txt").write_text("skip\nTODO && literal\nTODO last\n", encoding="utf-8")
    events, transport = await plan_command(
        protocol, "cat 'notes with spaces.txt' | grep -nF 'TODO && literal' | head -n 1",
    )
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert result.output == "Command finished with exit code 0.\n\n2:TODO && literal\n"
    assert len([event for event in events if isinstance(event, ToolStarted)]) == 1
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output
    body = json.loads(transport.requests[0].content)
    reminder = body["messages" if protocol == "anthropic" else "input"][-2]["content"]
    assert "pipelines" in reminder and "read-only redirections" in reminder


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command", [
    "ls missing.txt 2>&1 | grep -F missing.txt",
    "ls missing.txt 2>&'1' | grep -F missing.txt",
    "ls missing.txt 3>&1 2>&3 | grep -F missing.txt",
])
async def test_plan_merges_known_output_descriptors_into_a_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    events, transport = await plan_command(protocol, command)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert "missing.txt" in result.output
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command", [
    "cat < 'notes with spaces.txt'",
    "<'notes with spaces.txt' cat",
    "cat 0<'notes with spaces.txt'",
    "head <'notes with spaces.txt' -n 1 | grep -nF 'TODO && literal' && wc -l <'notes with spaces.txt'",
])
async def test_plan_reads_redirected_input_at_any_command_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes with spaces.txt").write_text("TODO && literal\nlast\n", encoding="utf-8")
    events, transport = await plan_command(protocol, command)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    if command.startswith("head"):
        assert result.output.splitlines()[-2] == "1:TODO && literal"
        assert result.output.splitlines()[-1].strip() == "2"
    else:
        assert result.output == "Command finished with exit code 0.\n\nTODO && literal\nlast\n"
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command,expected", [
    ("cat '2'<first.txt", "literal argument\n"),
    (r"cat \2<first.txt", "literal argument\n"),
    ("cat 2 <first.txt", "literal argument\n"),
    ("cat 3<first.txt <&3 3<second.txt", "first\n"),
    ("cat 3<first.txt 3<second.txt <&3", "second\n"),
    ("cat 3<first.txt <&3 3<&-", "first\n"),
    ("cat first.txt | cat <&0", "first\n"),
    ("grep absent first.txt | cat <second.txt", "second\n"),
    ("cat <'literal | && > $file' | grep -e ''", "literal target\n"),
    ("cat<first.txt|grep -F first&&cat<second.txt", "first\nsecond\n"),
])
async def test_plan_keeps_literal_io_numbers_and_left_to_right_descriptor_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str, expected: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    for name, content in (
        ("2", "literal argument\n"), ("first.txt", "first\n"), ("second.txt", "second\n"),
        ("literal | && > $file", "literal target\n"),
    ):
        (tmp_path / name).write_text(content, encoding="utf-8")
    events, transport = await plan_command(protocol, command)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success", result
    assert result.output == "Command finished with exit code 0.\n\n" + expected
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command,exit_code", [
    ("grep absent notes.txt | wc -l && cat after.txt", 0),
    ("cat notes.txt | grep absent && cat must-not-run.txt | wc -l", 1),
])
async def test_plan_uses_the_last_pipeline_status_for_and_short_circuiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str, exit_code: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("TODO\n", encoding="utf-8")
    (tmp_path / "after.txt").write_text("after\n", encoding="utf-8")
    events, transport = await plan_command(protocol, command)
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.error_code == (None if exit_code == 0 else "command_failed"), result
    assert result.details["exit_code"] == exit_code
    if exit_code == 0:
        assert result.output.endswith("after\n")
        assert result.output.splitlines()[-2].strip() == "0"
    assert "must-not-run.txt" not in result.output
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("command", [
    "cat notes.txt | touch written.txt",
    "touch written.txt | cat notes.txt",
    "cat notes.txt | rg --pre=helper TODO",
    "cat notes.txt | find . -delete",
    "cat notes.txt | git diff --output=written.txt",
    "cat notes.txt | grep --unknown TODO",
    ">written.txt cat notes.txt",
    "cat >written.txt notes.txt",
    "cat notes.txt 1>written.txt",
    "cat notes.txt 2>>written.txt",
    "cat notes.txt >|written.txt",
    "cat notes.txt >&written.txt",
    "cat notes.txt &>written.txt",
    "cat notes.txt &>>written.txt",
    "cat <>written.txt",
    "cat 3<>written.txt <&3",
    "cat <notes.txt >notes.txt",
    "cat <notes.txt >>notes.txt",
    "cat notes.txt | head >written.txt",
    "cat notes.txt | wc -l && cat <notes.txt >written.txt",
    "cat notes.txt && cat <notes.txt | grep TODO >written.txt",
    "cat notes.txt 2>&3",
    "cat notes.txt 3>&1 | cat 2>&3",
    "pwd 3>&1 && ls missing.txt 2>&3",
    "cat 3<notes.txt 2>&3",
    "cat 3>&1 <&3",
    "cat 3>&- 2>&3",
    "cat notes.txt 10>&1",
    "cat notes.txt 2>&1-",
    "cat < /dev/tcp/localhost/9",
    "cat < /dev/udp/localhost/9",
    "cat < /dev/fd/3",
    "cat < /dev/stdout",
    "cat <$(touch written.txt)",
    'cat <"$(touch written.txt)"',
    'cat <"${PLAN_FIXTURE:-notes.txt}"',
    "cat <<notes.txt",
    "cat <<<notes.txt",
    "cat <<-notes.txt",
    "cat notes.txt |",
    "| cat notes.txt",
    "cat notes.txt | | wc -l",
    "cat notes.txt |& grep TODO",
    "cat notes.txt || cat notes.txt",
    "cat notes.txt && | wc -l",
    "cat notes.txt | && wc -l",
    "cat <",
    "cat < | wc -l",
    "cat <2<notes.txt",
    "cat notes.txt | while true; do touch written.txt; done",
])
async def test_plan_rejects_the_entire_composite_call_before_bash_then_keeps_exploring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, command: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("TODO\n", encoding="utf-8")
    bash = shutil.which("bash")
    assert bash is not None
    wrapper = tmp_path / "record-bash"
    wrapper.write_text(f'#!/bin/sh\ntouch bash-started.txt\nexec {shlex.quote(bash)} "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call("denied", "pwd && " + command),))),
        ControlledSSE(batch_events(protocol, (read_call("read", "notes.txt"),))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(provider_config(protocol), transport=transport, bash=str(wrapper)) as agent:
        agent.switch_mode("plan")
        events = [event async for event in agent.stream_reply("explore")]
        assert agent.mode == "plan" and agent.is_idle
    [denied, read] = [event for event in events if isinstance(event, ToolFinished)]
    assert denied.result.error_code == "plan_mode_denied", denied.result
    assert "Plan Mode refused this command:" in denied.result.output and "Work Mode" in denied.result.output
    assert denied.duration_seconds is None
    assert not (tmp_path / "bash-started.txt").exists()
    assert not (tmp_path / "written.txt").exists()
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "TODO\n"
    assert read.result.output == "1\tTODO"
    assert [event.call_id for event in events if isinstance(event, ToolStarted)] == ["read"]
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed"
    assert result_pairs(protocol, transport.requests[1])[-1][1]["output"] == denied.result.output
    assert result_pairs(protocol, transport.requests[2])[-1][1]["output"] == read.result.output


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("ending", ["cancelled", "timeout"])
async def test_plan_pipeline_stops_every_process_before_idle_and_preserves_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_commands: Commands, protocol: str, ending: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    fifo = tmp_path / "notes.fifo"
    os.mkfifo(fifo)
    spawned: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    create_process = asyncio.create_subprocess_exec

    async def record_process(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
        process = await create_process(*args, **kwargs)
        spawned.set_result(process.pid)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_process)
    write = ("write", "write_file", ('{"path":"written.txt","content":"must not run"}',))
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (
            command_call("pipeline", "cat <notes.fifo | head -n 1", timeout_seconds=30 if ending == "cancelled" else 3), write,
        ))),
        ControlledSSE(reply_events(protocol)),
    ])
    with fifo.open("r+b", buffering=0):
        async with open_client(protocol, transport, pipeline_commands.registry(grace_seconds=0.1)) as agent:
            agent.switch_mode("plan")
            stream = agent.stream_reply("explore")
            try:
                leader = await asyncio.wait_for(spawned, timeout=3)
                pids = await pipeline_pids(leader)
                if ending == "cancelled":
                    agent.cancel()
                    agent.cancel()
                    with pytest.raises(RuntimeError, match="Cancel.*cleanup"):
                        agent.switch_mode("work")
                    await asyncio.wait_for(agent.wait_idle(), timeout=3)
                events = [event async for event in stream]
                assert agent.mode == "plan" and agent.is_idle
                [pipeline, skipped] = [event for event in events if isinstance(event, ToolFinished)]
                assert skipped.result.status == "skipped" and skipped.duration_seconds is None
                assert [event.call_id for event in events if isinstance(event, ToolStarted)] == ["pipeline"]
                assert isinstance(events[-1], TurnFinished)
                if ending == "cancelled":
                    assert pipeline.result.status == "cancelled" and events[-1].reason == "cancelled"
                    assert len(transport.requests) == 1
                    _ = [event async for event in agent.stream_reply("continue exploring")]
                else:
                    assert pipeline.result.error_code == "timeout" and events[-1].reason == "completed", pipeline.result
                assert not (tmp_path / "written.txt").exists()
                for pid in pids:
                    assert process_state(pid) in {"dead", "zombie"}
                pairs = result_pairs(protocol, transport.requests[1])
                assert [result["status"] for _, result in pairs] == [pipeline.result.status, "skipped"]
            finally:
                await stream.aclose()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("limited", [False, True])
async def test_plan_pipeline_keeps_output_limits_and_real_session_logs(
    tmp_path: Path, pipeline_commands: Commands, protocol: str, limited: bool,
) -> None:
    content = "".join(f"TODO {number}\n" for number in range(100))
    (tmp_path / "notes.txt").write_text(content, encoding="utf-8")
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call("pipeline", "cat <notes.txt | grep -F TODO"),))),
        ControlledSSE(reply_events(protocol)),
    ])
    registry = pipeline_commands.registry(line_limit=2, byte_limit=1024, log_limit=64 if limited else 4096)
    async with open_client(protocol, transport, registry) as agent:
        agent.switch_mode("plan")
        events = [event async for event in agent.stream_reply("explore")]
        [result] = [event.result for event in events if isinstance(event, ToolFinished)]
        log = result.details["log_path"]
        assert isinstance(log, str)
        if limited:
            assert result.error_code == "output_limit_exceeded", result
            assert Path(log).read_bytes() == content.encode()[:64]
        else:
            assert result.status == "success" and result.details["truncated_by"] == "lines", result
            assert result.output.endswith("TODO 98\nTODO 99\n")
            assert Path(log).read_text(encoding="utf-8") == content
        assert result_pairs(protocol, transport.requests[1])[-1][1]["details"]["log_path"] == log


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_work_mode_keeps_writing_pipeline_redirections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("skip\nTODO\n", encoding="utf-8")
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (
            command_call("work", "cat <notes.txt | grep -F TODO >written.txt && cat written.txt"),
        ))),
        ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(
        provider_config(protocol), transport=transport, permission_mode="bypassPermissions",
    ) as agent:
        events = [event async for event in agent.stream_reply("implement")]
        assert agent.mode == "work"
    [result] = [event.result for event in events if isinstance(event, ToolFinished)]
    assert result.status == "success" and result.output.endswith("TODO\n"), result
    assert (tmp_path / "written.txt").read_text(encoding="utf-8") == "TODO\n"
