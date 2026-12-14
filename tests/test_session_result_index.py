"""Recover saved Tool Results after compaction through the Agent's read_file tool."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from replux.agent import create_agent
from replux.events import CompactionFinished, ToolFinished
from tests.support import RecordingTransport, provider_config
from tests.test_manual_compaction import OLD_REPLY, RESPONSE
from tests.test_mcp_results import indexed_results
from tests.test_mcp_tool_calls import call
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_sessions import records
from tests.test_tool_batch import read_call, result_pairs
from tests.test_write_file import write_call


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_read_the_original_log_after_two_compactions_without_rerunning_the_command(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    metrics = tmp_path / "metrics"
    data = "start\nloss=0.1200542\nloss=0.1200543\nfinished\n"
    metrics.write_text(data, encoding="utf-8")
    command = call("measure", "run_command", command="echo ran >> runs; cat metrics", tail_lines=1)
    transport = RecordingTransport([
        text_response(protocol, OLD_REPLY * 3),
        tool_response(protocol, command), text_response(protocol, "Collected measurements."),
        text_response(protocol, RESPONSE.replace("api.py", "first-summary")), text_response(protocol, "Review ready."),
        text_response(protocol, RESPONSE.replace("api.py", "second-summary")), text_response(protocol, "Checking the log."),
    ])
    config = replace(provider_config(protocol), context_window=32_000)
    async with create_agent(config, transport=transport) as agent:
        await complete_turn(agent, "Review the experiment.")
        await complete_turn(agent, "Run the measurements.", measure="allow_once")
        _, preview = result_pairs(protocol, transport.requests[-1])[0]
        assert "finished" in preview["output"] and "loss=" not in preview["output"]
        log = Path(preview["details"]["log_path"])
        for prompt in ("Review the results.", "Verify the second loss value."):
            assert [e.reason async for e in agent.compact() if isinstance(e, CompactionFinished)] == ["completed"]
            await complete_turn(agent, prompt)

        first, second = transport.requests[4], transport.requests[6]
        assert result_pairs(protocol, first) == [("measure", preview)]
        assert not result_pairs(protocol, second) and str(log) not in second.content.decode()
        field = "messages" if protocol == "anthropic" else "input"
        boundary = json.loads(second.content)[field][2]["content"]
        assert "read_file" in boundary and "index" in boundary
        index = Path(boundary.splitlines()[-1])
        assert index == agent.session.path / "results.jsonl" and index.is_file()
        assert log.parent == agent.session.path / "artifacts"
        assert str(index) in first.content.decode() and second.content.decode().count(str(index)) == 1
        assert not any(b"loss=" in request.content for request in transport.requests)

    archive = records(index.parent)
    summaries = [r for r in archive if r["type"] == "compaction"]
    assert len(summaries) == 2 and "second-summary" in summaries[-1]["summary"]
    assert any(r.get("content") == OLD_REPLY * 3 for r in archive)
    assert log.read_text() == data
    subprocess.run(
        [sys.executable, "-c",
         "import asyncio, sys; from tests.test_session_result_index import read_after_restart; "
         "asyncio.run(read_after_restart(*sys.argv[1:]))", protocol, str(index)],
        check=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
    )
    assert (tmp_path / "runs").read_text(encoding="utf-8") == "ran\n"
    assert metrics.read_text(encoding="utf-8") == data
    assert [log] == list(log.parent.iterdir())


async def read_after_restart(protocol: str, saved_index: str) -> None:
    index = Path(saved_index)
    transport = RecordingTransport([
        tool_response(protocol, call("measure", "run_command", command="echo unrelated; echo finished", tail_lines=1)),
        text_response(protocol, "Another measurement."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        await complete_turn(agent, "Measure independently.", measure="allow_once")
        other_index = agent.session.path / "results.jsonl"
        other_log = Path(json.loads(other_index.read_text())["log_path"])
        turns = agent.switch_session(index.parent.name)
        assert turns[0].reply == OLD_REPLY * 3 and turns[1].reply == "Collected measurements."
        assert len(transport.requests) == 2
        transport.enqueue(tool_response(protocol, read_call("index", str(index))), text_response(protocol, "Found it."))
        await complete_turn(agent, "Find the original log.")
        resumed = transport.requests[2]
        assert resumed.content.count(str(index).encode()) == 1 and not result_pairs(protocol, resumed)
        for once in (b"second-summary", b"Review ready.", b"Checking the log.", b"The summary above"):
            assert resumed.content.count(once) == 1
        for hidden in (b"first-summary", b"Old details.", b"Collected measurements.", b"echo ran"):
            assert hidden not in resumed.content
        assert b"loss=" not in transport.requests[-1].content and b"unrelated" not in transport.requests[-1].content
        _, listing = result_pairs(protocol, transport.requests[-1])[-1]
        entry = json.loads(listing["output"].split("\t", 1)[1])
        assert (entry["turn"], entry["step"], entry["call"], entry["call_id"]) == (2, 1, 1, "measure")
        assert entry["tool"] == "run_command" and entry["status"] == "success"
        path = entry["log_path"]
        assert Path(path) != other_log and other_log.read_text() == "unrelated\nfinished\n"
        offset = 1
        for page in ("first", "second"):
            transport.enqueue(
                tool_response(protocol, call(page, "read_file", path=path, offset=offset, limit=2)),
                text_response(protocol, "Read."),
            )
            await complete_turn(agent, "Read the next page.")
            _, result = result_pairs(protocol, transport.requests[-1])[-1]
            if page == "first":
                offset = result["details"]["next_offset"]
        assert result["output"] == "3\tloss=0.1200543\n4\tfinished"
        assert json.loads(index.read_text()) == entry
        transport.enqueue(
            tool_response(protocol, read_call("outside", str(other_log))),
            tool_response(protocol, write_call("modify", path, "overwrite")),
            text_response(protocol, "Denied."),
        )
        await complete_turn(agent, "Check access.")
        denied = result_pairs(protocol, transport.requests[-1])[-2:]
        assert [r["details"]["denied_by"] for _, r in denied] == ["path_sandbox", "path_sandbox"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_short_command_logs_have_a_read_only_index_subject_to_permissions(
    protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes").write_text("Example", encoding="utf-8")
    transport = RecordingTransport([
        tool_response(protocol, read_call("notes", "notes"), call("run", "run_command", command="printf 0.125")),
        text_response(protocol, "Measured."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Check the value.", run="allow_once")
        run = next(e.result for e in events if isinstance(e, ToolFinished) and e.call_id == "run")
        assert run.log is not None and "log_path" not in run.details
        entry, = indexed_results(Path(run.log.path))
        assert entry["call"] == 2 and entry["log_path"] == run.log.path and "0.125" not in str(entry)

        index = agent.session.path / "results.jsonl"
        agent.switch_permission_mode("strict")
        transport.enqueue(
            tool_response(protocol, read_call("inspect", str(index)), write_call("overwrite", str(index), "changed")),
            text_response(protocol, "Read only."),
        )
        await complete_turn(agent, "Check index access.", inspect="allow_once")
        read, write = [result for _, result in result_pairs(protocol, transport.requests[-1])[-2:]]
        assert read["status"] == "success" and run.log.path in read["output"]
        assert write["error_code"] == "permission_denied" and write["details"]["denied_by"] == "path_sandbox"
        assert json.loads(index.read_text(encoding="utf-8")) == entry


async def test_granting_the_parent_directory_keeps_previous_session_results_read_only() -> None:
    transport = RecordingTransport([
        tool_response("anthropic", call("run", "run_command", command="printf original")),
        text_response("anthropic", "Recorded."),
    ])
    async with create_agent(
        provider_config(), allowed_paths=["~"], permission_mode="bypassPermissions", transport=transport,
    ) as agent:
        await complete_turn(agent, "Collect results.")
        index = agent.session.path / "results.jsonl"
        original = index.read_bytes()
        log = Path(json.loads(original)["log_path"])
        agent.switch_session()
        transport.enqueue(
            tool_response("anthropic", write_call("log", str(log), "replacement")),
            tool_response("anthropic", write_call("index", str(index), "replacement")),
            text_response("anthropic", "Checked."),
        )
        await complete_turn(agent, "Check both paths.")
    results = result_pairs("anthropic", transport.requests[-1])
    assert [result["details"]["denied_by"] for _, result in results] == ["path_sandbox", "path_sandbox"]
    assert log.read_text() == "original" and index.read_bytes() == original


async def test_command_start_failure_does_not_leave_an_unindexed_log() -> None:
    transport = RecordingTransport([
        tool_response("anthropic", call("run", "run_command", command="echo ready")),
        text_response("anthropic", "Could not start the command."),
    ])
    async with create_agent(provider_config(), transport=transport, bash="./missing-bash") as agent:
        await complete_turn(agent, "Check the command.", run="allow_once")
    [log] = (agent.session.path / "artifacts").glob("*.log")
    [entry] = indexed_results(log)
    assert entry["call_id"] == "run" and entry["error_code"] == "command_failed"
    assert entry["log_path"] == str(log) and entry["exit_code"] is None and log.read_bytes() == b""
