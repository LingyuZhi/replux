"""Exact log excerpts in Agent events, provider requests and the Transcript."""

import asyncio
import json
from pathlib import Path

import pytest
from textual.widgets import Static, TextArea

from replux.agent import create_agent
from replux.events import ToolFinished
from replux.tui import RepluxApp, ToolCallView
from tests.support import RecordingTransport, provider_config
from tests.test_mcp_tool_calls import call, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import result_pairs


def write_metrics(log: Path) -> list[str]:
    lines = [f"2026-12-12T18:26:00.{n:06d}Z loss=0.125{n:06d} ms" for n in range(1, 2501)]
    log.write_text("\n".join(lines), encoding="utf-8")
    return lines


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_agent_reads_a_range_and_the_last_lines_with_original_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "metrics.log"
    lines = write_metrics(log)
    transport = RecordingTransport([
        tool_response(
            protocol, call("range", "read_file", path=log.name, offset=2497, limit=2),
            call("tail", "read_file", path=log.name, tail_lines=2),
        ),
        text_response(protocol, "Read both excerpts."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        events = await complete_turn(agent, "Compare the last two lines with the preceding two.")

    _, request = transport.requests
    results = dict(result_pairs(protocol, request))
    assert results == {e.call_id: json.loads(e.result.to_json()) for e in events if isinstance(e, ToolFinished)}
    assert results["range"]["output"].split("\n\n")[0] == f"2497\t{lines[-4]}\n2498\t{lines[-3]}"
    assert results["range"]["details"]["next_offset"] == 2499
    assert results["tail"] == {
        "status": "success", "output": f"2499\t{lines[-2]}\n2500\t{lines[-1]}",
        "details": {"path": str(log), "start_line": 2499, "end_line": 2500},
    }


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_command_preview_preserves_execution_and_the_agent_can_read_omitted_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    job = tmp_path / "job"
    job.mkdir()
    lines = write_metrics(job / "metrics.log")
    command = """printf '%s\\n' "$BASH_EXECUTION_STRING" >> runs.txt; cat metrics.log >&2; exit 17"""
    args = {"command": command, "cwd": job.name, "tail_lines": 2}
    transport = RecordingTransport([
        tool_response(protocol, call("run", "run_command", **args)), text_response(protocol, "Exit 17."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        events = await complete_turn(agent, "Run the job and show the last two lines.")
        _, request = transport.requests
        assert native_calls(json.loads(request.content)) == [("run", "run_command", args)]
        result = dict(result_pairs(protocol, request))["run"]
        assert result["status"] == "error" and result["error_code"] == "command_failed"
        assert [json.loads(e.result.to_json()) for e in events if isinstance(e, ToolFinished)] == [result]
        assert result["output"].split("\n\n", 1)[1] == "\n".join(lines[-2:])
        details = result["details"]
        assert details["exit_code"] == 17 and details["side_effects"] == "kept"
        assert details["cwd"] == str(job) and details["truncated_by"] == "lines_and_bytes"
        assert (details["start_line"], details["end_line"]) == (2499, 2500)
        log = Path(details["log_path"])
        assert log.read_bytes() == (job / "metrics.log").read_bytes()

        transport.enqueue(
            tool_response(protocol, call("earlier", "read_file", path=str(log), limit=1)),
            text_response(protocol, "Read the first line."),
        )
        await complete_turn(agent, "Check the first measurement.")
        assert len(transport.requests) == 4
        earlier = dict(result_pairs(protocol, transport.requests[-1]))["earlier"]
        assert earlier["output"].split("\n\n")[0] == f"1\t{lines[0]}"
        assert earlier["details"]["next_offset"] == 2
    assert (job / "runs.txt").read_text(encoding="utf-8") == command + "\n"
    assert log.read_bytes() == (job / "metrics.log").read_bytes()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_expanded_tool_details_match_the_excerpts_sent_to_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    last = "2026-12-12T18:26:00.002Z loss=0.0123002"
    (tmp_path / "out.log").write_text(f"first\n0.0123001\n{last}", encoding="utf-8")
    calls = (
        call("range", "read_file", path="out.log", offset=2, limit=1),
        call("tail", "read_file", path="out.log", tail_lines=1),
        call("run", "run_command", command="cat out.log; exit 9", tail_lines=1),
    )
    transport = RecordingTransport([tool_response(protocol, *calls), text_response(protocol, "Checked.")])
    config = provider_config(protocol)
    agent = create_agent(config, transport=transport, permission_mode="bypassPermissions")
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(140, 42)) as pilot:
        app.query_one("#prompt", TextArea).text = "Check the readings and the command."
        await pilot.press("enter")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
        await pilot.pause()
        results = dict(result_pairs(protocol, transport.requests[-1]))
        views = list(app.query(ToolCallView).results(ToolCallView))
        assert views[0].query_one(".tool-preview", Static).content == "└ Truncated · Lines 2–2"
        assert views[1].query_one(".tool-preview", Static).content == "└ Lines 3–3"
        assert views[2].query_one(".tool-status", Static).content == "Failed"
        for view, (key, _, (arguments,)) in zip(views, calls, strict=True):
            await pilot.click(view.query_one(".tool-heading"))
            assert view.query_one(".tool-details").display
            assert view.query_one(".tool-arguments", Static).content == arguments
            assert view.query_one(".tool-output", Static).content == results[key]["output"]
            assert json.loads(str(view.query_one(".tool-result-details", Static).content)) == results[key]["details"]
            await pilot.press("enter")
        assert results["tail"]["output"] == f"3\t{last}"
        assert results["run"]["output"].split("\n\n", 1)[1] == last
        details = results["run"]["details"]
        assert details["exit_code"] == 9 and details["start_line"] == details["end_line"] == 3
        assert views[2].query_one(".tool-log", Static).content == details["log_path"]
        assert len(transport.requests) == 2
