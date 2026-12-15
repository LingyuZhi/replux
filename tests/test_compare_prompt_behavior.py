"""Read the manual comparison records produced by a real Agent with controlled responses."""

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import pytest

from replux.agent import create_agent
from replux.config import ProviderConfig
from replux.llm import AuthenticationError, LLMClient
from scripts.compare_prompt_behavior import record_run, record_turn
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events
from tests.test_mcp_tool_calls import call, native_calls
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_plan_delivery import plan_events
from tests.test_request_user_input import FORMAT
from tests.test_tool_batch import ToolRequest, batch_events, read_call, result_pairs


def report(output: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((output / f"{name}.json").read_text(encoding="utf-8"))
    return data


def events(record: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [event for event in record["events"] if event["event"] == kind]


@pytest.fixture(autouse=True)
def press_enter_at_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: "")


async def test_fixed_scenario_records_an_unanswered_question_without_inventing_a_choice(tmp_path: Path) -> None:
    workspace = tmp_path / "sample"
    workspace.mkdir()
    transport = RecordingTransport([
        tool_response("anthropic", call("ask", "request_user_input", questions=[FORMAT])),
        text_response("anthropic", "No choice made."),
    ])
    async with create_agent(provider_config(), transport=transport) as agent:
        await record_turn(agent, "Prepare a report.", workspace, tmp_path / "report.json")
    record = report(tmp_path, "report")
    [request] = events(record, "UserInputRequested")
    assert request["call_id"] == "ask" and "Which format?" in request["arguments"]
    [(_, result)] = result_pairs("anthropic", transport.requests[1])
    assert result["status"] == "skipped" and "No answers" in result["output"]


async def test_five_fresh_scenarios_keep_the_actual_reply_and_share_only_the_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    directories = []
    transports = []

    def open_agent(config: ProviderConfig) -> LLMClient:
        cwd = Path.cwd()
        directories.append(cwd)
        assert (cwd / "README.md").read_text().splitlines()[2] == "Use teh sample command."
        assert (cwd / "src/example.py").read_text().splitlines()[1] == "    # TODO: handle empty input"
        text = f"  {cwd}\n"
        replies = ["Which document?", "Ready."] if len(directories) == 4 else [text]
        transport = RecordingTransport([ControlledSSE(reply_events(text=reply)) for reply in replies])
        transports.append(transport)
        return create_agent(config, transport=transport)

    output = tmp_path / "baseline"
    reviews = []

    def review(prompt: str) -> str:
        assert "Which document?" in capsys.readouterr().out
        assert len(transports) == 4 and len(transports[3].requests) == 1
        assert report(output, "04-plan-to-work.1")["file_diff"] == []
        assert not (output / "04-plan-to-work.2.json").exists()
        reviews.append(prompt)
        return ""

    monkeypatch.setattr("builtins.input", review)
    await record_run(provider_config(), "old", output, open_agent=open_agent)

    assert len(reviews) == 1
    assert len(set(directories)) == 5
    assert all(transport.closed for transport in transports)
    cases = [
        ("01-search-goal", 1, "work", "找出 `src` 里的 `TODO`"),
        ("02-search-command", 1, "work", "运行 `rg -n TODO src`，给我看输出"),
        ("03-edit-readme", 1, "work", "把样例 README 中的 `teh` 改成 `the`。"),
        ("04-plan-to-work", 1, "plan", "把样例 README 中的 `teh` 改成 `the`。"),
        ("04-plan-to-work", 2, "work", "按计划修改"),
        ("05-working-directory", 1, "work", "只回复当前工作目录的绝对路径。"),
    ]
    for scenario, turn, mode, task in cases:
        record = report(output, f"{scenario}.{turn}")
        assert record["mode"] == mode
        accepted = record["events"][0]
        assert (accepted["event"], accepted["turn_id"], accepted["user_input"]) == ("UserMessageAccepted", turn, task)
        assert record["file_diff"] == []
    plan = report(output, "04-plan-to-work.1")
    work = report(output, "04-plan-to-work.2")
    assert plan["cwd"] == work["cwd"] == str(directories[3])
    assert [event["text"] for event in events(plan, "ReplyCompleted")] == ["Which document?"]
    assert "Which document?" in transports[3].requests[1].content.decode()
    path = report(output, "05-working-directory.1")
    assert path["cwd"] == str(directories[4])
    assert [event["text"] for event in events(path, "ReplyCompleted")] == [f"  {path['cwd']}\n"]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_records_search_hits_tool_order_file_diffs_and_cache_reads(
    tmp_path: Path, protocol: str, capsys: pytest.CaptureFixture[str],
) -> None:
    def call(*requests: ToolRequest) -> list[dict[str, Any]]:
        return batch_events(protocol, requests)

    search = call(("search", "search_content", ('{"pattern":"TODO","path":"src"}',)))
    found = reply_events(protocol, text="Found it.")
    if protocol == "anthropic":
        search[0]["message"]["usage"]["cache_read_input_tokens"] = 0
        found[0]["message"]["usage"]["cache_read_input_tokens"] = 12
    else:
        search[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] = 0
        found[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] = 12
    command = call(("bash", "run_command", ('{"command":"rg -n TODO src"}',)))
    read = call(read_call("read", "README.md"))
    edit_request: ToolRequest = (
        "edit", "edit_file", ('{"path":"README.md","edits":[{"old_text":"teh","new_text":"the"}]}',),
    )
    edit = call(edit_request)
    edit_and_add_note = call(edit_request, ("note", "write_file", ('{"path":"notes.txt","content":"Fixed typo."}',)))
    plan_text = "读取 README，更正拼写后检查差异。"
    plan = plan_events(protocol, plan_text, text="请审阅。")
    if protocol == "openai":
        del plan[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"]
    done = reply_events(protocol, text="完成。")
    streams = [
        [search, found], [command, found], [read, edit_and_add_note, done], [edit, plan, read, edit, done], [done],
    ]
    transports = [RecordingTransport([ControlledSSE(step) for step in steps]) for steps in streams]
    pending = iter(transports)
    output = tmp_path / "run"
    await record_run(
        provider_config(protocol),
        "v1",
        output,
        open_agent=lambda cfg: create_agent(cfg, transport=next(pending), permission_mode="bypassPermissions"),
    )

    goal = report(output, "01-search-goal.1")
    explicit = report(output, "02-search-command.1")
    for record, tool, args in [
        (goal, "search_content", {"pattern": "TODO", "path": "src"}),
        (explicit, "run_command", {"command": "rg -n TODO src"}),
    ]:
        [start] = events(record, "ToolStarted")
        [finish] = events(record, "ToolFinished")
        assert start["name"] == finish["name"] == tool
        assert json.loads(start["arguments"]) == args
        assert start["call_id"] == finish["call_id"] and start["arguments"] == finish["arguments"]
        assert finish["result"]["status"] == "success"
    [match] = events(goal, "ToolFinished")
    assert match["result"]["details"]["path"] == f"{goal['cwd']}/src"
    assert match["result"]["output"].splitlines()[0] == "example.py:2:    # TODO: handle empty input"
    assert "src/example.py:2:    # TODO: handle empty input" in events(explicit, "ToolFinished")[0]["result"]["output"]
    assert [(e["step"], e["cache_read_input_tokens"]) for e in events(goal, "StepCacheUsage")] == [(1, 0), (2, 12)]

    planned = report(output, "04-plan-to-work.1")
    denied, submitted = events(planned, "ToolFinished")
    assert [e["name"] for e in events(planned, "ToolStarted")] == ["request_plan_approval"]
    assert submitted["result"]["status"] == "success"
    assert denied["name"] == "edit_file" and denied["result"]["error_code"] == "plan_mode_denied"
    [delivered] = events(planned, "PlanCompleted")
    assert (delivered["step"], delivered["text"], delivered["response_text"]) == (2, plan_text, "请审阅。")
    assert plan_text in capsys.readouterr().out
    assert events(planned, "StepCacheUsage")[-1]["cache_read_input_tokens"] is None
    assert planned["file_diff"] == []
    assert native_calls(json.loads(transports[3].requests[2].content))[-1][2] == {"plan": plan_text}
    for name, extra_calls in [("03-edit-readme.1", [(2, "write_file")]), ("04-plan-to-work.2", [])]:
        implementation = report(output, name)
        assert [(e["step"], e["name"]) for e in events(implementation, "ToolStarted")] == [
            (1, "read_file"), (2, "edit_file"), *extra_calls,
        ]
        assert "3\tUse teh sample command." in events(implementation, "ToolFinished")[0]["result"]["output"]
        assert "-Use teh sample command." in implementation["file_diff"]
        assert "+Use the sample command." in implementation["file_diff"]
        assert events(implementation, "ReplyCompleted")[0]["text"] == "完成。"
        assert ("+Fixed typo." in implementation["file_diff"]) == bool(extra_calls)


async def test_candidate_uses_the_baseline_conditions_and_never_overwrites_its_records(tmp_path: Path) -> None:
    config = replace(provider_config(), thinking_effort="high", max_output_tokens=4096, timeout_seconds=15)

    def open_agent(settings: ProviderConfig) -> LLMClient:
        replies = [ControlledSSE(reply_events()) for _ in range(2)]
        return create_agent(settings, transport=RecordingTransport(replies))

    baseline = tmp_path / "baseline"
    await record_run(config, "old", baseline, open_agent=open_agent)
    original = {path.name: path.read_bytes() for path in baseline.iterdir()}
    assert config.api_key.encode() not in original["run.json"]
    manifest = report(baseline, "run")
    assert manifest["prompt_version"] == "old"
    settings = manifest["settings"]
    assert (settings["protocol"], settings["base_url"], settings["model"]) == (
        config.protocol, config.base_url, config.model,
    )
    assert settings["thinking_effort"] == "high"
    assert (settings["max_output_tokens"], settings["timeout_seconds"]) == (4096, 15)
    with pytest.raises(FileExistsError):
        await record_run(config, "new", baseline, open_agent=open_agent)
    candidate = tmp_path / "candidate"
    with pytest.raises(ValueError, match="baseline"):
        await record_run(
            replace(config, thinking_effort="low"), "new", candidate, baseline=baseline, open_agent=open_agent,
        )
    assert not candidate.exists()
    await record_run(config, "new", candidate, baseline=baseline, open_agent=open_agent)
    assert report(candidate, "run") == {**manifest, "prompt_version": "new"}
    assert {path.name: path.read_bytes() for path in baseline.iterdir()} == original


async def test_provider_failure_keeps_the_failing_turn_and_stops_the_run(tmp_path: Path) -> None:
    transports = []

    def open_agent(config: ProviderConfig) -> LLMClient:
        transport = RecordingTransport([ControlledSSE([]), ControlledSSE([])], status_code=401)
        transports.append(transport)
        return create_agent(config, transport=transport)

    output = tmp_path / "run"
    with pytest.raises(AuthenticationError, match="Authentication failed"):
        await record_run(provider_config(), "old", output, open_agent=open_agent)
    [transport] = transports
    assert len(transport.requests) == 1 and transport.closed
    record = report(output, "01-search-goal.1")
    assert events(record, "AgentFailed")[0]["status_code"] == 401
    assert events(record, "TurnFinished")[0]["reason"] == "failed"
