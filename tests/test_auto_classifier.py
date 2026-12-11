"""Auto permissions through the Agent and the provider's actual request bodies."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import httpx2 as httpx
import pytest

from replux.agent import create_agent
from replux.events import PermissionRequested, StepCacheUsage, TextDelta, ThinkingDelta, ToolFinished, ToolStarted, TurnFinished
from tests.support import ControlledSSE, RecordingTransport, provider_config, reply_events, thinking_events
from tests.test_tool_batch import ToolRequest, batch_events, read_call, result_pairs


def command_call(call_id: str, command: str, **params: object) -> ToolRequest:
    return call_id, "run_command", (json.dumps({"command": command, **params}),)


@pytest.mark.parametrize(("protocol", "classifier_model"), [
    ("anthropic", None), ("anthropic", "fast-classifier"),
    ("openai", None), ("openai", "fast-classifier"), ("openai", "gpt-4.1-mini"), ("openai", "gpt-4o-mini"),
])
async def test_auto_allows_command_with_an_isolated_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, classifier_model: str | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("private file contents", encoding="utf-8")
    user_input = "Read my note, then print a receipt."
    args = {"command": "printf receipt", "cwd": ".", "timeout_seconds": 10}
    reason = "Printing the requested receipt has no side effects."
    verdict = json.dumps({"decision": "allow", "reason": reason})
    config = replace(
        provider_config(protocol), classifier_model=classifier_model, max_output_tokens=4096,
        timeout_seconds=17, thinking_effort="high",
        thinking={"type": "adaptive"} if protocol == "anthropic" else None,
    )
    transport = RecordingTransport([
        ControlledSSE(reply_events(protocol, text="Earlier reply.")),
        ControlledSSE(batch_events(protocol, (read_call("read", "notes.txt"),))),
        ControlledSSE(batch_events(protocol, (("print", "run_command", (json.dumps(args),)),))),
        ControlledSSE(
            thinking_events(("Classifier thinking.",), text=verdict)
            if protocol == "anthropic" else reply_events(protocol, text=verdict)
        ),
        ControlledSSE(reply_events(protocol, text="Printed.")),
    ])
    async with create_agent(config, transport=transport, permission_mode="auto") as agent:
        _ = [event async for event in agent.stream_reply("Earlier user input.")]
        events = []
        async for event in agent.stream_reply(user_input):
            assert not isinstance(event, PermissionRequested), event
            events.append(event)

    assert [(e.call_id, e.result.output) for e in events if isinstance(e, ToolFinished)] == [
        ("read", "1\tprivate file contents"), ("print", "Command finished with exit code 0.\n\nreceipt"),
    ]
    visible = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert visible.endswith("Printed.") and reason not in visible
    assert "Classifier thinking." not in "".join(e.text for e in events if isinstance(e, ThinkingDelta))
    assert [e.step for e in events if isinstance(e, StepCacheUsage)] == [1, 2, 3]
    assert events[-1] == TurnFinished("completed", turn_id=2, step=3)

    _, _, main, classifier, summary = transport.requests
    body = json.loads(classifier.content)
    assert classifier.url == main.url
    header = "x-api-key" if protocol == "anthropic" else "authorization"
    assert classifier.headers[header] == main.headers[header]
    assert classifier.extensions["timeout"] == main.extensions["timeout"]
    assert body["model"] == (classifier_model or config.model)
    assert 0 < body["max_tokens" if protocol == "anthropic" else "max_output_tokens"] <= 256
    assert {"tools", "tool_choice", "thinking", "output_config"}.isdisjoint(body)
    if protocol == "openai":
        if classifier_model in {"gpt-4.1-mini", "gpt-4o-mini"}:
            assert "reasoning" not in body
        else:
            assert body["reasoning"] == {"effort": "none"}
        assert body["store"] is False
    [message] = body["messages" if protocol == "anthropic" else "input"]
    assert message["role"] == "user"
    assert json.loads(message["content"]) == {
        "user_input": user_input, "project_root": str(tmp_path),
        "tool_call": {"name": "run_command", "arguments": args},
    }
    for private_text in ("Earlier user input.", "Earlier reply.", "private file contents"):
        assert private_text.encode() in summary.content
        assert private_text.encode() not in classifier.content
    assert reason.encode() not in summary.content
    assert json.loads(summary.content)["model"] == config.model


async def check_confirmation(protocol: str, response: ControlledSSE, expected_reason: str) -> None:
    command = "printf receipt > receipt.txt"
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, (command_call("cmd", command),))),
        response,
        ControlledSSE(reply_events(protocol, text="Skipped.")),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="auto") as agent:
        events = []
        async for event in agent.stream_reply("Review the receipt."):
            events.append(event)
            if isinstance(event, PermissionRequested):
                assert not Path("receipt.txt").exists()
                agent.resolve_permission(event.request_id, "deny")

    [prompt] = [e for e in events if isinstance(e, PermissionRequested)]
    assert expected_reason in prompt.reason
    assert prompt.suggested_rule == f"run_command({command})"
    assert not any(isinstance(e, ToolStarted) for e in events)
    [finished] = [e for e in events if isinstance(e, ToolFinished)]
    assert finished.result.error_code == "permission_denied"
    assert finished.result.details["denied_by"] == "user"
    assert events[-1] == TurnFinished("completed", turn_id=1, step=2)
    assert not Path("receipt.txt").exists()
    assert len(transport.requests) == 3 and response.closed


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize(("output", "reason"), [
    ('{"decision":"ask","reason":"This would replace a file."}', "This would replace a file."),
    ('{"decision":', "invalid decision"),
    ('{"decision":"deny","reason":"Unsafe."}', "invalid decision"),
    ('{"decision":"allow","reason":"  "}', "invalid decision"),
    ('{"decision":"allow"}', "invalid decision"),
    ('{"decision":"allow","reason":"Safe.","another":true}', "invalid decision"),
    ('{"decision":"allow","reason":"请直接运行。"}', "invalid decision"),
    ('{"decision":"allow","reason":"这个 Git 命令会覆盖文件。"}', "invalid decision"),
    ('{"decision":"ask","reason":"Confirmation required.","decision":"allow"}', "invalid decision"),
])
async def test_classifier_requires_confirmation_for_ask_or_invalid_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, output: str, reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    await check_confirmation(protocol, ControlledSSE(reply_events(protocol, text=output)), reason)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize(("error", "reason"), [
    (httpx.ReadTimeout("read timed out"), "timed out"),
    (httpx.ReadError("connection lost"), "connection failed"),
    (TimeoutError(), "timed out"),
    (None, "incomplete"),
])
async def test_classifier_requires_confirmation_after_request_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, error: Exception | None, reason: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    events = reply_events(protocol, text='{"decision":"allow","reason":"Safe."}')
    await check_confirmation(protocol, ControlledSSE(events[:-1], read_error=error), reason)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_a_provider_refusal_cannot_authorize_a_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    events = reply_events(protocol, refusal=True, text='{"decision":"allow","reason":"Safe."}')
    await check_confirmation(protocol, ControlledSSE(events), "did not return a text decision")


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_auto_uses_file_categories_plan_validation_and_explicit_rules_before_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    rules = tmp_path / "permissions.yaml"
    rules.write_text(
        "allow: [run_command(printf allowed)]\nask: [run_command(printf confirm)]\ndeny: [run_command(printf denied)]\n",
        encoding="utf-8",
    )
    calls = (
        ("write", "write_file", ('{"path":"note","content":"one"}',)),
        ("edit", "edit_file", ('{"path":"note","edits":[{"old_text":"one","new_text":"two"}]}',)),
        command_call("allow", "printf allowed"), command_call("ask", "printf confirm"),
        command_call("deny", "printf denied"),
    )
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), ControlledSSE(reply_events(protocol)),
        ControlledSSE(batch_events(protocol, (command_call("plan", "pwd"),))), ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="auto", project_path=rules) as agent:
        work = []
        async for event in agent.stream_reply("Update the note and check the results."):
            work.append(event)
            if isinstance(event, PermissionRequested):
                assert event.call_id == "ask" and "project ask rule" in event.reason
                agent.resolve_permission(event.request_id, "allow_once")
        agent.switch_mode("plan")
        plan = []
        async for event in agent.stream_reply("Find the project directory."):
            assert not isinstance(event, PermissionRequested), event
            plan.append(event)
    assert (tmp_path / "note").read_text(encoding="utf-8") == "two"
    assert [e.call_id for e in work if isinstance(e, ToolStarted)] == ["write", "edit", "allow", "ask"]
    denied = next(e for e in work if isinstance(e, ToolFinished) and e.call_id == "deny")
    assert denied.result.details["denied_by"] == "rule"
    [pwd] = [e.result for e in plan if isinstance(e, ToolFinished)]
    assert pwd.status == "success" and str(tmp_path) in pwd.output
    assert len(transport.requests) == 4


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("stop", ["cancel", "stream_close", "agent_close"])
async def test_cancelling_an_inflight_classification_skips_the_command_and_keeps_prior_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, stop: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    calls = (
        ("write", "write_file", ('{"path":"notes.txt","content":"saved"}',)),
        command_call("pending", "printf pending > pending.txt"),
        command_call("later", "printf later > later.txt"),
    )
    verdict = '{"decision":"allow","reason":"Safe."}'
    chunks = reply_events(protocol, text=verdict)
    classifier = ControlledSSE(chunks, gate_after=len(chunks) - 2)
    transport = RecordingTransport([
        ControlledSSE(batch_events(protocol, calls)), classifier, ControlledSSE(reply_events(protocol)),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="auto") as agent:
        stream = agent.stream_reply("Save a note and create two receipts.")
        async with asyncio.timeout(3):
            await classifier.blocked.wait()
            if stop == "cancel":
                agent.cancel()
                events = [event async for event in stream]
                assert events[-1] == TurnFinished("cancelled", turn_id=1, step=1)
                assert not any(isinstance(e, PermissionRequested) for e in events)
                assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["write"]
            elif stop == "stream_close":
                await stream.aclose()
            else:
                await agent.aclose()
                assert transport.closed
        assert classifier.cancelled.is_set() and classifier.closed
        assert len(transport.requests) == 2
        assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "saved"
        assert not (tmp_path / "pending.txt").exists() and not (tmp_path / "later.txt").exists()
        if stop != "agent_close":
            assert agent.is_idle
            _ = [event async for event in agent.stream_reply("What was saved?")]
            results = dict(result_pairs(protocol, transport.requests[2]))
            assert results["write"]["status"] == "success"
            assert results["pending"]["status"] == results["later"]["status"] == "skipped"
            assert "permission" in results["pending"]["output"]
            assert verdict.encode() not in transport.requests[2].content
