import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from replux.agent import Agent, create_agent
from replux.llm import (
    AnthropicAdapter, IncompleteReplyError, ReplyCompleted, StreamEvent, TextDelta, ThinkingDelta,
    ToolFinished, ToolStarted,
)
from replux.skills import discover_skills
from replux.tools import Tool, ToolDefinition, ToolParams, ToolRegistry, ToolResult, create_default_registry
from replux.tools.load_skill import LoadSkillTool
from tests.support import (
    CONTEXT_BUDGET, SESSION_ENVIRONMENT, ControlledSSE, RecordingTransport, function_call_events, native_reply, native_tool_use,
    provider_config, reply_content, reply_events, tool_use_events, turn_input,
)


def _default_work_definitions(root: Path) -> list[ToolDefinition]:
    registry = create_default_registry(root)
    catalog, _ = discover_skills(root, root)
    if catalog:
        registry.register(LoadSkillTool(catalog, lambda entry: entry))
    return registry.definitions()


def anthropic_tools(root: Path) -> list[dict[str, Any]]:
    return [
        {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}
        for tool in _default_work_definitions(root)
    ]


def tool_result_message(call_id: str, result: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {"role": "user", "content": [{
        "type": "tool_result", "tool_use_id": call_id, "content": result, "is_error": is_error,
    }]}


def responses_tools(root: Path) -> list[dict[str, Any]]:
    return [
        {
            "type": "function", "name": tool.name, "description": tool.description,
            "parameters": tool.input_schema, "strict": False,
        }
        for tool in _default_work_definitions(root)
    ]


def responses_input(request: Any) -> list[dict[str, Any]]:
    """Request input with function_call_output text decoded from JSON."""
    decoded = json.loads(request.content)["input"]
    for item in decoded:
        if item.get("type") == "function_call_output":
            item["output"] = json.loads(item["output"])
    return list(decoded)


def messages(request: Any) -> list[dict[str, Any]]:
    """Request messages with tool_result content decoded from its JSON text."""
    decoded = json.loads(request.content)["messages"]
    for message in decoded:
        if isinstance(message["content"], list):
            for block in message["content"]:
                if block["type"] == "tool_result":
                    block["content"] = json.loads(block["content"])
    return list(decoded)


async def test_anthropic_reads_a_real_file_and_keeps_tools_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "notes.txt").write_text("第一行\nsecond\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    streams = [ControlledSSE(tool_use_events()), ControlledSSE(reply_events()), ControlledSSE(reply_events())]
    transport = RecordingTransport(streams)
    async with create_agent(provider_config(), transport=transport) as client:
        monkeypatch.chdir(tmp_path.parent)
        received = [event async for event in reply_content(client, "读一下 notes.txt")]
        _ = [event async for event in reply_content(client, "follow-up")]

    result = ToolResult("success", "1\t第一行\n2\tsecond", details={
        "path": str(tmp_path / "notes.txt"), "start_line": 1, "end_line": 2,
    })
    finished = received[3]
    assert isinstance(finished, ToolFinished) and finished.duration_seconds is not None
    assert received == [
        ThinkingDelta("先看文件"), TextDelta("我先读文件。"),
        ToolStarted("toolu_read", "read_file", "path=notes.txt", '{"path": "notes.txt"}'),
        ToolFinished("toolu_read", "read_file", "path=notes.txt", result, finished.duration_seconds, '{"path": "notes.txt"}'),
        TextDelta("你好"), TextDelta("，世界\n"), ReplyCompleted("end_turn", 11, 5),
    ]
    first, summary, follow_up = (json.loads(request.content) for request in transport.requests)
    assert first["tools"] == anthropic_tools(tmp_path)
    assert "tool_choice" not in first
    assert first["messages"] == [SESSION_ENVIRONMENT, *turn_input("读一下 notes.txt")]
    assert summary["tools"] == first["tools"]
    assert "tool_choice" not in summary
    committed = [
        SESSION_ENVIRONMENT, *turn_input("读一下 notes.txt"),
        native_tool_use({"path": "notes.txt"}),
        tool_result_message("toolu_read", json.loads(result.to_json())),
        CONTEXT_BUDGET,
    ]
    assert messages(transport.requests[1]) == committed
    assert messages(transport.requests[2]) == [*committed, *native_reply("anthropic"), *turn_input("follow-up")]
    assert "tool_choice" not in follow_up
    assert all(stream.closed for stream in streams)


async def test_responses_reads_real_files_and_pairs_results_by_call_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "notes.txt").write_text("第一行\nsecond\n", encoding="utf-8")
    (tmp_path / "other.txt").write_text("only\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    calls = (
        ("fc_notes", "call_notes", "read_file", ('{"path": ', '"notes.txt"}')),
        ("fc_other", "call_other", "read_file", ('{"path": "', 'other.txt"}')),
    )
    # Finished output items carry different arguments, so only per-item pieces read the real files.
    streams = [
        ControlledSSE(function_call_events(calls, completed_arguments=('{"path":"wrong.txt"}', '{"path":"also-wrong.txt"}'))),
        ControlledSSE(reply_events("openai")),
        ControlledSSE(reply_events("openai")),
    ]
    transport = RecordingTransport(streams)
    async with create_agent(provider_config("openai"), transport=transport) as client:
        monkeypatch.chdir(tmp_path.parent)
        received = [event async for event in reply_content(client, "读一下 notes.txt")]
        _ = [event async for event in reply_content(client, "follow-up")]

    notes = ToolResult("success", "1\t第一行\n2\tsecond", details={
        "path": str(tmp_path / "notes.txt"), "start_line": 1, "end_line": 2,
    })
    other = ToolResult("success", "1\tonly", details={
        "path": str(tmp_path / "other.txt"), "start_line": 1, "end_line": 1,
    })
    finished = {event.call_id: event for event in received if isinstance(event, ToolFinished)}
    assert len([event for event in received if isinstance(event, ToolFinished)]) == len(finished) == 2
    assert all(event.duration_seconds is not None for event in finished.values())
    assert [event for event in received if not isinstance(event, (ToolStarted, ToolFinished))] == [
        TextDelta("我先读文件。"),
        TextDelta("你好"), TextDelta("，世界\n"), ReplyCompleted("completed", 11, 5),
    ]
    assert [
        event for event in received if isinstance(event, (ToolStarted, ToolFinished)) and event.call_id == "call_notes"
    ] == [
        ToolStarted("call_notes", "read_file", "path=notes.txt", '{"path": "notes.txt"}'),
        ToolFinished("call_notes", "read_file", "path=notes.txt", notes, finished["call_notes"].duration_seconds, '{"path": "notes.txt"}'),
    ]
    assert [
        event for event in received if isinstance(event, (ToolStarted, ToolFinished)) and event.call_id == "call_other"
    ] == [
        ToolStarted("call_other", "read_file", "path=other.txt", '{"path": "other.txt"}'),
        ToolFinished("call_other", "read_file", "path=other.txt", other, finished["call_other"].duration_seconds, '{"path": "other.txt"}'),
    ]
    first, summary, follow_up = (json.loads(request.content) for request in transport.requests)
    assert str(transport.requests[0].url).endswith("/responses")
    assert first["tools"] == responses_tools(tmp_path)
    assert "tool_choice" not in first
    assert first["input"] == [SESSION_ENVIRONMENT, *turn_input("读一下 notes.txt")]
    assert first["store"] is False
    assert summary["tools"] == first["tools"]
    assert "tool_choice" not in summary
    assert follow_up["tools"] == first["tools"]
    assert "tool_choice" not in follow_up
    reasoning = {
        "id": "rs_offline", "type": "reasoning", "status": "completed",
        "summary": [{"type": "summary_text", "text": "offline reasoning summary"}],
        "encrypted_content": "opaque-offline-data",
    }
    message = {
        "id": "msg_offline", "type": "message", "role": "assistant", "status": "completed",
        "phase": "commentary",
        "content": [{"type": "output_text", "text": "我先读文件。", "annotations": [], "logprobs": []}],
    }
    committed = [
        SESSION_ENVIRONMENT, *turn_input("读一下 notes.txt"),
        reasoning,
        message,
        {
            "id": "fc_notes", "type": "function_call", "call_id": "call_notes", "name": "read_file",
            "arguments": '{"path": "notes.txt"}', "status": "completed",
        },
        {
            "id": "fc_other", "type": "function_call", "call_id": "call_other", "name": "read_file",
            "arguments": '{"path": "other.txt"}', "status": "completed",
        },
        {"type": "function_call_output", "call_id": "call_notes", "output": json.loads(notes.to_json())},
        {"type": "function_call_output", "call_id": "call_other", "output": json.loads(other.to_json())},
        CONTEXT_BUDGET,
    ]
    assert responses_input(transport.requests[1]) == committed
    assert responses_input(transport.requests[2]) == [*committed, *native_reply("openai"), *turn_input("follow-up")]
    assert all(stream.closed for stream in streams)


async def test_responses_tool_runs_only_after_the_response_completes_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("while streaming\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    events = function_call_events()
    pending = ControlledSSE(events, gate_after=len(events) - 2)
    pending.release_close.clear()
    transport = RecordingTransport([pending, ControlledSSE(reply_events("openai"))])
    received: list[StreamEvent] = []
    async with create_agent(provider_config("openai"), transport=transport) as client:
        async def consume() -> None:
            async for event in reply_content(client, "read it"):
                received.append(event)

        consuming = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            assert received == [TextDelta("我先读文件。")]
            notes.write_text("while closing\n", encoding="utf-8")
            pending.release.set()
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            assert received == [TextDelta("我先读文件。")]
            notes.write_text("after cleanup\n", encoding="utf-8")
        finally:
            pending.release.set()
            pending.release_close.set()
        await asyncio.wait_for(consuming, timeout=2)
    [finished] = [event for event in received if isinstance(event, ToolFinished)]
    assert finished.result.output == "1\tafter cleanup"
    assert isinstance(received[-1], ReplyCompleted)
    assert not any(isinstance(event, ReplyCompleted) for event in received[:received.index(finished)])
    assert len(transport.requests) == 2


@pytest.mark.parametrize("ending", ["eof", "incomplete", "unfinished_call"])
async def test_unfinished_responses_tool_call_executes_nothing_and_stays_out_of_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    (tmp_path / "notes.txt").write_text("content\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    events = function_call_events()
    if ending == "eof":
        events.pop()
    elif ending == "unfinished_call":
        events[-1]["response"]["output"][-1]["status"] = "incomplete"
    else:
        events[-1]["type"] = "response.incomplete"
        events[-1]["response"]["status"] = "incomplete"
        events[-1]["response"]["incomplete_details"] = {"reason": "max_output_tokens"}
    unfinished = ControlledSSE(events)
    transport = RecordingTransport([unfinished, ControlledSSE(reply_events("openai"))])
    received: list[StreamEvent] = []
    async with create_agent(provider_config("openai"), transport=transport) as client:
        with pytest.raises(IncompleteReplyError):
            async for event in reply_content(client, "read it"):
                received.append(event)
        assert received == [TextDelta("我先读文件。")]
        assert not any(isinstance(event, (ToolStarted, ToolFinished, ReplyCompleted)) for event in received)
        _ = [event async for event in reply_content(client, "follow-up")]
    assert unfinished.closed
    assert responses_input(transport.requests[1]) == [SESSION_ENVIRONMENT, *turn_input("follow-up")]


async def test_incomplete_responses_summary_is_not_committed_but_tool_results_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "notes.txt").write_text("content\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    summary = reply_events("openai")
    summary.pop()
    transport = RecordingTransport([
        ControlledSSE(function_call_events()), ControlledSSE(summary), ControlledSSE(reply_events("openai")),
    ])
    received: list[StreamEvent] = []
    async with create_agent(provider_config("openai"), transport=transport) as client:
        with pytest.raises(IncompleteReplyError):
            async for event in reply_content(client, "read it"):
                received.append(event)
        assert any(isinstance(event, ToolFinished) for event in received)
        assert not any(isinstance(event, ReplyCompleted) for event in received)
        _ = [event async for event in reply_content(client, "follow-up")]
    history = responses_input(transport.requests[2])
    initial = [SESSION_ENVIRONMENT, *turn_input("read it")]
    follow_up = turn_input("follow-up")
    assert history[:len(initial)] == initial
    _, _, call, result = history[len(initial):-len(follow_up)]
    assert call["type"] == "function_call" and call["call_id"] == "call_notes"
    assert call["id"] == "fc_notes"
    assert result == {
        "type": "function_call_output", "call_id": "call_notes",
        "output": json.loads(ToolResult("success", "1\tcontent", details={
            "path": str(tmp_path / "notes.txt"), "start_line": 1, "end_line": 1,
        }).to_json()),
    }
    assert history[-len(follow_up):] == follow_up
    assert "你好" not in json.dumps(history, ensure_ascii=False)


@pytest.mark.parametrize("arguments", ['{"path": "notes.txt", "offset": "2"}', '{"path":'])
async def test_responses_invalid_arguments_use_the_shared_tool_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: str,
) -> None:
    (tmp_path / "notes.txt").write_text("content\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    events = function_call_events((("fc_bad", "call_bad", "read_file", (arguments,)),))
    transport = RecordingTransport([ControlledSSE(events), ControlledSSE(reply_events("openai"))])
    async with create_agent(provider_config("openai"), transport=transport) as client:
        received = [event async for event in reply_content(client, "read it")]
    [finished] = [event for event in received if isinstance(event, ToolFinished)]
    assert (finished.result.status, finished.result.error_code) == ("error", "invalid_arguments")
    assert "content" not in finished.result.output
    assert isinstance(received[-1], ReplyCompleted)
    assert finished.call_id == "call_bad"
    [output] = [item for item in responses_input(transport.requests[1]) if item.get("type") == "function_call_output"]
    assert output["call_id"] == "call_bad"
    assert output["output"]["error_code"] == "invalid_arguments"


@pytest.mark.parametrize("tool_call", ["missing_file", "unknown_tool", "invalid_arguments"])
async def test_tool_errors_are_returned_to_the_model_and_the_turn_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_call: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    name, arguments, code = {
        "missing_file": ("read_file", '{"path": "absent.txt"}', "file_not_found"),
        "unknown_tool": ("delete_files", '{"path": "absent.txt"}', "unknown_tool"),
        "invalid_arguments": ("read_file", '{"path": "absent.txt", "offset": "2"}', "invalid_arguments"),
    }[tool_call]
    transport = RecordingTransport([ControlledSSE(tool_use_events((arguments,), name=name)), ControlledSSE(reply_events())])
    async with create_agent(provider_config(), transport=transport) as client:
        received = [event async for event in reply_content(client, "read it")]
    [finished] = [event for event in received if isinstance(event, ToolFinished)]
    assert (finished.result.status, finished.result.error_code) == ("error", code)
    assert received[-1] == ReplyCompleted("end_turn", 11, 5)
    [block] = messages(transport.requests[1])[-2]["content"]
    assert block["is_error"] is True
    assert block["content"]["status"] == "error"
    assert block["content"]["error_code"] == code


async def test_tool_runs_only_after_the_response_completes_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("while streaming\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    events = tool_use_events()
    arguments_done = next(index for index, event in enumerate(events) if event == {"type": "content_block_stop", "index": 2})
    pending = ControlledSSE(events, gate_after=arguments_done)
    pending.release_close.clear()
    transport = RecordingTransport([pending, ControlledSSE(reply_events())])
    received: list[StreamEvent] = []
    async with create_agent(provider_config(), transport=transport) as client:
        async def consume() -> None:
            async for event in reply_content(client, "read it"):
                received.append(event)

        consuming = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(pending.blocked.wait(), timeout=2)
            assert received == [ThinkingDelta("先看文件"), TextDelta("我先读文件。")]
            notes.write_text("while closing\n", encoding="utf-8")
            pending.release.set()
            await asyncio.wait_for(pending.closing.wait(), timeout=2)
            assert received == [ThinkingDelta("先看文件"), TextDelta("我先读文件。")]
            notes.write_text("after cleanup\n", encoding="utf-8")
        finally:
            pending.release.set()
            pending.release_close.set()
        await asyncio.wait_for(consuming, timeout=2)
    [finished] = [event for event in received if isinstance(event, ToolFinished)]
    assert finished.result.output == "1\tafter cleanup"
    assert len(transport.requests) == 2


@pytest.mark.parametrize("ending", ["eof", "output_limit", "invalid_json"])
async def test_unfinished_tool_response_executes_nothing_and_stays_out_of_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str,
) -> None:
    (tmp_path / "notes.txt").write_text("content\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    events = tool_use_events(('{"path": "notes.txt"',) if ending == "invalid_json" else ('{"path": ', '"notes.txt"}'))
    if ending == "eof":
        events = events[:-2]
    elif ending == "output_limit":
        events[-2]["delta"]["stop_reason"] = "max_tokens"
    unfinished = ControlledSSE(events)
    transport = RecordingTransport([unfinished, ControlledSSE(reply_events())])
    received: list[StreamEvent] = []
    async with create_agent(provider_config(), transport=transport) as client:
        with pytest.raises(IncompleteReplyError):
            async for event in reply_content(client, "read it"):
                received.append(event)
        assert received == [ThinkingDelta("先看文件"), TextDelta("我先读文件。")]
        assert len(transport.requests) == 1
        _ = [event async for event in reply_content(client, "follow-up")]
    assert unfinished.closed
    assert messages(transport.requests[1]) == [SESSION_ENVIRONMENT, *turn_input("follow-up")]


@pytest.mark.parametrize("call_id", ["", "duplicate"])
async def test_unpairable_tool_calls_execute_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call_id: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    events = tool_use_events(call_id=call_id)
    if call_id == "duplicate":
        start = next(index for index, event in enumerate(events) if event.get("content_block", {}).get("type") == "tool_use")
        copies = [{**event, "index": 3} for event in events[start:-2]]
        events[-2:-2] = copies
    transport = RecordingTransport([ControlledSSE(events), ControlledSSE(reply_events())])
    async with create_agent(provider_config(), transport=transport) as client:
        received: list[StreamEvent] = []
        with pytest.raises(IncompleteReplyError, match="IDs"):
            async for event in reply_content(client, "read it"):
                received.append(event)
    assert not any(isinstance(event, (ToolStarted, ToolFinished)) for event in received)
    assert len(transport.requests) == 1


class WaitParams(ToolParams):
    path: str


class WaitTool(Tool[WaitParams]):
    name = "read_file"
    description = "Wait until released."
    params_model = WaitParams
    category = "read"

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def execute(self, params: WaitParams) -> ToolResult:
        self.entered.set()
        await self.release.wait()
        return ToolResult("success", "released")


@pytest.mark.parametrize("ending", ["cancel_during_tool", "close_after_start"])
async def test_ended_tool_batch_commits_its_real_results_without_a_summary(ending: str) -> None:
    tool = WaitTool()
    registry = ToolRegistry()
    registry.register(tool)
    transport = RecordingTransport([ControlledSSE(tool_use_events()), ControlledSSE(reply_events())])
    async with Agent(AnthropicAdapter(provider_config(), transport=transport), registry) as client:
        reply = reply_content(client, "read it")
        while not isinstance(await anext(reply), ToolStarted):
            pass
        if ending == "cancel_during_tool":
            pending = asyncio.create_task(anext(reply))
            await asyncio.wait_for(tool.entered.wait(), timeout=2)
            client.cancel()
            finished = await asyncio.wait_for(pending, timeout=2)
            assert isinstance(finished, ToolFinished)
            assert finished.result.status == "cancelled"
            with pytest.raises(asyncio.CancelledError):
                await anext(reply)
        else:
            await reply.aclose()
        assert not tool.release.is_set()
        assert len(transport.requests) == 1
        _ = [event async for event in reply_content(client, "follow-up")]
    status, output = {
        "cancel_during_tool": ("cancelled", "Cancelled by the user before the tool call finished."),
        "close_after_start": ("cancelled", "Cancelled by the user before the tool call finished."),
    }[ending]
    assert messages(transport.requests[1]) == [
        SESSION_ENVIRONMENT, *turn_input("read it"),
        native_tool_use({"path": "notes.txt"}),
        tool_result_message("toolu_read", {"status": status, "output": output}, is_error=True),
        *turn_input("follow-up"),
    ]


async def test_another_tool_step_continues_and_keeps_earlier_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "notes.txt").write_text("content\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    again = tool_use_events(call_id="toolu_again")
    transport = RecordingTransport([
        ControlledSSE(tool_use_events()), ControlledSSE(again),
        ControlledSSE(reply_events()), ControlledSSE(reply_events()),
    ])
    async with create_agent(provider_config(), transport=transport) as client:
        received: list[StreamEvent] = []
        received = [event async for event in reply_content(client, "read it")]
        assert [event.call_id for event in received if isinstance(event, ToolStarted)] == ["toolu_read", "toolu_again"]
        assert isinstance(received[-1], ReplyCompleted)
        _ = [event async for event in reply_content(client, "follow-up")]
    history = messages(transport.requests[3])
    initial = [SESSION_ENVIRONMENT, *turn_input("read it")]
    assert history[:len(initial)] == initial
    remaining = history[len(initial):]
    for call_id in ("toolu_read", "toolu_again"):
        call, result, budget, *remaining = remaining
        assert budget == CONTEXT_BUDGET
        assert call == native_tool_use({"path": "notes.txt"}, call_id=call_id)
        assert result["content"][0]["tool_use_id"] == call_id
    assert remaining == [*native_reply("anthropic"), *turn_input("follow-up")]
