"""Structured questions through the Agent and native model requests."""

import asyncio
from contextlib import aclosing
import json
from pathlib import Path

import pytest

from replux.agent import create_agent
from replux.events import PermissionRequested, ToolFinished, ToolStarted, TurnFinished, UserInputRequested
from replux.llm import AgentMode
from replux.permissions import PermissionMode
from replux.tools import create_default_registry
from replux.tools.request_user_input import Answer
from tests.support import RecordingTransport, provider_config, request_messages
from tests.test_mcp_tool_calls import call, native_calls
from tests.test_permission_acceptance import complete_turn, text_response, tool_response
from tests.test_tool_batch import result_pairs
from tests.test_write_file import write_call


FORMAT = {
    "question": "Which format?",
    "options": [
        {"label": "Markdown", "description": "Easy to review."},
        {"label": "JSON", "description": "Easy to parse."},
    ],
}


async def test_direct_execution_without_a_turn_cannot_wait_for_a_user() -> None:
    registry = create_default_registry(Path.cwd())
    async with asyncio.timeout(1):
        with pytest.raises(RuntimeError, match="requires a Turn"):
            await registry.execute("request_user_input", json.dumps({"questions": [FORMAT]}))


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("duplicate", [False, True])
async def test_interactive_batch_rejects_every_call_before_any_execution(protocol: str, duplicate: bool) -> None:
    first = (call("first", "request_user_input", questions=[FORMAT]) if duplicate
             else write_call("first", "result", "premature"))
    transport = RecordingTransport([
        tool_response(protocol, first, call("ask", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "I will reconsider."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode="bypassPermissions") as agent:
        events = await complete_turn(agent, "Choose a format.")
    assert not Path("result").exists()
    assert not any(isinstance(event, ToolStarted) for event in events)
    assert all(event.duration_seconds is None for event in events if isinstance(event, ToolFinished))
    assert events[-1] == TurnFinished("completed", turn_id=1, step=2)
    _, retry = transport.requests
    pairs = result_pairs(protocol, retry)
    assert [key for key, _ in pairs] == ["first", "ask"]
    for _, result in pairs:
        assert result["error_code"] == "exclusive_tool_batch"
        assert "request_user_input" in result["output"] and "alone" in result["output"]


@pytest.mark.parametrize("questions", [
    [], [FORMAT] * 4, [{"question": "Which format?", "options": []}],
    [{**FORMAT, "question": "  "}],
    [{"question": "Which format?", "options": [{"label": "JSON", "description": ""}]}],
])
async def test_invalid_questions_never_start_an_interaction(questions: list[object]) -> None:
    transport = RecordingTransport([
        tool_response("anthropic", call("bad", "request_user_input", questions=questions)),
        text_response("anthropic", "Which format?"),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode="strict") as agent:
        events = await complete_turn(agent, "Pick a format.")
    assert not any(isinstance(event, ToolStarted) for event in events)
    [(_, result)] = result_pairs("anthropic", transport.requests[1])
    assert result["error_code"] == "invalid_arguments" and "questions" in result["output"]


@pytest.mark.parametrize("mode", ["strict", "bypassPermissions"])
async def test_explicit_deny_rejects_questions_before_showing_a_panel(mode: PermissionMode) -> None:
    rules = Path("permissions.yaml")
    rules.write_text("deny: [request_user_input]\n")
    transport = RecordingTransport([
        tool_response("anthropic", call("ask", "request_user_input", questions=[FORMAT])),
        text_response("anthropic", "Which format?"),
    ])
    async with create_agent(provider_config(), transport=transport, permission_mode=mode, project_path=rules) as agent:
        agent.switch_mode("plan")
        async with asyncio.timeout(5), aclosing(agent.stream_reply("Pick a format.")) as stream:
            async for event in stream:
                assert not isinstance(event, (PermissionRequested, ToolStarted))
    [(key, result)] = result_pairs("anthropic", transport.requests[1])
    assert key == "ask" and result["details"]["denied_by"] == "rule"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize(("mode", "permission"), [("plan", "strict"), ("work", "bypassPermissions")])
async def test_answer_continues_the_same_turn_with_a_native_tool_result(
    protocol: str, mode: AgentMode, permission: PermissionMode,
) -> None:
    transport = RecordingTransport([
        tool_response(protocol, call("format", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "I will use JSON."),
    ])
    async with create_agent(provider_config(protocol), transport=transport, permission_mode=permission) as agent:
        agent.switch_mode(mode)
        async with asyncio.timeout(5), aclosing(agent.stream_reply("Pick a format.")) as stream:
            accepted = await anext(stream)
            async for event in stream:
                assert not isinstance(event, PermissionRequested)
                if isinstance(event, UserInputRequested):
                    assert event.call_id == "format" and event.step == 1
                    assert event.turn_id == accepted.turn_id
                    assert len(transport.requests) == 1 and not agent.is_idle
                    event.request.submit([Answer("JSON", "Include a version.")])
                    break
            else:
                pytest.fail("No questions presented.")
            completed = [event async for event in stream]
    assert completed[-1] == TurnFinished("completed", turn_id=accepted.turn_id, step=2)
    initial, retry = transport.requests
    assert "request_user_input" in request_messages(protocol, initial)[-2]["content"]
    assert native_calls(json.loads(retry.content)) == [("format", "request_user_input", {"questions": [FORMAT]})]
    [(key, result)] = result_pairs(protocol, retry)
    assert key == "format" and result["status"] == "success"
    assert result["details"]["data"]["answers"] == [
        {"question": "Which format?", "answer": "JSON", "note": "Include a version."},
    ]


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_closing_the_consumer_stops_the_wait_and_preserves_the_cancelled_call(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "A new Turn."),
    ])
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        async with asyncio.timeout(5), aclosing(agent.stream_reply("Choose.")) as stream:
            async for event in stream:
                if isinstance(event, UserInputRequested):
                    break
            else:
                pytest.fail("No questions presented.")
        assert agent.is_idle and len(transport.requests) == 1
        [turn] = agent.session.read_turns()
        assert turn.reason == "cancelled" and turn.committed
        assert turn.steps[0].results["ask"].duration_seconds is not None
        await complete_turn(agent, "New task.")
        [(key, result)] = result_pairs(protocol, transport.requests[1])
        assert key == "ask" and result["status"] == "cancelled"


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_long_free_text_uses_the_tool_result_budget_and_keeps_the_full_answer(protocol: str) -> None:
    transport = RecordingTransport([
        tool_response(protocol, call("ask", "request_user_input", questions=[FORMAT])),
        text_response(protocol, "Recorded."),
    ])
    answer = "Custom format " + "a" * 30_000
    async with create_agent(provider_config(protocol), transport=transport) as agent:
        async with asyncio.timeout(5):
            async for event in agent.stream_reply("Pick a format."):
                if isinstance(event, UserInputRequested):
                    event.request.submit([Answer(answer)])
        [(_, preview)] = result_pairs(protocol, transport.requests[1])
        assert answer.encode() not in transport.requests[1].content
        assert answer in Path(preview["details"]["result_path"]).read_text()
        [turn] = agent.session.read_turns()
        assert answer in turn.steps[0].results["ask"].result.to_json()
