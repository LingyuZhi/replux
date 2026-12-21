"""Local model selection and the next provider request."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import pytest
from textual.widgets import TextArea

from replux.agent import create_agent
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, provider_config
from tests.test_permission_acceptance import text_response, tool_response
from tests.test_sessions_ui import memory_response, submit
from tests.test_skills_ui import install
from tests.test_tool_batch import read_call, result_pairs
from tests.tui_support import screen_text, widget_rows


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_switch_keeps_completed_steps_and_drops_model_bound_thinking(protocol: str) -> None:
    config = replace(provider_config(protocol), models=("Next-ID", "Org/My-Model-v2"), thinking_effort="high")
    Path("notes").write_text("Keep this evidence.")
    transport = RecordingTransport([
        tool_response(protocol, read_call("read", "notes")), text_response(protocol, "Read notes."),
        text_response(protocol, "Next reply."), text_response(protocol, "Third reply."),
    ])
    agent = create_agent(config, transport=transport)
    session_id = agent.session.meta.id
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(110, 32)) as pilot:
        await submit(app, pilot, "Read the file.")
        await submit(app, pilot, "/model")
        assert f"✓ {config.model}" in screen_text(app) and "Next-ID" in screen_text(app)
        await pilot.press("down", "escape")
        assert app.model == config.model
        await submit(app, pilot, "/model")
        await pilot.press("down", "enter")
        assert "Reasoning effort" in screen_text(app) and "✓ high" in screen_text(app)
        assert app.model == config.model
        await pilot.press("down", "escape")
        assert app.model == config.model and agent.reasoning_effort == "high"
        await submit(app, pilot, "/model")
        await pilot.press("down", "enter", "enter")
        assert app.model == "Next-ID" and len(transport.requests) == 2
        await submit(app, pilot, "/status")
        assert "Model: Next-ID" in screen_text(app) and "Reasoning effort: high" in screen_text(app)
        await pilot.press("escape")
        await submit(app, pilot, "Continue.")
        await submit(app, pilot, "/model Org/My-Model")
        assert app.model == "Org/My-Model" and "Org/My-Model" in agent.model_choices
        await submit(app, pilot, "Again.")
        assert agent.session.meta.id == session_id and agent.session.meta.model == "Org/My-Model"
        assert [turn.user_input for turn in agent.session.read_turns()] == ["Read the file.", "Continue.", "Again."]
    first, second, third, last = transport.requests
    assert [json.loads(r.content)["model"] for r in transport.requests] == [
        config.model, config.model, "Next-ID", "Org/My-Model",
    ]
    signature = b"tool-signature" if protocol == "anthropic" else b"opaque-offline-data"
    assert signature in second.content and signature not in third.content and signature not in last.content
    assert b"Read the file." in third.content and b"Read notes." in third.content
    assert dict(result_pairs(protocol, third))["read"]["output"].endswith("Keep this evidence.")
    assert b"Next reply." in last.content and first.url == third.url == last.url
    effort_key = "output_config" if protocol == "anthropic" else "reasoning"
    assert json.loads(last.content)[effort_key] == {"effort": "high"}


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
async def test_selecting_effort_on_the_same_model_updates_the_statusline_and_next_request(protocol: str) -> None:
    config = replace(provider_config(protocol), context_window=256_000)
    transport = RecordingTransport([
        text_response(protocol, "First reply."), text_response(protocol, "More detail."),
        text_response(protocol, "Default effort."),
    ])
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(80, 26)) as pilot:
        await submit(app, pilot, "Start.")
        await submit(app, pilot, "/model")
        await pilot.press("enter")
        assert "✓ auto" in screen_text(app) and config.model in screen_text(app)
        await pilot.press("down", "down", "down", "enter")
        assert f"{config.model} · high · ~/workspace" in widget_rows(app, "#statusline")[0]
        assert len(transport.requests) == 1
        await submit(app, pilot, "/status")
        assert "Reasoning effort: high" in screen_text(app)
        await pilot.press("escape")
        await submit(app, pilot, "Elaborate.")
        await submit(app, pilot, f"/model {config.model} auto")
        assert f"{config.model} · auto · ~/workspace" in widget_rows(app, "#statusline")[0]
        await submit(app, pilot, "Continue.")
    first, second, third = transport.requests
    key = "output_config" if protocol == "anthropic" else "reasoning"
    assert key not in json.loads(first.content) and key not in json.loads(third.content)
    assert json.loads(second.content)[key] == {"effort": "high"}
    assert b"First reply." in second.content and b"More detail." in third.content


async def test_model_changes_wait_for_idle_and_respect_session_skills() -> None:
    install(Path(".replux/skills/coach.md"), "name: coach\ndescription: Coach.\nscope: session\nmodel: fast")
    stream = ControlledSSE(gate_after=0)
    transport = RecordingTransport([
        stream, text_response("anthropic", "Still coaching."), text_response("anthropic", "Done."),
    ])
    config = provider_config()
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test(size=(100, 30)) as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/coach"
        await pilot.press("enter")
        try:
            await asyncio.wait_for(stream.blocked.wait(), 3)
            prompt.text = "/model other high"
            await pilot.press("enter")
            assert prompt.text == "/model other high" and app.model == config.model
            assert agent.reasoning_effort == "auto"
            with pytest.raises(RuntimeError, match="active Turn"):
                agent.switch_model("other")
        finally:
            stream.release.set()
        await asyncio.wait_for(app.workers.wait_for_complete(), 3)
        await pilot.press("enter")
        assert app.model == "other" and not prompt.text
        assert "fast · high ·" in widget_rows(app, "#statusline")[0]
        await submit(app, pilot, "Continue coaching.")
        await submit(app, pilot, "/skill off coach")
        assert "other · high ·" in widget_rows(app, "#statusline")[0]
        await submit(app, pilot, "Continue without coaching.")
    assert [json.loads(r.content)["model"] for r in transport.requests] == ["fast", "fast", "other"]
    assert all(json.loads(r.content)["output_config"] == {"effort": "high"} for r in transport.requests[1:])


async def test_model_selection_survives_new_and_resumed_sessions_only_in_this_run() -> None:
    config = replace(provider_config(), models=("example/Plus",))
    transport = RecordingTransport(ControlledSSE())
    agent = create_agent(config, transport=transport)
    original = agent.session.meta.id
    app = RepluxApp(agent, model=config.model)
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", TextArea)
        prompt.text = "/model ex"
        await pilot.press("tab")
        assert prompt.text == "/model example/Plus" and app.model == config.model
        await pilot.press("space", "x", "tab")
        assert prompt.text == "/model example/Plus xhigh" and agent.reasoning_effort == "auto"
        await pilot.press("enter")
        await submit(app, pilot, "/new")
        assert agent.session.meta.id != original and agent.session.meta.model == "example/Plus"
        await submit(app, pilot, "/session")
        await pilot.press("end", "enter")
        assert agent.session.meta.id == original and app.model == "example/Plus"
        assert "example/Plus · xhigh ·" in widget_rows(app, "#statusline")[0]
    async with create_agent(config, transport=transport) as restarted:
        assert restarted.base_model == config.model and restarted.reasoning_effort == "auto"
        assert not transport.requests


@pytest.mark.parametrize("memory_model", [None, "notes-model"])
async def test_memory_extraction_follows_the_selection_unless_configured(memory_model: str | None) -> None:
    config = replace(provider_config(), memory_model=memory_model)
    transport = RecordingTransport([text_response("anthropic", "Recorded."), memory_response()])
    agent = create_agent(config, transport=transport)
    app = RepluxApp(agent, model=config.model)
    async with app.run_test() as pilot:
        await submit(app, pilot, "Remember this.")
        await submit(app, pilot, "/model selected")
        await agent.extract_memories()
    assert [json.loads(r.content)["model"] for r in transport.requests] == [config.model, memory_model or "selected"]
