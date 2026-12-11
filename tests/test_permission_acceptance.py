"""Permission decisions across Turns, observed through Agent events and native requests."""

import asyncio
from contextlib import aclosing
import json
from pathlib import Path

import pytest

from replux.cli import create_app
from replux.event_stream import ReplyStream
from replux.events import AgentEvent, PermissionRequested, StepCacheUsage, ToolFinished, ToolStarted, TurnFinished
from replux.llm import LLMClient
from replux.permissions import PermissionResolution
from replux.tui import RepluxApp
from tests.support import ControlledSSE, RecordingTransport, reply_events
from tests.test_config import VALID_YAML
from tests.test_run_command import command_call
from tests.test_tool_batch import ToolRequest, batch_events, read_call, result_pairs
from tests.test_write_file import write_call


def start_permission_app(root: Path, protocol: str, transport: RecordingTransport) -> RepluxApp:
    provider = root / "provider.yaml"
    provider.write_text(
        VALID_YAML.replace("protocol: anthropic", f"protocol: {protocol}") + "classifier_model: permission-reviewer\n",
        encoding="utf-8",
    )
    return create_app(["--config", str(provider), "--permission-mode", "bypassPermissions"], transport=transport)


def tool_response(protocol: str, *calls: ToolRequest) -> ControlledSSE:
    return ControlledSSE(batch_events(protocol, calls))


def text_response(protocol: str, text: str) -> ControlledSSE:
    return ControlledSSE(reply_events(protocol, text=text))


async def complete_turn(agent: LLMClient, prompt: str, **approvals: PermissionResolution) -> list[AgentEvent]:
    events: list[AgentEvent] = []
    async with asyncio.timeout(5), aclosing(agent.stream_reply(prompt)) as stream:
        async for event in stream:
            events.append(event)
            if isinstance(event, PermissionRequested):
                assert event.call_id in approvals, event
                agent.resolve_permission(event.request_id, approvals.pop(event.call_id))
    assert not approvals, f"Missing permission requests: {list(approvals)}"
    assert isinstance(events[-1], TurnFinished) and events[-1].reason == "completed", events[-1]
    return events


async def recover_from_denials(agent: LLMClient, transport: RecordingTransport, protocol: str, root: Path) -> Path:
    outside = root.parent / "outside.txt"
    outside.write_text("Outside the project", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)
    transport.enqueue(
        tool_response(protocol, command_call("format", "mkfs.ext4 scratch.img"), read_call("after_format", "guide.txt")),
        tool_response(
            protocol, read_call("link", "link.txt"), read_call("private", "private.txt"),
            read_call("guide", "guide.txt"), read_call("shared", "../shared/reference.txt"),
            write_call("unreviewed", "report.txt", "unreviewed"),
        ),
        tool_response(
            protocol, write_call("report", "report.txt", "reviewed"),
            command_call("log", "printf 'entry %s\\n' {1..2001}"),
        ),
        text_response(protocol, "Saved the reviewed report and its log."),
    )
    events = await complete_turn(agent, "Inspect the allowed sources and save the report.")
    assert {e.call_id for e in events if isinstance(e, ToolStarted)} == {"guide", "shared", "report", "log"}
    _, after_format, after_reads, after_repair = transport.requests
    assert [(key, r["status"]) for key, r in result_pairs(protocol, after_format)] == [
        ("format", "error"), ("after_format", "skipped"),
    ]
    results = dict(result_pairs(protocol, after_reads))
    for call_id, layer in (("format", "dangerous_command"), ("link", "path_sandbox"), ("private", "rule")):
        assert results[call_id]["error_code"] == "permission_denied"
        assert results[call_id]["details"]["denied_by"] == layer
    assert results["guide"]["output"] == "1\tProject guide"
    assert results["shared"]["output"] == "1\tShared reference"
    assert results["unreviewed"]["status"] == "skipped"
    repaired = dict(result_pairs(protocol, after_repair))
    assert repaired["report"]["status"] == "success" and (root / "report.txt").read_text() == "reviewed"
    assert repaired["log"]["details"]["truncated_by"] == "lines"
    return Path(repaired["log"]["details"]["log_path"])


async def revise_after_concurrent_reads(agent: LLMClient, transport: RecordingTransport, protocol: str, root: Path) -> None:
    (root / "review-draft.txt").write_text("approved changes", encoding="utf-8")
    (root / "review-notes.txt").write_text("review notes", encoding="utf-8")
    transport.enqueue(
        tool_response(
            protocol, read_call("draft", "review-draft.txt"), read_call("draft_again", "review-draft.txt"),
            read_call("notes", "review-notes.txt"), read_call("free", "guide.txt"),
            write_call("revise", "report.txt", "revised"),
            command_call("verify", "cat report.txt"),
        ),
        text_response(protocol, "Revised the report."),
    )
    decisions: list[tuple[str, PermissionResolution]] = [
        ("draft", "allow_session"), ("notes", "allow_once"), ("verify", "allow_once"),
    ]
    pending: PermissionRequested | None = None
    guide_read = False
    prompt = "Review twice, revise the report and check it."
    async with asyncio.timeout(5), aclosing(agent.stream_reply(prompt)) as stream:
        async for event in stream:
            if isinstance(event, PermissionRequested):
                assert pending is None, "Two permission requests are outstanding"
                assert decisions and event.call_id == decisions[0][0], event
                pending = event
            elif isinstance(event, ToolFinished) and event.call_id == "free":
                assert event.result.output == "1\tProject guide"
                guide_read = True
            # An independent read can finish while its siblings wait for the first decision.
            if pending is not None and guide_read:
                _, decision = decisions.pop(0)
                agent.resolve_permission(pending.request_id, decision)
                pending = None
    assert not decisions and isinstance(event, TurnFinished) and event.reason == "completed"
    results = dict(result_pairs(protocol, transport.requests[-1]))
    assert results["draft"]["output"] == results["draft_again"]["output"] == "1\tapproved changes"
    assert results["notes"]["output"] == "1\treview notes"
    assert results["verify"]["output"].endswith("\nrevised")


async def stop_waiting_turn(agent: LLMClient, stream: ReplyStream, *, close_stream: bool) -> None:
    if close_stream:
        await stream.aclose()
        assert [e async for e in stream] == []
    else:
        agent.cancel()
        events = [e async for e in stream]
        [end] = [e for e in events if isinstance(e, TurnFinished)]
        assert events[-1] is end and end.reason == "cancelled"
    assert agent.is_idle


async def interrupt_permission_waits(
    agent: LLMClient, transport: RecordingTransport, protocol: str, root: Path, *, close_hitl: bool,
) -> None:
    agent.switch_permission_mode("strict")
    transport.enqueue(tool_response(
        protocol, write_call("checkpoint", "checkpoint.txt", "kept"), read_call("pending_read", "guide.txt"),
        write_call("after_read", "unapproved.txt", "unapproved"),
    ))
    async with asyncio.timeout(5), aclosing(agent.stream_reply("Save a checkpoint before reading.")) as stream:
        async for event in stream:
            if isinstance(event, PermissionRequested):
                assert event.allowed_decisions == ("allow_once", "deny")
                if event.call_id == "pending_read":
                    break
                assert event.call_id == "checkpoint"
                agent.resolve_permission(event.request_id, "allow_once")
        else:
            pytest.fail("Expected a pending read")
        await stop_waiting_turn(agent, stream, close_stream=close_hitl)
        with pytest.raises(ValueError, match="Unknown|already resolved"):
            agent.resolve_permission(event.request_id, "allow_once")

    agent.switch_permission_mode("auto")
    classifier = ControlledSSE(reply_events(protocol), gate_after=0)
    transport.enqueue(tool_response(
        protocol, read_call("saved", "checkpoint.txt"), command_call("pending_command", "printf receipt > receipt.txt"),
        write_call("after_command", "unapproved.txt", "unapproved"),
    ), classifier)
    async with asyncio.timeout(5), aclosing(agent.stream_reply("Read the checkpoint and print a receipt.")) as stream:
        await classifier.blocked.wait()
        await stop_waiting_turn(agent, stream, close_stream=not close_hitl)
    assert classifier.cancelled.is_set() and classifier.closed
    transport.enqueue(text_response(protocol, "The checkpoint was saved."))
    await complete_turn(agent, "What survived both interruptions?")
    pairs = result_pairs(protocol, transport.requests[-1])
    assert [(call_id, result["status"]) for call_id, result in pairs[-6:]] == [
        ("checkpoint", "success"), ("pending_read", "skipped"), ("after_read", "skipped"),
        ("saved", "success"), ("pending_command", "skipped"), ("after_command", "skipped"),
    ]
    results = dict(pairs)
    assert results["saved"]["output"] == "1\tkept"
    assert results["plan"]["output"].endswith("\nreviewed") and results["verify"]["output"].endswith("\nrevised")
    assert results["receipt"]["details"]["denied_by"] == "user"
    assert not (root / "receipt.txt").exists() and not (root / "unapproved.txt").exists()


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("close_hitl", [False, True], ids=["cancel-hitl-close-classifier", "close-hitl-cancel-classifier"])
async def test_permissions_follow_one_conversation_across_modes(
    permission_project: Path, monkeypatch: pytest.MonkeyPatch, protocol: str, close_hitl: bool,
) -> None:
    root = permission_project
    transport = RecordingTransport([])
    sessions: list[LLMClient] = []

    def open_terminal(agent: LLMClient, *, model: str) -> RepluxApp:
        sessions.append(agent)
        return RepluxApp(agent, model=model)

    # Drive the public event stream of the same Agent that the CLI hands to the terminal.
    with monkeypatch.context() as startup:
        startup.setattr("replux.cli.RepluxApp", open_terminal)
        start_permission_app(root, protocol, transport)
    [agent] = sessions
    async with agent:
        assert agent.permission_mode == "bypassPermissions"
        log = await recover_from_denials(agent, transport, protocol, root)

        read_log = ("read_log", "read_file", (json.dumps({"path": str(log), "limit": 1}),))
        transport.enqueue(
            tool_response(protocol, read_log, write_call("rewrite_log", str(log), "replacement")),
            text_response(protocol, "The first entry is intact."),
        )
        events = await complete_turn(agent, "Read the first log entry and check whether the log can be changed.")
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["read_log"]
        results = dict(result_pairs(protocol, transport.requests[-1]))
        assert results["read_log"]["output"].splitlines()[0] == "1\tentry 1"
        assert results["rewrite_log"]["error_code"] == "permission_denied"
        assert results["rewrite_log"]["details"]["denied_by"] == "path_sandbox"
        assert log.read_text().splitlines()[0] == "entry 1"

        agent.switch_mode("plan")
        agent.switch_permission_mode("default")
        inspect = "cat report.txt"
        transport.enqueue(tool_response(protocol, command_call("plan", inspect)), text_response(protocol, "Reviewed."))
        await complete_turn(agent, "Plan from the saved report.")
        assert dict(result_pairs(protocol, transport.requests[-1]))["plan"]["output"].endswith("\nreviewed")

        agent.switch_mode("work")
        agent.switch_permission_mode("acceptEdits")
        await revise_after_concurrent_reads(agent, transport, protocol, root)

        agent.switch_permission_mode("auto")
        verdict = '{"decision":"allow","reason":"Reading the report is safe."}'
        transport.enqueue(
            tool_response(
                protocol, command_call("inspect", inspect), command_call("receipt", "printf receipt > receipt.txt"),
                write_call("after_receipt", "unapproved.txt", "unapproved"),
            ),
            text_response(protocol, verdict), ControlledSSE([], read_error=TimeoutError()),
            text_response(protocol, "Read the report and skipped the receipt."),
        )
        events = await complete_turn(agent, "Read the revised report and print a receipt.", receipt="deny")
        [prompt] = [e for e in events if isinstance(e, PermissionRequested)]
        assert "timed out" in prompt.reason
        assert [e.step for e in events if isinstance(e, StepCacheUsage)] == [1, 2]
        assert [e.call_id for e in events if isinstance(e, ToolStarted)] == ["inspect"]
        for request in transport.requests[-3:-1]:
            body = json.loads(request.content)
            assert body["model"] == "permission-reviewer" and "tools" not in body
            assert b"approved changes" not in request.content
        summary = transport.requests[-1]
        assert b"Reading the report is safe." not in summary.content
        results = dict(result_pairs(protocol, summary))
        assert results["inspect"]["output"].endswith("\nrevised")
        assert results["receipt"]["details"]["denied_by"] == "user"
        assert results["after_receipt"]["status"] == "skipped"
        assert not (root / "receipt.txt").exists() and not (root / "unapproved.txt").exists()
        await interrupt_permission_waits(agent, transport, protocol, root, close_hitl=close_hitl)
    assert transport.closed and not log.parent.exists()
