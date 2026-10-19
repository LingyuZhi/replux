"""Conversation ownership, Turn orchestration, and application assembly."""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
import time
from typing import Generic, Literal
from weakref import WeakSet

from anthropic.types import MessageParam
import httpx2 as httpx
from openai.types.responses.response_input_param import ResponseInputItemParam

from replux.config import ProviderConfig
from replux.event_stream import TurnEvents
from replux.events import (
    AgentEvent, AgentFailed, ReplyCompleted, ToolFinished, ToolStarted, TurnFinished,
    TurnReason, UserMessageAccepted,
)
from replux.llm import (
    AnthropicAdapter, ContextItem, IncompleteReplyError, LLMClient, LLMError, ModelResponse, OpenAIAdapter,
    ProtocolAdapter, ToolCall,
)
from replux.tools import ToolRegistry, ToolResult, create_default_registry, summarize_arguments


MAX_STEPS = 50
WORK_MODE_PROMPT = (
    "You are Replux, a coding assistant in Work Mode. "
    "Use the available tools to complete the user's task, and use their results to decide the next step. "
    "Ask the user when you need clarification. Finish with a clear reply."
)


class Agent(LLMClient, Generic[ContextItem]):
    """Own one Conversation Context, its mode, and its active Turn.

    Each Turn runs in its own task, for up to 50 model requests including its final text response.
    """

    def __init__(self, adapter: ProtocolAdapter[ContextItem], tools: ToolRegistry) -> None:
        self._adapter = adapter
        self._tools = tools
        self._turn: TurnEvents | None = None
        self._streams: WeakSet[TurnEvents] = WeakSet()
        self._closed = False
        self._closing: asyncio.Task[None] | None = None
        self._mode: Literal["work"] = "work"
        self._context: list[ContextItem] = []
        self._turn_id = 0

    @property
    def mode(self) -> Literal["work"]:
        return self._mode

    @property
    def is_idle(self) -> bool:
        return not self._closed and (self._turn is None or self._turn.done)

    def stream_reply(self, user_input: str) -> TurnEvents:
        if self._closed:
            raise RuntimeError("The Agent is closed.")
        if not self.is_idle:
            raise RuntimeError("A reply is already in progress.")
        if self._turn is not None:
            self._turn.raise_if_failed()
        self._turn_id += 1
        self._turn = TurnEvents(self._reply_events(user_input, self._turn_id))
        self._streams.add(self._turn)
        return self._turn

    def cancel(self) -> None:
        if self._turn is not None:
            self._turn.cancel()

    async def wait_idle(self) -> None:
        if self._turn is not None:
            await self._turn.wait()

    async def _reply_events(self, user_input: str, turn_id: int) -> AsyncGenerator[AgentEvent, None]:
        step = 0
        reason: TurnReason = "step_limit"
        try:
            yield UserMessageAccepted(user_input, turn_id=turn_id)
            uncommitted = [self._adapter.user_message(user_input)]
            for step in range(1, MAX_STEPS + 1):
                response: ModelResponse[ContextItem] | None = None
                try:
                    request = self._adapter.stream_response(
                        [*self._context, *uncommitted], self._tools.definitions(), tools_allowed=True,
                        system_prompt=WORK_MODE_PROMPT,
                    )
                    async with aclosing(request) as events:
                        async for event in events:
                            assert response is None
                            if isinstance(event, ModelResponse):
                                response = event
                            else:
                                yield replace(event, turn_id=turn_id, step=step)
                    assert response is not None
                    ids = [call.id for call in response.tool_calls]
                    if not all(ids) or len(set(ids)) != len(ids):
                        raise IncompleteReplyError("Reply incomplete: tool calls have missing or duplicate IDs.")
                except LLMError as error:
                    reason = "failed"
                    yield AgentFailed(error, turn_id=turn_id, step=step)
                    break
                if not response.tool_calls:
                    # Commit only the complete native response, before publishing it.
                    self._context.extend([*uncommitted, *response.context_items])
                    reason = "completed"
                    yield ReplyCompleted(
                        response.stop_reason, response.input_tokens, response.output_tokens, response.text,
                        turn_id=turn_id, step=step,
                    )
                    break
                uncommitted.extend(response.context_items)
                results: list[tuple[ToolCall, ToolResult]] = []
                durations: dict[str, float] = {}
                shown = 0
                try:
                    batch = self._run_batch(response.tool_calls, results, durations)
                    async with aclosing(batch) as tool_events:
                        async for tool_event in tool_events:
                            if isinstance(tool_event, ToolFinished):
                                shown += 1
                            yield replace(tool_event, turn_id=turn_id, step=step)
                except (asyncio.CancelledError, GeneratorExit) as stop:
                    # Keep executed facts even if the consumer closes the event stream.
                    for call in response.tool_calls[len(results):]:
                        results.append((call, ToolResult("skipped", "Not run because the user cancelled the Turn.")))
                    self._context.extend([*uncommitted, *self._adapter.tool_results(results)])
                    if isinstance(stop, asyncio.CancelledError):
                        for call, result in results[shown:]:
                            yield ToolFinished(
                                call.id, call.name, summarize_arguments(call.arguments), result, durations.get(call.id),
                                call.arguments, turn_id=turn_id, step=step,
                            )
                    raise
                self._context.extend([*uncommitted, *self._adapter.tool_results(results)])
                uncommitted = []
        except asyncio.CancelledError:
            if reason not in {"completed", "failed"}:
                reason = "cancelled"
        yield TurnFinished(reason, turn_id=turn_id, step=step)

    async def _run_batch(
        self,
        calls: Sequence[ToolCall],
        results: list[tuple[ToolCall, ToolResult]],
        durations: dict[str, float],
    ) -> AsyncGenerator[AgentEvent, None]:
        """Run calls in order, appending each result; stop after the first unsuccessful one."""
        for call in calls:
            summary = summarize_arguments(call.arguments)
            if results and results[-1][1].status != "success":
                result = ToolResult("skipped", "Not run because an earlier tool call in this batch did not succeed.")
                results.append((call, result))
                yield ToolFinished(call.id, call.name, summary, result, None, call.arguments)
                continue
            operation = self._tools.prepare(call.name, call.arguments)
            if isinstance(operation, ToolResult):
                results.append((call, operation))
                yield ToolFinished(call.id, call.name, summary, operation, None, call.arguments)
                continue
            entered = asyncio.Event()

            async def run() -> ToolResult:
                entered.set()
                assert not isinstance(operation, ToolResult)
                return await operation()

            started = time.monotonic()
            running = asyncio.create_task(run())
            try:
                await entered.wait()
                yield ToolStarted(call.id, call.name, summary, call.arguments)
                result = await asyncio.shield(running)
            except (asyncio.CancelledError, GeneratorExit):
                # The start event is only visible after execute entered. Closing a
                # paused stream must still stop and join that real operation.
                if not running.done():
                    running.cancel()
                while not running.done():
                    try:
                        await asyncio.shield(running)
                    except asyncio.CancelledError:
                        pass
                if entered.is_set():
                    durations[call.id] = time.monotonic() - started
                result = (
                    ToolResult("cancelled", "Cancelled by the user before the tool call finished.")
                    if running.cancelled() else running.result()
                )
                results.append((call, result))
                raise
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                # The tool returned its real result after cancellation was requested.
                durations[call.id] = time.monotonic() - started
                results.append((call, result))
                raise asyncio.CancelledError
            results.append((call, result))
            yield ToolFinished(call.id, call.name, summary, result, time.monotonic() - started, call.arguments)

    async def aclose(self) -> None:
        self._closed = True
        self.cancel()
        if self._closing is None:
            self._closing = asyncio.create_task(self._close_resources(), name="agent-close")
        cancelled = False
        while not self._closing.done():
            try:
                await asyncio.wait({self._closing})
            except asyncio.CancelledError:
                cancelled = True
        self._closing.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _close_resources(self) -> None:
        try:
            for stream in tuple(self._streams):
                await stream.aclose()
        finally:
            try:
                await self._adapter.aclose()
            finally:
                if self._tools.session is not None:
                    self._tools.session.cleanup()


def create_agent(
    config: ProviderConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    bash: str | None = None,
    ripgrep: str | None = None,
) -> Agent[MessageParam] | Agent[ResponseInputItemParam]:
    """Assemble an Agent; relative tool paths start at the current (startup) directory."""
    registry = create_default_registry(Path.cwd(), bash=bash, ripgrep=ripgrep)
    if config.protocol == "anthropic":
        return Agent(AnthropicAdapter(config, transport=transport), registry)
    if config.protocol == "openai":
        return Agent(OpenAIAdapter(config, transport=transport), registry)
    raise ValueError("Unsupported protocol; expected anthropic or openai.")
