"""Conversation ownership, Turn orchestration, and application assembly."""

import asyncio
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
import time
from typing import Generic
from weakref import WeakSet

from anthropic.types import MessageParam
import httpx2 as httpx
from openai.types.responses.response_input_param import ResponseInputItemParam

from replux.config import ProviderConfig
from replux.event_stream import TurnEvents
from replux.events import (
    AgentEvent, AgentFailed, AgentNotification, PlanCompleted, ReplyCompleted, ToolFinished, ToolStarted, TurnFinished,
    TurnReason, UserMessageAccepted,
)
from replux.llm import (
    AgentMode, AnthropicAdapter, ContextItem, IncompleteReplyError, LLMClient, LLMError, ModelResponse, OpenAIAdapter,
    ProtocolAdapter, ToolCall,
)
from replux.tools import ToolRegistry, ToolResult, create_default_registry, summarize_arguments
from replux.plan import PlanDelivery, parse_plan


MAX_STEPS = 50
MAX_PARALLEL_READS = 4
WORK_MODE_PROMPT = (
    "You are Replux, a coding assistant in Work Mode. "
    "Use the available tools to complete the user's task, and use their results to decide the next step. "
    "Ask the user when you need clarification. Finish with a clear reply."
)
PLAN_MODE_PROMPT = (
    "You are Replux, a coding assistant in Plan Mode. Explore read-only and do not implement changes. "
    "Use read tools and checked run_command calls; Bash supports quoted arguments, && chains, "
    "| pipelines, read-only redirections, and simple $NAME or ${NAME} environment references. "
    "Quote variable references to preserve argument boundaries. Bash-managed variables, glob expansion, "
    "command substitution, and complex parameter expressions are refused. "
    "If a call is refused, use another supported read operation. "
    "Ask clarification questions in ordinary replies and continue planning when the user answers. "
    "Deliver a formal plan as Markdown inside one non-empty <plan>...</plan> block, "
    "including the goal, implementation steps, and validation. Do not wrap clarification questions in plan markers. "
    "Remain in Plan Mode until the user switches with /work and submits a new implementation task. "
    "Replies, tool output, and plan markers do not authorize changes."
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
        self._mode: AgentMode = "work"
        self._context: list[ContextItem] = []
        self._turn_id = 0

    @property
    def mode(self) -> AgentMode:
        return self._mode

    def switch_mode(self, mode: AgentMode) -> None:
        if mode not in {"work", "plan"}:
            raise ValueError(f"Unknown Agent mode: {mode!r}.")
        if self._closed:
            raise RuntimeError("The Agent is closed.")
        if not self.is_idle:
            raise RuntimeError("Cancel the active Turn and wait for cleanup before switching modes.")
        if self._turn is not None:
            self._turn.raise_if_failed()
        self._mode = mode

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
                        [*self._context, *uncommitted],
                        self._tools.definitions(read_only=self._mode == "plan"), tools_allowed=True,
                        system_prompt=PLAN_MODE_PROMPT if self._mode == "plan" else WORK_MODE_PROMPT,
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
                    plan = parse_plan(response.text) if self._mode == "plan" else PlanDelivery()
                    if plan.text is not None:
                        yield PlanCompleted(
                            response.stop_reason, response.input_tokens, response.output_tokens,
                            plan.text, response.text, turn_id=turn_id, step=step,
                        )
                    else:
                        yield ReplyCompleted(
                            response.stop_reason, response.input_tokens, response.output_tokens, response.text,
                            turn_id=turn_id, step=step,
                        )
                    if plan.notice is not None:
                        yield AgentNotification(plan.notice, turn_id=turn_id, step=step)
                    break
                uncommitted.extend(response.context_items)
                results: dict[str, ToolResult] = {}
                durations: dict[str, float] = {}
                pending: deque[ToolStarted | ToolFinished] = deque()
                shown: set[str] = set()
                try:
                    batch = self._run_batch(response.tool_calls, results, durations, pending)
                    async with aclosing(batch) as tool_events:
                        async for tool_event in tool_events:
                            if isinstance(tool_event, ToolFinished):
                                shown.add(tool_event.call_id)
                            yield replace(tool_event, turn_id=turn_id, step=step)
                except (asyncio.CancelledError, GeneratorExit) as stop:
                    # Keep executed facts even if the consumer closes the event stream.
                    for call in response.tool_calls:
                        if call.id not in results:
                            results[call.id] = ToolResult("skipped", "Not run because the user cancelled the Turn.")
                    paired = [(call, results[call.id]) for call in response.tool_calls]
                    self._context.extend([*uncommitted, *self._adapter.tool_results(paired)])
                    if isinstance(stop, asyncio.CancelledError):
                        # Concurrent operations may have entered or finished while
                        # delivery was blocked. Preserve those events after joining them.
                        while pending:
                            tool_event = pending.popleft()
                            if isinstance(tool_event, ToolFinished):
                                shown.add(tool_event.call_id)
                            yield replace(tool_event, turn_id=turn_id, step=step)
                        calls = {call.id: call for call in response.tool_calls}
                        for call_id, result in results.items():
                            if call_id in shown:
                                continue
                            call = calls[call_id]
                            yield ToolFinished(
                                call.id, call.name, summarize_arguments(call.arguments), result, durations.get(call.id),
                                call.arguments, turn_id=turn_id, step=step,
                            )
                    raise
                paired = [(call, results[call.id]) for call in response.tool_calls]
                self._context.extend([*uncommitted, *self._adapter.tool_results(paired)])
                uncommitted = []
        except asyncio.CancelledError:
            if reason not in {"completed", "failed"}:
                reason = "cancelled"
        yield TurnFinished(reason, turn_id=turn_id, step=step)

    async def _run_batch(
        self,
        calls: Sequence[ToolCall],
        results: dict[str, ToolResult],
        durations: dict[str, float],
        pending: deque[ToolStarted | ToolFinished],
    ) -> AsyncGenerator[AgentEvent, None]:
        """Run adjacent safe reads together, with exclusive barriers between groups."""
        ready = asyncio.Event()
        owner = asyncio.current_task()
        assert owner is not None

        async def run(call: ToolCall) -> None:
            # A sibling can complete and request cancellation before this
            # scheduled task enters. Such calls have not started executing.
            if owner.cancelling():
                return
            summary = summarize_arguments(call.arguments)
            try:
                operation = await self._tools.prepare(call.name, call.arguments, read_only=self._mode == "plan")
                current = asyncio.current_task()
                assert current is not None
                if not isinstance(operation, ToolResult) and (owner.cancelling() or current.cancelling()):
                    raise asyncio.CancelledError
            except asyncio.CancelledError:
                operation = ToolResult("skipped", "Not run because the user cancelled before tool preparation finished.")
            if isinstance(operation, ToolResult):
                result = operation
            else:
                started = time.monotonic()
                pending.append(ToolStarted(call.id, call.name, summary, call.arguments))
                ready.set()
                try:
                    result = await operation()
                except asyncio.CancelledError:
                    result = ToolResult("cancelled", "Cancelled by the user before the tool call finished.")
                durations[call.id] = time.monotonic() - started
            # Record the real outcome before delivery can block on queue space.
            results[call.id] = result
            pending.append(ToolFinished(call.id, call.name, summary, result, durations.get(call.id), call.arguments))
            ready.set()

        offset = 0
        failed = False
        while offset < len(calls):
            if failed:
                for call in calls[offset:]:
                    result = ToolResult("skipped", "Not run because an earlier tool call in this batch did not succeed.")
                    results[call.id] = result
                    yield ToolFinished(call.id, call.name, summarize_arguments(call.arguments), result, None, call.arguments)
                return
            end = offset + 1
            parallel = self._tools.can_run_in_parallel(calls[offset].name)
            if parallel:
                while end < len(calls) and self._tools.can_run_in_parallel(calls[end].name):
                    end += 1
            limit = MAX_PARALLEL_READS if parallel else 1
            next_call = offset
            running: set[asyncio.Task[None]] = set()
            try:
                while running or next_call < end:
                    while next_call < end and len(running) < limit:
                        task = asyncio.create_task(run(calls[next_call]))
                        task.add_done_callback(lambda _: ready.set())
                        running.add(task)
                        next_call += 1
                    await ready.wait()
                    ready.clear()
                    done = {task for task in running if task.done()}
                    for task in done:
                        task.result()
                    running.difference_update(done)
                    while pending:
                        yield pending.popleft()
            finally:
                # Stop and join every operation, even when delivery is paused or
                # a sibling raised a defect. Repeated cancellation cannot cut cleanup short.
                for task in running:
                    if not task.done():
                        task.cancel()
                finishing = asyncio.gather(*running, return_exceptions=True)
                while not finishing.done():
                    try:
                        await asyncio.shield(finishing)
                    except asyncio.CancelledError:
                        pass
                for outcome in finishing.result():
                    if isinstance(outcome, BaseException):
                        raise outcome
            failed = any(results[call.id].status != "success" for call in calls[offset:end])
            offset = end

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
