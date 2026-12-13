"""Conversation ownership, Turn orchestration, and application assembly."""

import asyncio
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
from pathlib import Path
import secrets
import time
from typing import Generic, TYPE_CHECKING
from weakref import WeakSet

from anthropic.types import MessageParam
import httpx2 as httpx
from openai.types.responses.response_input_param import ResponseInputItemParam

from replux.compaction import compaction_boundary, extract_summary, summary_prompt
from replux.config import MCPServerConfig, ProviderConfig, load_permissions_config
from replux.context_budget import ContextBudget, message_tokens
from replux.environment import session_environment
from replux.event_stream import TurnEvents
from replux.events import (
    AgentEvent, AgentFailed, AgentNotification, CompactionFinished, CompactionStarted, CompactionUsage,
    MCPWaitChanged, PermissionRequested, PlanCompleted, ReplyCompleted, StepCacheUsage, ToolFinished, ToolStarted,
    TurnFinished, TurnReason, UserMessageAccepted,
)
from replux.llm import (
    AgentMode, AnthropicAdapter, ContextItem, LLMClient, LLMError, ModelResponse, OpenAIAdapter,
    ProtocolAdapter, ToolCall,
)
from replux.permissions import (
    DEFAULT_PERMISSION_MODE, PERMISSION_RESOLUTIONS, STRICT_PERMISSION_RESOLUTIONS, PathSandbox, PermissionChecker,
    PermissionDecision, PermissionMode, PermissionResolution, RuleEngine, validate_permission_mode,
    validate_permission_resolution,
)
from replux.permissions.classifier import AutoClassifier
from replux.tool_budget import budget_tool_results, result_index_entries
from replux.tools import PreparedToolCall, ToolRegistry, ToolResult, create_default_registry, summarize_arguments
from replux.plan import PlanDelivery, parse_plan
from replux.prompt import APIPayload, assembleAPIPayload, mode_reminder

if TYPE_CHECKING:
    from replux.mcp_client import MCPManager, MCPServerStatus


MAX_STEPS = 60
MAX_PARALLEL_READS = 4


@dataclass(frozen=True)
class _PendingPermission:
    future: asyncio.Future[PermissionResolution]
    allowed_decisions: tuple[PermissionResolution, ...]


@dataclass(frozen=True)
class _PinnedMessages(Generic[ContextItem]):
    """Native messages to restore if their Step leaves the retained suffix."""

    step: int
    items: list[ContextItem]
    user_input: str | None = None


class Agent(LLMClient, Generic[ContextItem]):
    """Own one Conversation Context, its mode, and its active Turn or compaction.

    Each Turn runs in its own task, for up to 60 model requests including its final text response.
    """

    def __init__(
        self,
        adapter: ProtocolAdapter[ContextItem],
        tools: ToolRegistry,
        *,
        permission_mode: PermissionMode = DEFAULT_PERMISSION_MODE,
        permissions: PermissionChecker | None = None,
        mcp_servers: dict[str, MCPServerConfig] | None = None,
    ) -> None:
        self._adapter = adapter
        self._tools = tools
        self._active_stream: TurnEvents | None = None
        self._streams: WeakSet[TurnEvents] = WeakSet()
        self._closed = False
        self._closing: asyncio.Task[None] | None = None
        self._mode: AgentMode = "work"
        self._permission_mode: PermissionMode = validate_permission_mode(permission_mode)
        root = tools.root if tools.root is not None else Path.cwd()
        self._mcp: MCPManager | None = None
        if mcp_servers:
            from replux.mcp_client import MCPManager

            self._mcp = MCPManager(mcp_servers, root, tools)
        self._permissions = (
            permissions
            if permissions is not None
            else PermissionChecker(PathSandbox(root, session=tools.session))
        )
        self._context: list[ContextItem] = [adapter.user_message(session_environment(root))]
        self._step_starts: list[int] = []
        self._committed_steps = 0
        self._latest_request: _PinnedMessages[ContextItem] | None = None
        self._latest_plan: _PinnedMessages[ContextItem] | None = None
        self._retained_step_count = 0
        self._compact_focus: str | None = None
        self._active_budget: ContextBudget | None = None
        self._turn_id = 0
        self._hitl_lock = asyncio.Lock()
        self._pending_permissions: dict[str, _PendingPermission] = {}
        self._rules_version = 0

    def _require_idle(self, busy_message: str) -> None:
        if self._closed:
            raise RuntimeError("The Agent is closed.")
        if not self.is_idle:
            raise RuntimeError(busy_message)
        if self._active_stream is not None:
            self._active_stream.raise_if_failed()

    @property
    def mode(self) -> AgentMode:
        return self._mode

    def switch_mode(self, mode: AgentMode) -> None:
        if mode not in {"work", "plan"}:
            raise ValueError(f"Unknown Agent mode: {mode!r}.")
        self._require_idle("Cancel the active Turn and wait for cleanup before switching modes.")
        if self._mode == "work" and mode == "plan":
            # The previous Plan stays in history but is no longer pinned for implementation.
            self._latest_plan = None
        self._mode = mode

    @property
    def permission_mode(self) -> PermissionMode:
        return self._permission_mode

    def switch_permission_mode(self, mode: PermissionMode) -> None:
        validated = validate_permission_mode(mode)
        self._require_idle("Cancel the active Turn and wait for cleanup before switching permission modes.")
        self._permission_mode = validated

    def resolve_permission(self, request_id: str, decision: PermissionResolution) -> None:
        if self._closed:
            raise RuntimeError("The Agent is closed.")
        validated = validate_permission_resolution(decision)
        pending = self._pending_permissions.get(request_id)
        if pending is None or pending.future.done():
            raise ValueError(f"Unknown or already resolved permission request: {request_id!r}.")
        if validated not in pending.allowed_decisions:
            raise ValueError(f"Decision {validated!r} is not allowed for permission request {request_id!r}.")
        self._pending_permissions.pop(request_id, None)
        pending.future.set_result(validated)

    def _cancel_pending_permissions(self) -> None:
        pending = list(self._pending_permissions.values())
        self._pending_permissions.clear()
        for item in pending:
            if not item.future.done():
                item.future.cancel()

    @property
    def is_idle(self) -> bool:
        return not self._closed and (self._active_stream is None or self._active_stream.done)

    @property
    def mcp_servers(self) -> dict[str, "MCPServerStatus"]:
        return self._mcp.statuses(read_only=self._mode == "plan") if self._mcp is not None else {}

    def start(self) -> None:
        self._require_idle("A reply is already in progress.")
        if self._mcp is not None:
            self._mcp.start()

    async def wait_for_mcp(self) -> None:
        if self._mcp is not None:
            await self._mcp.wait_discovery()

    def stream_reply(self, user_input: str) -> TurnEvents:
        self.start()
        self._turn_id += 1
        final_events: deque[AgentEvent] = deque()
        events = self._reply_events(user_input, self._turn_id, final_events)
        self._active_stream = TurnEvents(events, final_events=final_events)
        self._streams.add(self._active_stream)
        return self._active_stream

    def compact(self, focus: str = "") -> TurnEvents:
        self._require_idle("Wait for the active Turn to finish before compacting.")
        self._compact_focus = focus
        return self._start_compaction()

    def _start_compaction(self) -> TurnEvents:
        final_events: deque[AgentEvent] = deque()
        self._active_stream = TurnEvents(self._compact_events(final_events), final_events=final_events)
        self._streams.add(self._active_stream)
        return self._active_stream

    def queue_compaction(self, focus: str = "") -> bool:
        if self._active_stream is None or self._active_stream.done or self._active_stream.cancel_requested:
            return False
        if self._compact_focus is not None:
            return False
        self._compact_focus = focus
        return True

    def _recent_steps(self, window: int) -> deque[list[ContextItem]]:
        remaining = min(window // 5, 20_000)
        recent: deque[list[ContextItem]] = deque()
        end = len(self._context)
        for start in reversed(self._step_starts):
            step = self._adapter.after_prefix_change(self._context[start:end])
            remaining -= sum(message_tokens(item) for item in step)
            if remaining < 0 and recent:
                return recent
            recent.appendleft(step)
            end = start
        # An early manual request can fit the entire history in the retention target.
        return deque([recent[-1]])

    def _compaction_budget(
        self, history: Sequence[ContextItem], pending: list[list[ContextItem]] | None,
    ) -> ContextBudget:
        # An idle comparison estimates the start of a new Turn. Between Steps,
        # the next request already has its Mode Reminder and user input.
        if pending is None:
            return self._step_input((), "", history=history)[1]
        return self._step_input([item for step in pending for item in step], None, history=history)[1]

    def _apply_summary(
        self, response: ModelResponse[ContextItem], recent: deque[list[ContextItem]], before: ContextBudget,
        pending: list[list[ContextItem]] | None, request: _PinnedMessages[ContextItem] | None,
    ) -> CompactionFinished:
        if response.tool_calls:
            return CompactionFinished("failed", "The summary contained a tool call.")
        summary = extract_summary(response.text, current_request=request.user_input if request else None)
        if summary is None:
            return CompactionFinished("failed", "Expected a complete nine-section summary.")
        boundary = compaction_boundary(self._tools.session.result_index)
        candidate = [self._context[0], self._adapter.user_message(summary), self._adapter.user_message(boundary)]
        if self._latest_plan is not None and self._latest_plan.step <= self._committed_steps - len(recent):
            candidate.extend(self._latest_plan.items)
        if request is not None:
            candidate.extend(request.items)
        starts = []
        for step in recent:
            starts.append(len(candidate))
            candidate.extend(step)
        replay = None if pending is None else [self._adapter.after_prefix_change(step) for step in pending]
        after = self._compaction_budget(candidate, replay)
        if after.input_tokens >= before.input_tokens:
            return CompactionFinished("failed", "The summary did not shorten the context.")
        self._context = candidate
        self._step_starts = starts
        self._retained_step_count = len(starts)
        if pending is not None and replay is not None:
            pending[:] = replay
        self._adapter.reset_replay()
        return CompactionFinished("completed", before_tokens=before.input_tokens, after_tokens=after.input_tokens)

    async def _compact_events(
        self, final_events: deque[AgentEvent], pending: list[list[ContextItem]] | None = None, *,
        turn_id: int | None = None, step: int | None = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        focus = self._compact_focus
        assert focus is not None
        result = CompactionFinished("cancelled")
        try:
            if len(self._step_starts) <= max(1, self._retained_step_count):
                result = CompactionFinished("skipped", "No older Steps to compact.")
            else:
                yield CompactionStarted(turn_id=turn_id, step=step)
                usage, result = await self._summarize(focus, pending)
                if usage is not None:
                    yield replace(usage, turn_id=turn_id, step=step)
        except (asyncio.CancelledError, GeneratorExit):
            # Delivery of Started or Usage was blocked. Report the outcome
            # already committed, or cancellation if no summary ran.
            final_events.append(replace(result, turn_id=turn_id, step=step))
            return
        finally:
            self._compact_focus = None
        if pending is None:
            final_events.append(result)
        else:
            yield replace(result, turn_id=turn_id, step=step)
            if result.reason == "cancelled":
                raise asyncio.CancelledError

    async def _summarize(
        self, focus: str, pending: list[list[ContextItem]] | None,
    ) -> tuple[CompactionUsage | None, CompactionFinished]:
        usage: CompactionUsage | None = None
        try:
            await self.wait_for_mcp()
            # Compare fresh estimates on both sides of the prefix change.
            self._active_budget = self._compaction_budget(self._context, pending)
            recent = self._recent_steps(self._active_budget.context_window)
            cut = self._step_starts[-len(recent)]
            request = self._latest_request
            if request is not None and request.step > self._committed_steps - len(recent):
                request = None
            prompt = summary_prompt(focus, resume_request=request is not None)
            payload = assembleAPIPayload(
                self._mode, self._tools, self._context[:cut], [self._adapter.user_message(prompt)],
            )
            usage = CompactionUsage()
            response: ModelResponse[ContextItem] | None = None
            async with aclosing(self._adapter.stream_response(**payload, purpose="summary")) as stream:
                async for event in stream:
                    if isinstance(event, CompactionUsage):
                        usage = event
                    elif isinstance(event, ModelResponse):
                        response = event
            assert response is not None
            result = self._apply_summary(response, recent, self._active_budget, pending, request)
        except LLMError as error:
            result = CompactionFinished("failed", str(error))
        except asyncio.CancelledError:
            result = CompactionFinished("cancelled")
        finally:
            self._active_budget = None
        return usage, result

    def cancel(self) -> None:
        if self._active_stream is not None:
            self._active_stream.cancel()
        self._cancel_pending_permissions()

    def _request_messages(self, user_input: str) -> list[ContextItem]:
        return [self._adapter.user_message(mode_reminder(self._mode)), self._adapter.user_message(user_input)]

    def _step_input(
        self, pending: Sequence[ContextItem], user_input: str | None, *, history: Sequence[ContextItem] | None = None,
    ) -> tuple[APIPayload[ContextItem], ContextBudget]:
        payload = assembleAPIPayload(self._mode, self._tools, self._context if history is None else history, pending)
        context = payload["context"]
        feedback_at = len(context)
        if user_input is not None:
            context.extend(self._request_messages(user_input))
        budget = self._adapter.context_budget(
            payload["system_prompt"], context, payload["tools"], calibrate=history is None,
        )
        context.insert(feedback_at, self._adapter.user_message(budget.feedback))
        return payload, budget

    def context_budget(self, draft: str = "") -> ContextBudget:
        if self._active_budget is not None:
            return self._active_budget
        return self._step_input((), draft)[1]

    async def wait_idle(self) -> None:
        stream = self._active_stream
        if stream is not None:
            await stream.wait()
            if stream.follow_up is not None:
                await stream.follow_up.wait()

    async def _reply_events(
        self, user_input: str, turn_id: int, final_events: deque[AgentEvent],
    ) -> AsyncGenerator[AgentEvent, None]:
        step = 0
        reason: TurnReason = "step_limit"
        pending_usage: StepCacheUsage | None = None
        classifier = AutoClassifier(user_input, self._adapter.classifier_text)
        try:
            yield UserMessageAccepted(user_input, turn_id=turn_id)
            if self._mcp is not None:
                waiting = self._mcp.discovering
                if waiting:
                    self._active_budget = self.context_budget(user_input)
                    yield MCPWaitChanged(True, turn_id=turn_id)
                await self.wait_for_mcp()
                if waiting:
                    yield MCPWaitChanged(False, turn_id=turn_id)
            pending_steps: list[list[ContextItem]] = []
            pending_entries: list[dict[str, object]] = []
            committed = False

            def commit_steps() -> None:
                nonlocal committed
                self._tools.session.append_results(pending_entries)
                pending_entries.clear()
                if not committed:
                    self._latest_request = _PinnedMessages(
                        self._committed_steps + 1, self._request_messages(user_input), user_input,
                    )
                    committed = True
                self._committed_steps += len(pending_steps)
                for items in pending_steps:
                    self._step_starts.append(len(self._context))
                    self._context.extend(items)
                pending_steps.clear()

            for step in range(1, MAX_STEPS + 1):
                response: ModelResponse[ContextItem] | None = None
                try:
                    uncommitted = [item for items in pending_steps for item in items]
                    payload, self._active_budget = self._step_input(uncommitted, user_input if step == 1 else None)
                    current = payload["context"][len(self._context) + len(uncommitted):]
                    pending_steps.append(current)
                    request = self._adapter.stream_response(**payload)
                    pending_usage = StepCacheUsage(None, turn_id=turn_id, step=step)
                    async with aclosing(request) as events:
                        async for event in events:
                            assert response is None
                            if isinstance(event, ModelResponse):
                                response = event
                            elif isinstance(event, StepCacheUsage):
                                pending_usage = replace(event, turn_id=turn_id, step=step)
                            else:
                                yield replace(event, turn_id=turn_id, step=step)
                    assert response is not None
                except LLMError as error:
                    reason = "failed"
                    try:
                        if pending_usage is not None:
                            yield pending_usage
                    finally:
                        pending_usage = None
                        final_events.append(AgentFailed(error, turn_id=turn_id, step=step))
                    break
                current.extend(response.context_items)
                if not response.tool_calls:
                    # Commit only the complete native response, before publishing it.
                    commit_steps()
                    reason = "completed"
                    plan = parse_plan(response.text) if self._mode == "plan" else PlanDelivery()
                    if plan.text is not None:
                        self._latest_plan = _PinnedMessages(
                            self._committed_steps, self._adapter.after_prefix_change(list(response.context_items)),
                        )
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
                usage, pending_usage = pending_usage, None
                yield usage
                results: dict[str, ToolResult] = {}
                durations: dict[str, float] = {}
                pending: deque[PermissionRequested | ToolStarted | ToolFinished] = deque()
                shown: set[str] = set()
                stop: asyncio.CancelledError | GeneratorExit | None = None
                try:
                    offered = tuple(tool.name for tool in payload["tools"])
                    batch = self._run_batch(response.tool_calls, offered, results, durations, pending, classifier)
                    async with aclosing(batch) as tool_events:
                        async for tool_event in tool_events:
                            if isinstance(tool_event, ToolFinished):
                                shown.add(tool_event.call_id)
                            yield replace(tool_event, turn_id=turn_id, step=step)
                except (asyncio.CancelledError, GeneratorExit) as interruption:
                    stop = interruption
                    for call in response.tool_calls:
                        if call.id not in results:
                            results[call.id] = ToolResult("skipped", "Not run because the user cancelled the Turn.")

                paired = [(call, results[call.id]) for call in response.tool_calls]
                selected = budget_tool_results(
                    self._adapter, self._context, paired, self._tools.session, self._active_budget.context_window,
                )
                current.extend(self._adapter.tool_results(selected))
                pending_entries.extend(result_index_entries(selected, turn_id=turn_id, step=step))
                # Only calls that entered execution have durations, even after cancellation.
                # Keep earlier rejections pending until the Turn executes a tool or ends normally.
                if committed or durations or (stop is None and step == MAX_STEPS):
                    commit_steps()
                    if any(result.has_images for _, result in paired):
                        self._adapter.trim_images(self._context)
                if stop is not None:
                    if isinstance(stop, asyncio.CancelledError):
                        # Concurrent operations may have entered or finished while
                        # delivery was blocked. Preserve those events after joining them.
                        while pending:
                            tool_event = pending.popleft()
                            if isinstance(tool_event, PermissionRequested):
                                continue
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
                    raise stop
                if self._compact_focus is not None and step < MAX_STEPS:
                    async with aclosing(self._compact_events(
                        final_events, pending_steps, turn_id=turn_id, step=step,
                    )) as compaction:
                        async for progress in compaction:
                            yield progress
        except asyncio.CancelledError:
            if reason not in {"completed", "failed"}:
                reason = "cancelled"
        finally:
            self._active_budget = None
            if pending_usage is not None:
                final_events.append(pending_usage)
        if self._compact_focus is not None:
            turn = self._active_stream
            assert turn is not None
            if reason in {"cancelled", "failed"} or turn.cancel_requested:
                self._compact_focus = None
                final_events.append(CompactionFinished("cancelled", turn_id=turn_id, step=step))
            else:
                turn.follow_up = self._start_compaction()
        final_events.append(TurnFinished(reason, turn_id=turn_id, step=step))

    @staticmethod
    def _permission_denied(denied_by: str, message: str, reason: str) -> ToolResult:
        return ToolResult(
            "error",
            f"Permission denied ({denied_by}): {message}",
            "permission_denied",
            {"denied_by": denied_by, "reason": reason},
        )

    def _is_turn_cancelling(self, owner: asyncio.Task[object]) -> bool:
        current = asyncio.current_task()
        return (
            owner.cancelling() > 0
            or (current is not None and current.cancelling() > 0)
            or (self._active_stream is not None and self._active_stream.cancel_requested)
        )

    async def _check_permission(
        self, prepared: PreparedToolCall, owner: asyncio.Task[object], classifier: AutoClassifier,
    ) -> PermissionDecision:
        decision = await self._permissions.check(
            prepared.name,
            prepared.params,
            category=prepared.category,
            mode=self._permission_mode,
            classifier=classifier,
        )
        if self._is_turn_cancelling(owner):
            raise asyncio.CancelledError
        return decision

    async def _await_permission(
        self,
        call: ToolCall,
        prepared: PreparedToolCall,
        summary: str,
        decision: PermissionDecision,
        rules_version: int,
        pending: deque[PermissionRequested | ToolStarted | ToolFinished],
        ready: asyncio.Event,
        owner: asyncio.Task[object],
        classifier: AutoClassifier,
    ) -> ToolResult | None:
        async with self._hitl_lock:
            if self._is_turn_cancelling(owner):
                raise asyncio.CancelledError
            if self._rules_version != rules_version:
                decision = await self._check_permission(prepared, owner, classifier)
                if decision.effect == "allow":
                    return None
                if decision.effect == "deny":
                    return self._permission_denied(decision.layer, decision.reason, decision.reason)
            allowed_decisions = (
                STRICT_PERMISSION_RESOLUTIONS
                if self._permission_mode == "strict" or decision.suggested_rule is None
                else PERMISSION_RESOLUTIONS
            )
            request_id = f"perm_{secrets.token_hex(8)}"
            future: asyncio.Future[PermissionResolution] = asyncio.get_running_loop().create_future()
            self._pending_permissions[request_id] = _PendingPermission(future, allowed_decisions)
            pending.append(
                PermissionRequested(
                    request_id=request_id,
                    call_id=call.id,
                    tool_name=prepared.name,
                    arguments=call.arguments,
                    summary=summary,
                    reason=decision.reason,
                    suggested_rule=decision.suggested_rule,
                    allowed_decisions=allowed_decisions,
                    mcp_selection=prepared.mcp_selection,
                )
            )
            ready.set()
            try:
                resolution = await future
            finally:
                self._pending_permissions.pop(request_id, None)
            if self._is_turn_cancelling(owner):
                raise asyncio.CancelledError
            if resolution == "deny":
                return self._permission_denied(
                    "user",
                    f"User denied execution of {prepared.name}.",
                    "User denied the permission request.",
                )
            if resolution == "allow_once":
                return None
            assert decision.suggested_rule is not None
            if resolution == "allow_session":
                self._permissions.allow_session(decision.suggested_rule)
                self._rules_version += 1
                return None
            if resolution == "allow_always":
                await self._permissions.allow_always(decision.suggested_rule)
                self._rules_version += 1
                if self._is_turn_cancelling(owner):
                    raise asyncio.CancelledError
                return None
            raise ValueError(f"Unsupported permission decision: {resolution!r}.")

    async def _run_batch(
        self,
        calls: Sequence[ToolCall],
        offered: tuple[str, ...],
        results: dict[str, ToolResult],
        durations: dict[str, float],
        pending: deque[PermissionRequested | ToolStarted | ToolFinished],
        classifier: AutoClassifier,
    ) -> AsyncGenerator[AgentEvent, None]:
        """Run adjacent safe reads together, with exclusive barriers between groups."""
        ready = asyncio.Event()
        owner = asyncio.current_task()
        assert owner is not None

        async def run(call: ToolCall) -> None:
            # A sibling can complete and request cancellation before this
            # scheduled task enters. Such calls have not started executing.
            if self._is_turn_cancelling(owner):
                return
            summary = summarize_arguments(call.arguments)
            awaiting_permission = False
            try:
                prepared = await self._tools.prepare(
                    call.name, call.arguments, read_only=self._mode == "plan", offered=offered,
                )
                if not isinstance(prepared, ToolResult) and self._is_turn_cancelling(owner):
                    raise asyncio.CancelledError
                if not isinstance(prepared, ToolResult):
                    awaiting_permission = True
                    rules_version = self._rules_version
                    decision = await self._check_permission(prepared, owner, classifier)
                    if decision.effect == "deny":
                        prepared = self._permission_denied(decision.layer, decision.reason, decision.reason)
                    elif decision.effect == "ask":
                        denied = await self._await_permission(
                            call, prepared, summary, decision, rules_version, pending, ready, owner, classifier,
                        )
                        if denied is not None:
                            prepared = denied
                    elif decision.effect != "allow":
                        raise RuntimeError(f"Unsupported permission decision effect: {decision.effect!r}.")
            except asyncio.CancelledError:
                reason = (
                    "Not run because the user cancelled while waiting for permission."
                    if awaiting_permission
                    else "Not run because the user cancelled before tool preparation finished."
                )
                prepared = ToolResult("skipped", reason)
            if isinstance(prepared, ToolResult):
                result = prepared
            else:
                started = time.monotonic()
                pending.append(ToolStarted(call.id, call.name, summary, call.arguments))
                ready.set()
                try:
                    result = await prepared.execute()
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
                if self._mcp is not None:
                    await self._mcp.aclose()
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
    permission_mode: PermissionMode | None = None,
    allowed_paths: Sequence[Path | str] = (),
    user_path: Path | None = None,
    project_path: Path | None = None,
    local_path: Path | None = None,
) -> Agent[MessageParam] | Agent[ResponseInputItemParam]:
    """Assemble an Agent; relative tool paths start at the current (startup) directory."""
    if isinstance(allowed_paths, (str, bytes, Path)):
        raise TypeError("allowed_paths must be a sequence of paths, not a single string or Path.")
    root = Path.cwd()
    permissions_config = load_permissions_config(
        root,
        user_path=user_path,
        project_path=project_path,
        local_path=local_path,
    )
    resolved_mode = (
        validate_permission_mode(permission_mode)
        if permission_mode is not None
        else permissions_config.default_mode
        if permissions_config.default_mode is not None
        else DEFAULT_PERMISSION_MODE
    )
    registry = create_default_registry(root, bash=bash, ripgrep=ripgrep)
    sandbox = PathSandbox(
        root,
        allowed_paths=(*permissions_config.allowed_paths, *allowed_paths),
        session=registry.session,
    )
    rules = RuleEngine.from_config(root, permissions_config, local_path=local_path)
    checker = PermissionChecker(sandbox, rules)
    if config.protocol == "anthropic":
        return Agent(
            AnthropicAdapter(config, transport=transport),
            registry,
            mcp_servers=config.mcp_servers,
            permission_mode=resolved_mode,
            permissions=checker,
        )
    if config.protocol == "openai":
        return Agent(
            OpenAIAdapter(config, transport=transport),
            registry,
            mcp_servers=config.mcp_servers,
            permission_mode=resolved_mode,
            permissions=checker,
        )
    raise ValueError("Unsupported protocol; expected anthropic or openai.")
