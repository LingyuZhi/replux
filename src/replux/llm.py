"""Provider-independent reply events and streaming protocol adapters."""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable, Mapping, Sequence
from contextlib import aclosing
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property
import json
from pathlib import Path
from types import TracebackType
from typing import Any, Generic, Literal, Self, TYPE_CHECKING, TypeVar, cast

from anthropic import APIConnectionError, APIError, APITimeoutError, AsyncAnthropic, DefaultAsyncHttpxClient, NOT_GIVEN, omit
from anthropic.types import ContentBlock, MessageParam, RedactedThinkingBlock, ThinkingBlock, ToolParam
from anthropic.types.tool_result_block_param import Content as ResultContent
import httpx2 as httpx
import openai
from openai.types.responses import FunctionToolParam, Response
from openai.types.responses.response_function_call_output_item_list_param import ResponseFunctionCallOutputItemListParam
from openai.types.responses.response_input_param import ResponseInputItemParam
from pydantic import TypeAdapter, ValidationError

from replux.config import DEFAULT_ANTHROPIC_MAX_OUTPUT_TOKENS, ProviderConfig, ReasoningEffort, ThinkingEffort
from replux.context_budget import ContextBudget, RequestInput
from replux.event_stream import ReplyStream
from replux.events import (
    AgentEvent, PlanCompleted, PlanDelta, ReplyCompleted as ReplyCompleted, RequestUsage, StepCacheUsage, TextDelta as TextDelta,
    ThinkingDelta as ThinkingDelta,
    ToolFinished as ToolFinished, ToolStarted as ToolStarted,
)
from replux.permissions import PermissionMode, PermissionResolution
from replux.tasks import TaskManager
from replux.tools import ToolDefinition, ToolResult
from replux.tools.request_plan_approval import RequestPlanApprovalTool
from replux.tracing import AgentTrace, ModelRequest, RequestPurpose, TracePurpose

if TYPE_CHECKING:
    from replux.mcp_client import MCPServerStatus
    from replux.memories import ExtractionResult
    from replux.sessions import SavedTurn, Session
    from replux.skills import ActivateSkill, Skill, SkillCatalog, SkillEntry


StreamEvent = AgentEvent
ContextItem = TypeVar("ContextItem")
AgentMode = Literal["work", "plan"]
CLASSIFIER_MAX_OUTPUT_TOKENS = 128


@dataclass(frozen=True)
class ToolCall:
    """One Tool Call from a model response, with its raw JSON arguments."""

    id: str
    name: str
    arguments: str


_PARTIAL_ARGUMENTS = TypeAdapter(dict[str, object])


@dataclass
class _ToolArguments:
    """Accumulate one native call. Only complete characters enter the draft."""

    call_id: str = ""
    name: str = ""
    pieces: list[str] = field(default_factory=list)
    draft: str = ""

    def append(self, piece: str) -> PlanDelta | None:
        self.pieces.append(piece)
        if self.name != RequestPlanApprovalTool.name:
            return None
        try:
            arguments = _PARTIAL_ARGUMENTS.validate_json(
                "".join(self.pieces), experimental_allow_partial="trailing-strings",
            )
        except ValidationError:
            # Leave malformed arguments to the normal protocol and tool validation.
            return None
        plan = arguments.get("plan")
        if not isinstance(plan, str) or not plan.strip() or not plan.startswith(self.draft):
            return None
        text = plan[len(self.draft):]
        self.draft = plan
        return PlanDelta(self.call_id, text) if text else None


@dataclass(frozen=True)
class ModelResponse(Generic[ContextItem]):
    """One complete model response, kept in native form for replay."""

    request_context: list[ContextItem]
    context_items: tuple[ContextItem, ...]
    stop_reason: str
    input_tokens: int | None
    output_tokens: int | None
    tool_calls: tuple[ToolCall, ...] = ()
    text: str = ""

    def __post_init__(self) -> None:
        ids = [call.id for call in self.tool_calls]
        if not all(ids) or len(set(ids)) != len(ids):
            raise IncompleteReplyError("Reply incomplete: tool calls have missing or duplicate IDs.")


_SUMMARY_REQUESTS = ("summary", "memory")
ResponseEvent = TextDelta | PlanDelta | ThinkingDelta | StepCacheUsage | RequestUsage | ModelResponse[ContextItem]


class LLMError(RuntimeError):
    """A known request failure, including an incomplete reply."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AuthenticationError(LLMError):
    """The service rejected the credentials."""


class RateLimitError(LLMError):
    """The service rate limit was reached; retry_after is informational only."""

    def __init__(
        self, message: str, *, status_code: int | None = None, retry_after: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class NetworkError(LLMError):
    """The connection failed or a network operation timed out."""


class InputTooLongError(LLMError):
    """The service explicitly rejected the input for exceeding its context window."""


class IncompleteReplyError(LLMError):
    """The stream ended without a supported, complete reply."""


def _request_error(
    error: APIError | openai.APIError | httpx.HTTPError, *, thinking: bool = False,
) -> LLMError:
    status_code: int | None = getattr(error, "status_code", None)
    if isinstance(error, (APITimeoutError, openai.APITimeoutError, httpx.TimeoutException)):
        return NetworkError("Network request timed out. Check your connection or try again later.", status_code=status_code)
    if isinstance(error, (APIConnectionError, openai.APIConnectionError, httpx.RequestError)):
        return NetworkError("Network connection failed. Check your connection or try again later.", status_code=status_code)
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else None
    code = details.get("code") or details.get("type") if isinstance(details, dict) else None
    response = getattr(error, "response", None)
    return _response_error(
        status_code=status_code, code=code if isinstance(code, str) else None,
        server_message=details.get("message") if isinstance(details, dict) else None,
        retry_after=response.headers.get("retry-after") if response is not None else None,
        thinking=thinking,
    )


def _response_error(
    *, status_code: int | None, code: str | None = None, server_message: str | None = None,
    retry_after: str | None = None, thinking: bool = False,
) -> LLMError:
    # Interpret known codes, but never display server bodies or invent HTTP status.
    if status_code == 401 or code in {"authentication_error", "invalid_api_key"}:
        return AuthenticationError("Authentication failed. Check api_key.", status_code=status_code)
    if status_code == 429 or code in {"rate_limit_error", "rate_limit_exceeded"}:
        return RateLimitError("Rate limit reached. Try again later.", status_code=status_code, retry_after=retry_after)
    if status_code in {200, 400} and (
        code == "context_length_exceeded"
        or (
            code == "invalid_request_error" and isinstance(server_message, str)
            and server_message.lower().startswith(("prompt is too long", "context too long"))
        )
    ):
        return InputTooLongError(
            "The input exceeds the model's context window. Send a shorter request or use /compact.",
            status_code=status_code,
        )
    if status_code == 400:
        message = (
            "The model rejected the request. Check the thinking configuration and other request parameters." if thinking
            else "The model rejected the request. Check the request parameters or conversation context length."
        )
        return LLMError(message, status_code=status_code)
    return LLMError("Model request failed. Check your connection settings or the service status.", status_code=status_code)


def _raise_if_cancelled() -> None:
    # A transport can finish an awaited read after cancellation was requested.
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


class _ResponseStream(httpx.AsyncByteStream):
    """Keep actual response cleanup alive when the SDK closes implicitly."""

    def __init__(self, stream: httpx.AsyncByteStream) -> None:
        self._stream = stream

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._stream.__aiter__()

    async def aclose(self) -> None:
        closing = asyncio.create_task(self._stream.aclose())
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            # Cancellation must not release the client while the response is open.
            while not closing.done():
                try:
                    await asyncio.shield(closing)
                except asyncio.CancelledError:
                    pass
            closing.result()
            raise


async def _protect_response_cleanup(response: httpx.Response) -> None:
    # HTTPX marks a response closed before awaiting the underlying stream. Guard
    # that stream so a later SDK close cannot skip unfinished network cleanup.
    assert isinstance(response.stream, httpx.AsyncByteStream)
    response.stream = _ResponseStream(response.stream)


class LLMClient(ABC):
    startup_warnings: tuple[str, ...] = ()
    skills: "SkillCatalog" = {}
    session: "Session"
    model_choices: tuple[str, ...] = ()

    @property
    def reasoning_effort(self) -> ReasoningEffort:
        return "auto"

    @property
    def base_model(self) -> str | None:
        return None

    def switch_model(self, model: str, effort: ReasoningEffort | None = None) -> None:
        """Select a base model and optionally change reasoning effort for this run."""
        raise NotImplementedError

    def switch_session(self, session_id: str | None = None) -> list["SavedTurn"]:
        """Start a new Conversation or resume one in the startup directory."""
        raise NotImplementedError

    async def extract_memories(self) -> "ExtractionResult":
        """Update long-term notes from the active session's new exchanges."""
        raise NotImplementedError

    def start_memory_updates(self, on_update: Callable[[str], None]) -> None:
        """Start automatic extraction for the application and report any failure."""

    @property
    def active_skills(self) -> Mapping[str, "ActivateSkill"]:
        """Skills currently active in this open Conversation."""
        return {}

    def skill_model(self, default: str, skill: "Skill | None" = None) -> str:
        """Apply active model choices and an optional new Skill to the base model."""
        return default

    def resolve_skill(self, name: str) -> "SkillEntry | None":
        """Re-read the owning Skill definition from disk before invoking it."""
        entries = self.skills.get(name.casefold())
        return entries[0] if entries else None

    def reload_skills(self) -> tuple[str, ...]:
        """Rescan Skill definitions from disk while idle and return diagnostics."""
        raise NotImplementedError

    def deactivate_skill(self, name: str) -> bool:
        """Stop retaining one active cross-Turn Skill while idle."""
        return False

    def start(self, *, on_skills_changed: Callable[[tuple[str, ...]], None] | None = None) -> None:
        """Start any background discovery once the event loop is running."""

    async def wait_for_mcp(self) -> None:
        """Wait until the discovered tool catalog is available for requests and previews."""

    @property
    def mcp_servers(self) -> dict[str, "MCPServerStatus"]:
        """Current server status and discovered names, without credentials."""
        return {}

    def reconnect_mcp(self, name: str) -> None:
        """Start discovery again for one configured server while idle."""
        raise ValueError(f"Unknown MCP server: {name}")

    @property
    @abstractmethod
    def mode(self) -> AgentMode:
        """The application-controlled mode, retained across Turns."""

    @property
    def pending_plan(self) -> PlanCompleted | None:
        """The current Plan available for review, independent of pinned history."""
        return None

    def approve_plan(self, plan: PlanCompleted, *, new_session: bool) -> str:
        """Enter Work Mode and return the task for the approved implementation Turn."""
        raise NotImplementedError

    @abstractmethod
    def switch_mode(self, mode: AgentMode) -> None:
        """Switch only when idle, without starting a Turn or discarding context."""

    @property
    @abstractmethod
    def permission_mode(self) -> PermissionMode:
        """The application-controlled permission mode, orthogonal to Work/Plan Mode."""

    @abstractmethod
    def switch_permission_mode(self, mode: PermissionMode) -> None:
        """Switch permission mode only when idle, without starting a Turn or discarding context."""

    @abstractmethod
    def resolve_permission(self, request_id: str, decision: PermissionResolution) -> None:
        """Resolve one pending PermissionRequested event with an allowed decision."""

    @property
    @abstractmethod
    def is_idle(self) -> bool:
        """Whether another Turn may start; cleanup counts as active work."""

    @abstractmethod
    def stream_reply(self, user_input: str | None = None, *, skill: "ActivateSkill | None" = None) -> ReplyStream:
        """Yield located Turn events, reporting known failures before a failed terminal event.

        Omit user_input to handle pending task notifications. Close an abandoned stream to join cleanup.
        """

    @abstractmethod
    def compact(self, focus: str = "") -> ReplyStream:
        """Summarize older committed Steps while idle, without starting a Turn."""

    @abstractmethod
    def queue_compaction(self, focus: str = "") -> bool:
        """Queue one request on the active Turn. Its stream delivers the result.

        Return False if no Turn can accept it or a compaction is already pending.
        """

    @abstractmethod
    def context_budget(self, draft: str = "") -> ContextBudget:
        """The active Step's budget, or the next request's estimate including an idle draft."""

    @cached_property
    def tasks(self) -> TaskManager:
        return TaskManager(self.cancel)

    def cancel_task(self, task_id: str) -> None:
        self.tasks.cancel_task(task_id)

    @abstractmethod
    def cancel(self) -> None:
        """Request cancellation without waiting for event consumption."""

    @abstractmethod
    async def wait_idle(self) -> None:
        """Wait until the active Turn has stopped and committed its results."""

    @abstractmethod
    async def aclose(self) -> None:
        """Cancel the active Turn, wait for cleanup, and release session resources."""

    async def __aenter__(self) -> Self:
        self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()


class ProtocolAdapter(ABC, Generic[ContextItem]):
    """Make single model requests in one protocol's native context format."""

    _config: ProviderConfig
    _last_input: RequestInput | None = None
    trace: AgentTrace | None = None

    def _trace_request(self, config: ProviderConfig, purpose: RequestPurpose, recovery: bool) -> ModelRequest:
        label: TracePurpose = ("retry" if purpose == "decision" else "recovery") if recovery else purpose
        request = ModelRequest(config.model, label, config.protocol)
        if self.trace is not None:
            self.trace.requests.append(request)
        return request

    @property
    def protocol(self) -> str:
        return self._config.protocol

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def model_choices(self) -> tuple[str, ...]:
        return self._config.model_choices

    @property
    def reasoning_effort(self) -> ReasoningEffort:
        return self._config.thinking_effort or "auto"

    def with_effort(self, effort: ReasoningEffort) -> Self:
        """Changing effort alone preserves the model's replay and token estimates."""
        adapter = copy(self)
        adapter._config = replace(self._config, thinking_effort=None if effort == "auto" else effort)
        return adapter

    def for_model(self, model: str) -> Self:
        """Share the provider client, keeping replay and token estimates local to this model."""
        adapter = copy(self)
        adapter._config = replace(self._config, model=model)
        adapter.reset_replay()
        return adapter

    @abstractmethod
    def _definitions(self, tools: Sequence[ToolDefinition]) -> Sequence[Mapping[str, object]]:
        """Render the native definitions used by the request and its estimate."""

    def _replay(self, context: list[ContextItem], tools: Sequence[ToolDefinition]) -> list[ContextItem]:
        return context

    @abstractmethod
    def after_prefix_change(self, context: list[ContextItem]) -> list[ContextItem]:
        """Return the native items that remain valid after replacing earlier messages."""

    def reset_replay(self) -> None:
        """Release the previous request when the Agent commits a new prefix."""
        self._last_input = None

    @property
    def image_input(self) -> bool:
        return self._config.image_input

    @property
    def context_window(self) -> int:
        return self._config.context_window

    @abstractmethod
    def _image_outputs(self, context: list[ContextItem]) -> Iterable[list[Any]]:
        """Yield native Tool Result content lists eligible for image removal."""

    def trim_images(self, context: list[ContextItem], *, history: list[ContextItem] | None = None) -> None:
        """When estimating a new batch, count earlier images without changing history."""
        images = [
            (blocks, part) for blocks in self._image_outputs(context)
            for part in blocks if part["type"] in ("image", "input_image")
        ]
        prior = 0
        if history is not None:
            prior = sum(
                part["type"] in ("image", "input_image")
                for blocks in self._image_outputs(history) for part in blocks
            )
        if prior + len(images) <= 8:
            return
        for blocks, part in images[:-4]:
            blocks.remove(part)
        if history is None:
            self._last_input = None

    def _request_input(
        self, system_prompt: str, context: list[ContextItem], tools: Sequence[ToolDefinition],
    ) -> RequestInput:
        return RequestInput(self._config.model, system_prompt, self._definitions(tools), self._replay(context, tools))

    def context_budget(
        self, system_prompt: str, context: list[ContextItem], tools: Sequence[ToolDefinition], *, calibrate: bool = True,
    ) -> ContextBudget:
        current = self._request_input(system_prompt, context, tools)
        tokens = current.estimate(self._last_input if calibrate else None)
        return ContextBudget.including_feedback(tokens, self._config.context_window)

    def _reserved_output_tokens(self) -> int:
        # Summaries and memory extraction reserve the same headroom as Auto-Compact.
        limit = self._config.context_window // 5
        thinking = self._config.thinking
        if thinking is not None and thinking["type"] == "enabled":
            limit += thinking["budget_tokens"]
        return min(limit, self._config.max_output_tokens or DEFAULT_ANTHROPIC_MAX_OUTPUT_TOKENS)

    def summary_fits(
        self, system_prompt: str, context: list[ContextItem], tools: Sequence[ToolDefinition],
    ) -> bool:
        # The summary replaces the new budget feedback with its own instructions.
        tokens = self._request_input(system_prompt, context, tools).estimate(None)
        return tokens + self._reserved_output_tokens() <= self._config.context_window

    def memory_message_budget(self, instructions: str) -> int:
        """Tokens available for one JSON message after native framing and output."""
        config = self._request_config("memory")
        fixed = RequestInput(config.model, instructions, (), [self.user_message("")])
        assert config.max_output_tokens is not None
        return config.context_window - config.max_output_tokens - fixed.estimate(None)

    @abstractmethod
    def user_message(self, user_input: str) -> ContextItem:
        """Return the native context item for one user input."""

    @abstractmethod
    def task_notification(self, context: str) -> ContextItem:
        """Insert a separate application event between decisions."""

    def stream_response(
        self, context: list[ContextItem], tools: Sequence[ToolDefinition], *, tools_allowed: bool,
        system_prompt: str | None = None, purpose: Literal["decision", "summary"] = "decision",
        recovery: bool = False,
    ) -> AsyncGenerator[ResponseEvent[ContextItem], None]:
        """Yield deltas and cumulative cache reads, then ModelResponse after the stream is complete and closed.

        Summaries reuse decision settings and leave replay state unchanged.
        """
        return self._stream_response(
            context, tools, tools_allowed=tools_allowed, system_prompt=system_prompt, purpose=purpose, recovery=recovery,
        )

    async def isolated_text(
        self, purpose: Literal["classifier", "memory"], instructions: str, user_message: str, *,
        on_usage: Callable[[str, RequestUsage], None] | None = None,
    ) -> str:
        """Return completed text without tools or changes to decision replay state."""
        request = self._stream_response(
            [self.user_message(user_message)], (), tools_allowed=False, system_prompt=instructions, purpose=purpose,
        )
        usage = RequestUsage()
        try:
            async with aclosing(request) as stream:
                async for event in stream:
                    if isinstance(event, RequestUsage):
                        usage = event
                    elif isinstance(event, ModelResponse):
                        if event.tool_calls or event.stop_reason == "refusal":
                            if purpose == "classifier":
                                raise IncompleteReplyError("The classifier did not return a text decision.")
                            raise IncompleteReplyError("The memory request did not return a text response.")
                        return event.text
        finally:
            if on_usage is not None:
                on_usage(self._request_config(purpose).model, usage)
        raise IncompleteReplyError(f"The {purpose} request did not finish.")

    def _request_config(self, purpose: RequestPurpose) -> ProviderConfig:
        if purpose in _SUMMARY_REQUESTS:
            model = self._config.memory_model if purpose == "memory" else self.model
            return replace(self._config, model=model or self.model, max_output_tokens=self._reserved_output_tokens())
        if purpose == "decision":
            return self._config
        return replace(
            self._config, model=self._config.classifier_model or self._config.model,
            max_output_tokens=CLASSIFIER_MAX_OUTPUT_TOKENS, thinking=None, thinking_effort=None,
        )

    @abstractmethod
    def _stream_response(
        self, context: list[ContextItem], tools: Sequence[ToolDefinition], *, tools_allowed: bool,
        system_prompt: str | None, purpose: RequestPurpose, recovery: bool = False,
    ) -> AsyncGenerator[ResponseEvent[ContextItem], None]:
        """Stream one provider response using the request's generation settings."""

    @abstractmethod
    def tool_results(self, results: Sequence[tuple[ToolCall, ToolResult]]) -> list[ContextItem]:
        """Return native context items that pair each Tool Result with its Tool Call."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release the adapter's network resources."""


class AnthropicAdapter(ProtocolAdapter[MessageParam]):
    def __init__(
        self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._config = config
        self._previous_tools: tuple[ToolDefinition, ...] | None = None
        self._thinking_from = 0
        self._sdk = AsyncAnthropic(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds if config.timeout_seconds is not None else NOT_GIVEN,
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(
                transport=transport, event_hooks={"response": [_protect_response_cleanup]},
            ),
        )

    @property
    def _signed_prefix(self) -> bool:
        # These models bind thinking signatures to the preceding tools and messages.
        return self.model.startswith((
            "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
            "claude-fable-5-1", "claude-fable-5-2", "claude-mythos-5-1", "claude-mythos-5-2",
        ))

    def user_message(self, user_input: str) -> MessageParam:
        return {"role": "user", "content": user_input}

    def task_notification(self, context: str) -> MessageParam:
        # Anthropic uses the user role for application context, including Mode Reminders.
        return {"role": "user", "content": context}

    def _definitions(self, tools: Sequence[ToolDefinition]) -> list[ToolParam]:
        return [
            {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema} for tool in tools
        ]

    def _thinking_start(self, context: list[MessageParam], tools: Sequence[ToolDefinition]) -> int:
        if self._previous_tools is not None and self._previous_tools != tuple(tools):
            return len(context)
        return self._thinking_from

    def _replay(self, context: list[MessageParam], tools: Sequence[ToolDefinition]) -> list[MessageParam]:
        # Keep the native history intact. Never reinsert old thinking when switching back.
        thinking_from = self._thinking_start(context, tools)
        if not thinking_from:
            return context
        return self.after_prefix_change(context[:thinking_from]) + context[thinking_from:]

    def after_prefix_change(self, context: list[MessageParam]) -> list[MessageParam]:
        messages: list[MessageParam] = []
        for message in context:
            content = message["content"]
            if message["role"] != "assistant" or isinstance(content, str):
                messages.append(message)
                continue
            blocks = [
                block for block in content
                if not isinstance(block, (ThinkingBlock, RedactedThinkingBlock))
                and not (isinstance(block, dict) and block.get("type") in {"thinking", "redacted_thinking"})
            ]
            if blocks:
                messages.append({"role": "assistant", "content": blocks})
        return messages

    def reset_replay(self) -> None:
        super().reset_replay()
        self._thinking_from = 0
        self._previous_tools = None

    def _image_outputs(self, context: list[MessageParam]) -> Iterable[list[ResultContent]]:
        if self._signed_prefix:
            return
        for message in context:
            if message["role"] == "user" and isinstance(message["content"], list):
                for block in message["content"]:
                    if block["type"] == "tool_result" and isinstance(block["content"], list):
                        yield block["content"]

    async def _stream_response(
        self, context: list[MessageParam], tools: Sequence[ToolDefinition], *, tools_allowed: bool,
        system_prompt: str | None, purpose: RequestPurpose, recovery: bool = False,
    ) -> AsyncGenerator[ResponseEvent[MessageParam], None]:
        classifier = purpose == "classifier"
        config = self._request_config(purpose)
        bound = not classifier and self._signed_prefix
        try:
            content: list[ContentBlock] = []
            arguments: dict[int, _ToolArguments] = {}
            input_tokens: int | None = None
            cache_read: int | None = None
            cache_creation: int | None = None
            cost: float | None = None
            output_tokens: int | None = None
            stop_reason: str | None = None
            started = False
            stopped = False
            definitions = self._definitions(tools)
            messages = self._replay(context, tools) if bound else context
            official_api = str(self._sdk.base_url).rstrip("/") == "https://api.anthropic.com"
            request = self._trace_request(config, purpose, recovery)
            async with await self._sdk.messages.create(
                model=config.model,
                max_tokens=config.max_output_tokens or DEFAULT_ANTHROPIC_MAX_OUTPUT_TOKENS,
                messages=messages,
                cache_control={"type": "ephemeral"} if official_api and not classifier else omit,
                system=system_prompt if system_prompt is not None else omit,
                thinking=config.thinking if config.thinking is not None else omit,
                output_config={"effort": config.thinking_effort} if config.thinking_effort is not None else omit,
                tools=definitions or omit,
                tool_choice={"type": "none"} if definitions and not tools_allowed else omit,
                stream=True,
            ) as stream:
                async for event in stream:
                    _raise_if_cancelled()
                    if event.type == "content_block_delta":
                        block = content[event.index]
                        if event.delta.type == "text_delta":
                            assert block.type == "text"
                            block.text += event.delta.text
                            yield TextDelta(event.delta.text)
                        elif event.delta.type == "thinking_delta":
                            assert block.type == "thinking"
                            block.thinking += event.delta.thinking
                            yield ThinkingDelta(event.delta.thinking)
                        elif event.delta.type == "signature_delta":
                            assert block.type == "thinking"
                            block.signature = event.delta.signature
                        elif event.delta.type == "citations_delta":
                            assert block.type == "text"
                            block.citations = [*(block.citations or []), event.delta.citation]
                        elif event.delta.type == "input_json_delta":
                            assert block.type == "tool_use"
                            if delta := arguments[event.index].append(event.delta.partial_json):
                                yield delta
                    elif event.type == "message_start" or event.type == "message_delta":
                        if event.type == "message_start":
                            started = True
                            content = list(event.message.content)
                            usage = getattr(event.message, "usage", None)
                        else:
                            if event.delta.stop_reason is not None:
                                stop_reason = event.delta.stop_reason
                            usage = getattr(event, "usage", None)
                            output_tokens = getattr(usage, "output_tokens", None)
                        # Each cumulative counter can be updated independently.
                        if (count := getattr(usage, "input_tokens", None)) is not None:
                            input_tokens = count
                        if (cached := getattr(usage, "cache_read_input_tokens", None)) is not None:
                            cache_read = cached
                        if (created := getattr(usage, "cache_creation_input_tokens", None)) is not None:
                            cache_creation = created
                        if (reported := getattr(usage, "cost", None)) is not None:
                            cost = reported
                        request.update(RequestUsage(
                            input_tokens, getattr(usage, "output_tokens", None), cache_read, cache_creation, cost,
                        ))
                        if purpose in _SUMMARY_REQUESTS:
                            yield RequestUsage(input_tokens, output_tokens, cache_read, cache_creation, cost)
                        elif cached is not None or created is not None:
                            yield StepCacheUsage(cache_read, cache_creation)
                    elif event.type == "content_block_start":
                        if event.content_block.type == "server_tool_use":
                            raise IncompleteReplyError("Reply incomplete: server tool requests are not supported.")
                        if event.content_block.type == "tool_use":
                            arguments[event.index] = _ToolArguments(event.content_block.id, event.content_block.name)
                        content.append(event.content_block)
                    elif event.type == "message_stop":
                        stopped = True
                        break
            _raise_if_cancelled()
            if not started or not stopped or stop_reason is None:
                raise IncompleteReplyError("Reply incomplete: the final completion signal is missing.")
            if purpose == "summary" and stop_reason == "refusal":
                raise IncompleteReplyError("The model refused the summary request.")
            if stop_reason not in {"end_turn", "stop_sequence", "refusal", "tool_use"}:
                raise IncompleteReplyError("Reply incomplete: the output limit was reached or the stop reason is not supported.")
            if (stop_reason == "tool_use") != bool(arguments):
                raise IncompleteReplyError("Reply incomplete: the tool request is incomplete.")
            calls: list[ToolCall] = []
            for index, inputs in arguments.items():
                block = content[index]
                assert block.type == "tool_use"
                raw = "".join(inputs.pieces) or json.dumps(block.input)
                try:
                    block.input = json.loads(raw)
                except json.JSONDecodeError:
                    raise IncompleteReplyError("Reply incomplete: tool call arguments are not valid JSON.") from None
                if not isinstance(block.input, dict):
                    raise IncompleteReplyError("Reply incomplete: tool call arguments are not a JSON object.")
                calls.append(ToolCall(block.id, block.name, raw))
            response = ModelResponse[MessageParam](
                messages, ({"role": "assistant", "content": content},), stop_reason, input_tokens, output_tokens, tuple(calls),
                "".join(block.text for block in content if block.type == "text"),
            )
            if bound and purpose == "decision":
                self._thinking_from = self._thinking_start(context, tools)
                self._previous_tools = tuple(tools)
            if purpose == "decision":
                # Preserve the provider's counters on events. Only a complete
                # input total can replace the estimate for the replayed prefix.
                total = None
                if input_tokens is not None and cache_read is not None and cache_creation is not None:
                    total = input_tokens + cache_read + cache_creation
                self._last_input = RequestInput(config.model, system_prompt, definitions, messages, total)
            yield response
        except (APIError, httpx.HTTPError) as error:
            _raise_if_cancelled()
            raise _request_error(error, thinking=config.thinking is not None or config.thinking_effort is not None) from error

    def _tool_content(self, result: ToolResult) -> str | list[ResultContent]:
        content = result.model_content(image_input=self.image_input)
        if isinstance(content, str):
            return content
        return [
            {"type": "text", "text": part} if isinstance(part, str) else {
                "type": "image", "source": {"type": "base64", "media_type": part.model_type, "data": part.model_data},
            }
            for part in content
        ]

    def tool_results(self, results: Sequence[tuple[ToolCall, ToolResult]]) -> list[MessageParam]:
        # The status inside the JSON text is authoritative; is_error only marks non-success for the API.
        return [{"role": "user", "content": [
            {
                "type": "tool_result", "tool_use_id": call.id, "content": self._tool_content(result),
                "is_error": result.status != "success",
            }
            for call, result in results
        ]}]

    async def aclose(self) -> None:
        await self._sdk.close()


class OpenAIAdapter(ProtocolAdapter[ResponseInputItemParam]):
    def __init__(
        self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._config = config
        self._sdk = openai.AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds if config.timeout_seconds is not None else openai.NOT_GIVEN,
            max_retries=0,
            http_client=openai.DefaultAsyncHttpxClient(
                transport=transport, event_hooks={"response": [_protect_response_cleanup]},
            ),
        )

    def user_message(self, user_input: str) -> ResponseInputItemParam:
        return {"role": "user", "content": user_input}

    def task_notification(self, context: str) -> ResponseInputItemParam:
        return {"role": "developer", "content": context}

    def after_prefix_change(self, context: list[ResponseInputItemParam]) -> list[ResponseInputItemParam]:
        return [item for item in context if item.get("type") != "reasoning"]

    def _definitions(self, tools: Sequence[ToolDefinition]) -> list[FunctionToolParam]:
        return [
            {
                "type": "function", "name": tool.name, "description": tool.description,
                "parameters": tool.input_schema, "strict": False,
            }
            for tool in tools
        ]

    def _image_outputs(self, context: list[ResponseInputItemParam]) -> Iterable[ResponseFunctionCallOutputItemListParam]:
        return (
            output for item in context
            if item.get("type") == "function_call_output" and isinstance(output := item.get("output"), list)
        )

    async def _stream_response(
        self, context: list[ResponseInputItemParam], tools: Sequence[ToolDefinition], *, tools_allowed: bool,
        system_prompt: str | None, purpose: RequestPurpose, recovery: bool = False,
    ) -> AsyncGenerator[ResponseEvent[ResponseInputItemParam], None]:
        classifier = purpose == "classifier"
        config = self._request_config(purpose)
        effort: ThinkingEffort | Literal["none"] | None = config.thinking_effort
        # GPT-4.1 and GPT-4o are non-reasoning models. They reject reasoning options.
        if classifier and not config.model.startswith(("gpt-4.1", "gpt-4o")):
            effort = "none"
        try:
            arguments: dict[int, _ToolArguments] = {}
            final: Response | None = None
            definitions = self._definitions(tools)
            request = self._trace_request(config, purpose, recovery)
            async with await self._sdk.responses.create(
                model=config.model,
                max_output_tokens=config.max_output_tokens if config.max_output_tokens is not None else openai.omit,
                reasoning={"effort": effort} if effort is not None else openai.omit,
                input=context,
                instructions=system_prompt if system_prompt is not None else openai.omit,
                tools=definitions or openai.omit,
                tool_choice="none" if definitions and (not tools_allowed or purpose == "summary") else openai.omit,
                store=False,
                stream=True,
            ) as stream:
                async for event in stream:
                    _raise_if_cancelled()
                    if event.type in {
                        "response.created", "response.in_progress", "response.completed", "response.incomplete", "response.failed",
                    }:
                        usage = getattr(event.response, "usage", None)
                        details = getattr(usage, "input_tokens_details", None)
                        cached = getattr(details, "cached_tokens", None)
                        created = getattr(details, "cache_write_tokens", None)
                        counters = RequestUsage(
                            getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
                            cached, created, getattr(usage, "cost", None),
                        )
                        request.update(counters)
                        if event.type in {"response.created", "response.in_progress"}:
                            continue
                        if purpose in _SUMMARY_REQUESTS:
                            yield counters
                        elif event.type == "response.completed" and (cached is not None or created is not None):
                            yield StepCacheUsage(cached, created)
                    if event.type in {"response.output_text.delta", "response.refusal.delta"}:
                        yield TextDelta(event.delta)
                    elif event.type == "response.function_call_arguments.delta":
                        inputs = arguments.setdefault(event.output_index, _ToolArguments())
                        if delta := inputs.append(event.delta):
                            yield delta
                    elif event.type == "response.completed":
                        final = event.response
                        break
                    elif event.type == "response.incomplete":
                        raise IncompleteReplyError("Reply incomplete: the output limit was reached or the response was interrupted.")
                    elif event.type in {"response.failed", "error"}:
                        failure = event if event.type == "error" else event.response.error
                        raise _response_error(
                            status_code=stream.response.status_code,
                            code=failure.code if failure is not None else None,
                            server_message=failure.message if failure is not None else None,
                            retry_after=stream.response.headers.get("retry-after"),
                        )
                    elif event.type in {"response.output_item.added", "response.output_item.done"}:
                        if event.item.type == "function_call":
                            arguments.setdefault(event.output_index, _ToolArguments(event.item.call_id, event.item.name))
                        elif event.item.type not in {"message", "reasoning"}:
                            raise IncompleteReplyError("Reply incomplete: tool requests are not supported.")
            _raise_if_cancelled()
            if final is None or final.status != "completed":
                raise IncompleteReplyError("Reply incomplete: the final completion signal is missing.")
            if purpose in _SUMMARY_REQUESTS and arguments:
                raise IncompleteReplyError(f"The {purpose} contained a tool call.")
            calls: list[ToolCall] = []
            for index, item in enumerate(final.output):
                if item.type == "function_call":
                    if item.status not in {None, "completed"}:
                        raise IncompleteReplyError("Reply incomplete: the tool request is unfinished.")
                    pieces = arguments[index].pieces if index in arguments else []
                    # Pieces belong to this output item. call_id pairs the result; the item id does not.
                    raw = "".join(pieces) if pieces else item.arguments
                    item.arguments = raw
                    calls.append(ToolCall(item.call_id, item.name, raw))
                elif item.type == "message":
                    if item.status != "completed":
                        raise IncompleteReplyError("Reply incomplete: the reply text is unfinished.")
                    if any(part.type == "refusal" for part in item.content):
                        if purpose in _SUMMARY_REQUESTS:
                            raise IncompleteReplyError(f"The model refused the {purpose} request.")
                        if classifier:
                            raise IncompleteReplyError("The classifier did not return a text decision.")
                elif item.type != "reasoning":
                    raise IncompleteReplyError("Reply incomplete: tool requests are not supported.")
            usage = final.usage
            input_tokens = getattr(usage, "input_tokens", None)
            if purpose == "decision":
                self._last_input = RequestInput(config.model, system_prompt, definitions, context, input_tokens)
            yield ModelResponse(
                context,
                # Only replay output items; response metadata is not conversation input.
                tuple(cast(ResponseInputItemParam, item.to_dict()) for item in final.output),
                final.status,
                input_tokens,
                getattr(usage, "output_tokens", None),
                tuple(calls),
                "".join(
                    part.text if part.type == "output_text" else part.refusal
                    for item in final.output if item.type == "message" for part in item.content
                ),
            )
        except (openai.APIError, httpx.HTTPError) as error:
            _raise_if_cancelled()
            raise _request_error(error, thinking=config.thinking_effort is not None) from error

    def _tool_content(self, result: ToolResult) -> str | ResponseFunctionCallOutputItemListParam:
        content = result.model_content(image_input=self.image_input)
        if isinstance(content, str):
            return content
        return [
            {"type": "input_text", "text": part} if isinstance(part, str) else {
                "type": "input_image", "image_url": f"data:{part.model_type};base64,{part.model_data}",
            }
            for part in content
        ]

    def tool_results(self, results: Sequence[tuple[ToolCall, ToolResult]]) -> list[ResponseInputItemParam]:
        return [
            {"type": "function_call_output", "call_id": call.id, "output": self._tool_content(result)}
            for call, result in results
        ]

    async def aclose(self) -> None:
        await self._sdk.close()


def create_client(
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
) -> LLMClient:
    """Keep the original assembly entry point forwarding to the same Agent implementation."""
    from replux.agent import create_agent

    return create_agent(
        config,
        transport=transport,
        bash=bash,
        ripgrep=ripgrep,
        permission_mode=permission_mode,
        allowed_paths=allowed_paths,
        user_path=user_path,
        project_path=project_path,
        local_path=local_path,
    )
