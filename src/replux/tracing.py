"""Conversation-local request counters and Task origins, independent of event delivery."""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
import time
from typing import Literal

from replux.events import RequestUsage
from replux.tools.base import ToolResult


RequestPurpose = Literal["decision", "summary", "classifier", "memory"]
TracePurpose = Literal[RequestPurpose, "retry", "recovery"]


@dataclass
class ModelRequest:
    model: str
    purpose: TracePurpose
    protocol: str
    usage: RequestUsage = RequestUsage()

    def update(self, counters: RequestUsage) -> None:
        """Provider updates replace individual cumulative counters, including explicit zeroes."""
        self.usage = replace(self.usage, **{k: v for k, v in vars(counters).items() if v is not None})

    @property
    def is_decision(self) -> bool:
        return self.purpose in {"decision", "retry"}

    @property
    def input_counts(self) -> tuple[int | None, ...]:
        usage = self.usage
        if self.protocol == "anthropic":
            return usage.input_tokens, usage.cache_read_input_tokens, usage.cache_creation_input_tokens
        return (usage.input_tokens,)


@dataclass(frozen=True)
class Metric:
    value: int | float | None
    partial: bool

    @classmethod
    def total(cls, values: Iterable[int | float | None]) -> "Metric":
        known: int | float | None = None
        missing = False
        for value in values:
            if value is None:
                missing = True
            else:
                known = value if known is None else known + value
        return cls(known, missing and known is not None)


@dataclass(frozen=True)
class Usage:
    requests: int
    steps: int
    tool_calls: int
    input_tokens: Metric
    output_tokens: Metric
    cache_read: Metric
    cache_write: Metric
    cost: Metric

    @classmethod
    def combine(cls, traces: Iterable["AgentTrace"]) -> "Usage":
        requests = []
        steps = tools = 0
        for trace in traces:
            requests.extend(trace.requests)
            steps += trace.steps
            tools += trace.tool_calls
        return cls(
            len(requests), steps, tools,
            Metric.total(count for r in requests for count in r.input_counts),
            Metric.total(r.usage.output_tokens for r in requests),
            Metric.total(r.usage.cache_read_input_tokens for r in requests),
            Metric.total(r.usage.cache_creation_input_tokens for r in requests),
            Metric.total(r.usage.cost for r in requests),
        )


@dataclass
class ToolActivity:
    step: int
    call_id: str
    name: str
    summary: str
    status: str = "queued"
    result: str = ""
    duration_seconds: float | None = None

    def finish(self, result: ToolResult, duration: float | None) -> None:
        self.status = result.status
        self.duration_seconds = duration
        text = " ".join(result.output[:240].split())
        if len(result.output) > 240:
            text += "…"
        self.result = f"{result.error_code} · {text}" if result.error_code else text


@dataclass
class AgentTrace:
    requests: list[ModelRequest] = field(default_factory=list)
    tool_calls: int = 0

    @property
    def steps(self) -> int:
        return sum(r.is_decision for r in self.requests)

    @property
    def usage(self) -> Usage:
        return Usage.combine((self,))


@dataclass(kw_only=True)
class TaskTrace(AgentTrace):
    turn_id: int
    call_id: str
    model: str
    permission_mode: str
    scope: str
    started_at: datetime = field(default_factory=lambda: datetime.now().astimezone())
    started: float = field(default_factory=time.monotonic)
    tools: list[ToolActivity] = field(default_factory=list)

    @property
    def decision_model(self) -> str:
        return next((r.model for r in reversed(self.requests) if r.is_decision), self.model)

    @property
    def elapsed_ms(self) -> int:
        return round((time.monotonic() - self.started) * 1000)


@dataclass
class TraceRegistry:
    main: AgentTrace = field(default_factory=AgentTrace)
    tasks: dict[str, TaskTrace] = field(default_factory=dict)

    @property
    def subagents(self) -> Usage:
        return Usage.combine(self.tasks.values())

    @property
    def overall(self) -> Usage:
        return Usage.combine((self.main, *self.tasks.values()))
