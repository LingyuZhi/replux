"""UI-independent Turn events; protocol deltas receive their location in Agent."""

from dataclasses import dataclass, field
from typing import Literal, TYPE_CHECKING

from replux.permissions.types import PermissionResolution
from replux.tools import ToolResult
from replux.tools.agent import AgentTask
from replux.tools.base import PlanVerification, SkillToolApproval
from replux.tools.request_user_input import UserInput

if TYPE_CHECKING:
    from replux.llm import LLMError


TurnReason = Literal["completed", "step_limit", "cancelled", "failed"]
CompactionSource = Literal["manual", "model", "auto", "recovery"]


@dataclass(frozen=True, kw_only=True)
class EventLocation:
    turn_id: int | None = None
    step: int | None = None


@dataclass(frozen=True)
class UserMessageAccepted(EventLocation):
    user_input: str


@dataclass(frozen=True)
class MCPWaitChanged(EventLocation):
    waiting: bool


@dataclass(frozen=True)
class TextDelta(EventLocation):
    text: str


@dataclass(frozen=True)
class PlanDelta(EventLocation):
    """New Markdown from one pending Tool Call, before validation and delivery."""

    call_id: str
    text: str


@dataclass(frozen=True)
class ThinkingDelta(EventLocation):
    text: str


@dataclass(frozen=True)
class StepCacheUsage(EventLocation):
    """Cache reads and writes for one request, or None for each unreported count."""

    cache_read_input_tokens: int | None
    cache_creation_input_tokens: int | None = None


@dataclass(frozen=True)
class CompactionStarted(EventLocation):
    """The Agent is preparing an independent summary request."""

    source: CompactionSource = "manual"


@dataclass(frozen=True)
class RequestUsage:
    """Provider counters for one independent request, with unreported values left unset."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cost: float | None = None


@dataclass(frozen=True)
class CompactionUsage(EventLocation, RequestUsage):
    """Usage of one summary request, separate from decision Steps."""

    skill: str | None = None


@dataclass(frozen=True)
class CompactionFinished(EventLocation):
    reason: Literal["completed", "skipped", "failed", "cancelled"]
    detail: str = ""
    before_tokens: int | None = None
    after_tokens: int | None = None
    source: CompactionSource = "manual"


@dataclass(frozen=True)
class PermissionRequested(EventLocation):
    """A Tool Call requires user confirmation before execution can start."""

    request_id: str
    call_id: str
    tool_name: str
    arguments: str
    summary: str
    reason: str
    suggested_rule: str | None
    allowed_decisions: tuple[PermissionResolution, ...]
    mcp_selection: str | None = None
    plan_verification: PlanVerification | None = None
    skill_tool: SkillToolApproval | None = None
    task: AgentTask | None = None


@dataclass(frozen=True)
class ToolStarted(EventLocation):
    call_id: str
    name: str
    summary: str
    arguments: str


@dataclass(frozen=True)
class UserInputRequested(ToolStarted):
    """Submit all answers or skip this call to continue the Turn."""

    request: UserInput


@dataclass(frozen=True)
class ToolFinished(EventLocation):
    """A final Tool Result; calls rejected before execution have no duration."""

    call_id: str
    name: str
    summary: str
    result: ToolResult
    duration_seconds: float | None
    arguments: str


@dataclass(frozen=True)
class ReplyCompleted(EventLocation):
    """The complete final Reply, already committed to Conversation Context."""

    stop_reason: str
    input_tokens: int | None
    output_tokens: int | None
    text: str = ""


@dataclass(frozen=True)
class PlanCompleted(EventLocation):
    """One formal Markdown Plan, associated with its complete streamed response."""

    stop_reason: str
    input_tokens: int | None
    output_tokens: int | None
    text: str
    response_text: str
    surrounding: tuple[str, str] = ("", "")


@dataclass(frozen=True)
class AgentNotification(EventLocation):
    message: str


@dataclass(frozen=True)
class TaskNotification(AgentNotification):
    """A background report delivered independently of the original Tool Call."""

    task_id: str
    context: str


@dataclass(frozen=True)
class AgentFailed(EventLocation):
    error: "LLMError"


@dataclass(frozen=True)
class TurnFinished(EventLocation):
    """Cleanup is complete. This is the last event delivered for the Turn."""

    reason: TurnReason
    duration_seconds: float | None = field(default=None, compare=False)


AgentEvent = (
    UserMessageAccepted | MCPWaitChanged | TextDelta | PlanDelta | ThinkingDelta | StepCacheUsage | PermissionRequested
    | ToolStarted | ToolFinished | CompactionStarted | CompactionUsage | CompactionFinished
    | ReplyCompleted | PlanCompleted | AgentNotification | AgentFailed | TurnFinished
)
