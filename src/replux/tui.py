"""Full-screen text chat displaying the Agent's Turn events."""

import asyncio
from collections.abc import Awaitable
from contextlib import aclosing
from dataclasses import dataclass
from importlib.metadata import version
import json
from math import cos, tau
from pathlib import Path
from time import monotonic
from typing import Literal

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.events import Click, Key, Resize
from textual.message import Message
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.worker import WorkerCancelled
from textual.widgets import Collapsible, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from replux.command_menu import ChoiceMenu, CommandMenu, PermissionModeMenu, ReasoningEffortMenu
from replux.commands import (
    CommandDispatcher, CommandParser, CommandRegistry, CommandResult, TaskKind, create_command_registry,
)
from replux.config import ReasoningEffort
from replux.context_budget import ContextBudget
from replux.events import (
    AgentEvent, AgentFailed, AgentNotification, CompactionFinished, CompactionStarted, CompactionUsage, MCPWaitChanged,
    PermissionRequested, PlanCompleted, PlanDelta, ReplyCompleted, StepCacheUsage, TextDelta, ThinkingDelta, ToolFinished,
    TaskNotification, ToolStarted, TurnFinished, TurnReason, UserInputRequested,
)
from replux.llm import AgentMode, IncompleteReplyError, LLMClient
from replux.memory_menu import MemoryMenu
from replux.permission_panel import PermissionPanel
from replux.permissions import PermissionMode
from replux.question_panel import QuestionPanel
from replux.tools import ToolResult
from replux.tools.request_plan_approval import RequestPlanApprovalTool
from replux.reply import PlanHeading, ReplyMessage
from replux.session_history import Recovery
from replux.session_menu import ConfirmSessionChange, Selection, SessionMenu
from replux.sessions import SavedTurn, Session, SessionChanged
from replux.skills import ActivateSkill
from replux.task_panel import TaskPanel
from replux.transcript import ThinScrollBarRender, TranscriptScroll


SPARK_LOGO = "\n".join((
    "     ▄█▄     ",
    "   ▄█████▄   ",
    "▐██▌  >_ ▐██▌",
    "   ▀█████▀   ",
    "     ▀█▀     ",
))

_TOOL_STATUS_LABELS = {
    "success": "Success", "error": "Failed", "cancelled": "Cancelled", "skipped": "Skipped", "unknown": "Unknown",
}
_OUTCOMES = {
    "completed": "Finished in", "step_limit": "Stopped after", "cancelled": "Cancelled after", "failed": "Failed after",
}
_TOOL_ACTIONS = {
    "read_file": ("Read", "Reading…"), "write_file": ("Write", "Writing…"),
    "edit_file": ("Edit", "Editing…"), "find_files": ("Find", "Finding…"),
    "search_content": ("Search", "Searching…"), "run_command": ("Run", "Running…"),
    "agent": ("Delegate", "Delegating…"),
    "compact_context": ("Request compaction", "Requesting compaction…"),
    "request_user_input": ("Questions", "Waiting for answers…"),
}


class UserMessage(Horizontal):
    """Keep one user marker beside a literal body, including wrapped lines."""

    def __init__(self, text: str) -> None:
        super().__init__(classes="message user-message")
        self.body = Static(text, classes="user", markup=False)

    def compose(self) -> ComposeResult:
        yield Static("›", classes="message-marker", markup=False)
        yield self.body


class ThinkingView(Collapsible):
    """Toggle Thinking without scrolling the entire expanded block into view."""

    def _watch_collapsed(self, collapsed: bool) -> None:
        # Preserve the Transcript anchor and the user's current reading position.
        self._update_collapsed(collapsed)
        self.post_message(self.Collapsed(self) if collapsed else self.Expanded(self))


async def _show_outcome(content: Vertical, reason: TurnReason, duration: float) -> None:
    if reason == "step_limit":
        await content.mount(Static("Step limit reached", classes="turn-status", markup=False))
    await content.mount(Static(f"{_OUTCOMES[reason]} {duration:.1f}s", classes="turn-outcome", markup=False))


def _compaction_message(event: CompactionFinished) -> str:
    if event.reason == "completed":
        source = "overflow recovery" if event.source == "recovery" else event.source
        return f"Context compacted ({source}) · ~{event.before_tokens} → ~{event.after_tokens} tokens"
    if event.reason == "cancelled":
        return "Compaction cancelled."
    return f"Compaction {event.reason}. {event.detail}"


def _skill_summary_usage(event: CompactionUsage) -> str:
    counts = (
        (event.input_tokens, "input tokens"), (event.output_tokens, "output tokens"),
        (event.cache_read_input_tokens, "cache read"), (event.cache_creation_input_tokens, "cache write"),
    )
    parts = [f"{count:,} {label}" for count, label in counts if count is not None]
    if event.cost is not None:
        parts.append(f"Cost {event.cost:.10g}")
    return f"History summary for {event.skill} · " + (" · ".join(parts) or "Usage unavailable")


def _task_card(notice: TaskNotification) -> Static:
    return Static(notice.message, classes="task-notification", markup=False)


async def _show_history(content: Vertical, turns: list[SavedTurn], recovery: Recovery) -> None:
    async def show_notes(turn_id: int, step: int | None) -> None:
        for note in recovery.notes.get((turn_id, step), ()):
            if isinstance(note, CompactionFinished):
                await content.mount(Static(_compaction_message(note), classes="turn-outcome", markup=False))
            else:
                await content.mount(Static(note, classes="turn-status", markup=False))

    await show_notes(0, None)
    for turn in turns:
        if turn.user_input is not None:
            await content.mount(UserMessage(turn.user_input))
        await show_notes(turn.turn_id, 0)
        for step in turn.steps:
            if turn.committed:
                for notification in step.notifications:
                    await content.mount(_task_card(notification))
            if step.fork_result:
                await content.mount(Static(step.fork_result, classes="turn-status", markup=False))
            if step.thinking.strip():
                await content.mount(ThinkingView(
                    Static(step.thinking, classes="thinking-content", markup=False),
                    title="Thoughts", collapsed=True, collapsed_symbol="+", expanded_symbol="-", classes="thinking",
                ))
            body = step.plan.text
            if body is not None or step.text.strip() or step.plan_drafts:
                reply = ReplyMessage()
                await content.mount(reply)
                if body is not None:
                    await reply.mark_plan(turn.turn_id, body, step.plan.surrounding)
                else:
                    await reply.update(step.text)
                    for call_id, draft in step.plan_drafts.items():
                        await reply.append_plan(call_id, draft)
            if body is None:
                for call, saved in step.pairs():
                    if call.name == RequestPlanApprovalTool.name:
                        if saved.result.status != "success":
                            await content.mount(_plan_failure(saved.display))
                        continue
                    view = ToolCallView(call.name, call.arguments, running=False)
                    await content.mount(view)
                    view.finish(saved.display, saved.duration_seconds)
            await show_notes(turn.turn_id, step.step)
        if notice := turn.error or turn.plan.notice:
            await content.mount(Static(notice, classes="turn-status", markup=False))
        if turn.duration_seconds is not None:
            await _show_outcome(content, turn.reason, turn.duration_seconds)
        await show_notes(turn.turn_id, None)
        for _, notification in turn.task_reports:
            await content.mount(_task_card(notification))
    if recovery.invalid or recovery.unknown or recovery.interrupted:
        report = (
            f"Recovered {len(turns)} Turn{'s' if len(turns) != 1 else ''} · "
            f"{recovery.invalid} invalid record{'s' if recovery.invalid != 1 else ''} · "
            f"{recovery.unknown} unknown call{'s' if recovery.unknown != 1 else ''}"
        )
        await content.mount(Static(report, classes="turn-status", markup=False))


class CommandPanel(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close_panel", "Close", priority=True),
        Binding("ctrl+c", "app.cancel_or_quit", "Cancel / Quit", priority=True),
    ]
    DEFAULT_CSS = """
    CommandPanel { align: center middle; }
    CommandPanel > Vertical {
        width: 92%; max-width: 92; height: auto;
        border: round #c6b8eb; background: $surface; padding: 0 1;
    }
    CommandPanel .heading { text-style: bold; color: #c6b8eb; }
    CommandPanel VerticalScroll { height: auto; max-height: 75vh; scrollbar-size: 1 1; }
    CommandPanel .hint { color: $text-muted; }
    """

    def __init__(self, title: str, content: str) -> None:
        super().__init__()
        self.heading = title
        self.content = content

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.heading, classes="heading", markup=False)
            with VerticalScroll():
                yield Static(self.content, markup=False)
            yield Static("↑/↓ scroll · Esc close", classes="hint", markup=False)

    def action_close_panel(self) -> None:
        self.dismiss()


@dataclass(frozen=True)
class PlanApproval:
    plan: PlanCompleted
    new_session: bool


class PlanReview(Vertical):
    """Keep the decision beside the Transcript and tied to this delivery."""

    DEFAULT_CSS = """
    PlanReview { height: auto; border-top: solid #c6b8eb; padding: 0 2; }
    PlanReview .heading { text-style: bold; color: #c6b8eb; }
    PlanReview OptionList { height: auto; }
    PlanReview .hint { color: $text-muted; }
    """

    def __init__(self, plan: PlanCompleted) -> None:
        super().__init__()
        self.plan = plan
        self.choices = OptionList(
            Option("Implement in this session", id="current"),
            Option("Clear context and implement in a new session", id="new"),
            Option("Continue planning", id="continue"),
            compact=True,
        )

    def compose(self) -> ComposeResult:
        yield Static(f"Implement this plan? · Turn {self.plan.turn_id}", classes="heading")
        yield self.choices
        yield Static("↑/↓ select · Enter confirm · Tab prompt · PgUp/PgDn history · Esc close", classes="hint")


class ReadOnlyHistory(ModalScreen[None]):
    BINDINGS = [Binding("escape", "back", "Back", priority=True)]
    DEFAULT_CSS = """
    ReadOnlyHistory { background: $surface; }
    ReadOnlyHistory > Static { padding: 0 2; background: $boost; }
    """

    def __init__(self, session: Session) -> None:
        super().__init__()
        self.session = session

    def compose(self) -> ComposeResult:
        yield Static(f"Read-only · {self.session.meta.protocol} · Esc back", markup=False)
        with TranscriptScroll(id="transcript"):
            yield Vertical(id="transcript-content")

    async def on_mount(self) -> None:
        turns = self.session.read_turns()
        await _show_history(self.query_one("#transcript-content", Vertical), turns, self.session.recovery)
        self.query_one(TranscriptScroll).anchor()

    def action_back(self) -> None:
        self.dismiss()


class ToolHeading(Horizontal, can_focus=True):
    """A whole-row detail toggle with the same mouse and keyboard behavior."""

    BINDINGS = [Binding("enter", "toggle_tool_details", "Show / hide tool details", show=False)]

    class Toggle(Message):
        pass

    def on_click(self, event: Click) -> None:
        event.stop()
        self.focus()
        self.action_toggle_tool_details()

    def action_toggle_tool_details(self) -> None:
        self.post_message(self.Toggle())


class ToolCallView(Vertical):
    """Keep a Tool Call's real arguments, bounded result, and display state together."""

    COMPONENT_CLASSES = {"tool-call--action"}

    def __init__(self, name: str, arguments: str, *, running: bool = True) -> None:
        super().__init__(name=name, classes="tool-call")
        self._tool_name = name
        self._arguments = arguments
        self._finished = False
        self._expanded = False
        self._started_at = monotonic() if running else None
        self._pulse_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with ToolHeading(classes="tool-heading"):
            yield Static("●", classes="tool-dot running" if self._started_at is not None else "tool-dot", markup=False)
            yield Static(_tool_title(self._tool_name, self._arguments), classes="tool-header", markup=False)
            yield Static("Running", classes="tool-status", markup=False)
            yield Static("▸", classes="tool-arrow", markup=False)
        yield Static("└ Running", classes="tool-preview", markup=False)
        with Vertical(classes="tool-details"):
            yield Static(f"Tool: {self._tool_name}\nStatus: Running", classes="tool-metadata", markup=False)
            yield Static("Arguments (raw JSON):", markup=False)
            yield Static(self._arguments, classes="tool-arguments", markup=False)
            yield Static("Tool Result (bounded):", markup=False)
            yield Static("", classes="tool-output", markup=False)
            yield Static("", classes="tool-result-details", markup=False)
            yield Static("", classes="tool-log", markup=False)

    def on_mount(self) -> None:
        self._update_title()
        if self._started_at is not None:
            self._started_at = monotonic()
            self._pulse_timer = self.set_interval(0.1, self._breathe)

    def _breathe(self) -> None:
        if self._started_at is not None:
            elapsed = monotonic() - self._started_at
            self.query_one(".tool-dot", Static).styles.text_opacity = 0.55 + 0.45 * (1 + cos(tau * elapsed / 3)) / 2

    def _update_title(self, result: ToolResult | None = None) -> None:
        title = _tool_title(self._tool_name, self._arguments, result)
        action_color = self.get_component_styles("tool-call--action").color.hex
        self.query_one(".tool-header", Static).update(
            Content(title).stylize(action_color, end=len(title.split(" ", 1)[0])),
        )

    @property
    def ongoing_title(self) -> str:
        return _tool_title(self._tool_name, self._arguments, ongoing=True)

    def on_tool_heading_toggle(self, event: ToolHeading.Toggle) -> None:
        event.stop()
        self._expanded = not self._expanded
        self.query_one(".tool-details").display = self._expanded
        self.query_one(".tool-preview", Static).display = not self._expanded
        self.query_one(".tool-arrow", Static).update("▾" if self._expanded else "▸")

    def finish(self, result: ToolResult, duration_seconds: float | None) -> None:
        if self._finished:
            return
        self._finished = True
        self._started_at = None
        if self._pulse_timer is not None:
            self._pulse_timer.stop()
            self._pulse_timer = None
        dot = self.query_one(".tool-dot", Static)
        dot.styles.text_opacity = 1.0
        dot.remove_class("running")
        if result.status == "error":
            dot.add_class("error")
        status = _TOOL_STATUS_LABELS[result.status]
        self.set_class(result.status == "error", "failed")
        self._update_title(result)
        self.query_one(".tool-status", Static).update(status)
        preview = self.query_one(".tool-preview", Static)
        if self._tool_name == "request_user_input" and duration_seconds is not None:
            preview.add_class("questions")
            preview.update(_question_summary(self._arguments, result))
        else:
            preview.update(f"└ {_tool_summary(self._tool_name, result)}")
        metadata = f"Tool: {self._tool_name}\nStatus: {status} ({result.status})"
        if result.error_code is not None:
            metadata += f"\nError code: {result.error_code}"
        if duration_seconds is not None:
            metadata += f"\nDuration: {duration_seconds:.2f}s"
        self.query_one(".tool-metadata", Static).update(metadata)
        self.query_one(".tool-output", Static).update(result.output)
        details = self.query_one(".tool-result-details", Static)
        details.update(json.dumps(result.details, ensure_ascii=False, indent=2) if result.details else "")
        details.display = bool(result.details)
        log_path = result.log.path if result.log is not None else result.details.get("log_path")
        log = self.query_one(".tool-log", Static)
        log.display = isinstance(log_path, str) and bool(log_path)
        if isinstance(log_path, str) and log_path:
            log.update(log_path)

    def cancel(self) -> None:
        self.finish(ToolResult("cancelled", "Cancelled by the user before the tool call finished."), None)


def _tool_title(name: str, arguments: str, result: ToolResult | None = None, *, ongoing: bool = False) -> str:
    action = _TOOL_ACTIONS.get(name, (name, f"{name}…"))[1 if ongoing else 0]
    try:
        values = json.loads(arguments)
    except json.JSONDecodeError:
        return action
    if not isinstance(values, dict):
        return action
    if name == "agent" and isinstance(values.get("subagent_type"), str):
        action += f" {values['subagent_type']} ·"
    key = {
        "run_command": "command", "find_files": "pattern", "search_content": "pattern", "agent": "prompt",
    }.get(name, "path")
    target = values.get(key)
    title = f"{action} {target}" if isinstance(target, str) else action
    scope_key = "cwd" if name == "run_command" else "path"
    scope = values.get(scope_key)
    if not isinstance(scope, str) and result is not None:
        scope = result.details.get(scope_key)
    if key != "path" and isinstance(scope, str):
        title += f" in {scope}"
    return " ".join(title.split())


def _question_summary(arguments: str, result: ToolResult) -> str:
    data = result.details.get("data")
    if isinstance(data, dict):
        lines: list[str] = []
        for row in data["answers"]:
            lines.extend((row["question"], f"  › {row['answer']}"))
            if row["note"]:
                lines.append(f"  Note: {row['note']}")
    else:
        lines = [item["question"] for item in json.loads(arguments)["questions"]]
        lines.append(result.output)
    return "\n".join(lines)


def _tool_summary(name: str, result: ToolResult) -> str:
    fallback = f"Failed ({result.error_code})" if result.status == "error" else _TOOL_STATUS_LABELS[result.status]
    summary = next((line.strip() for line in result.output.splitlines() if line.strip()), fallback)
    if result.status == "error" and result.error_code is not None and result.output.strip():
        reason = result.error_code.replace("_", " ").capitalize()
        if not summary.casefold().startswith(reason.casefold()):
            summary = f"{reason} · {summary}"
    details = result.details
    if result.status == "success":
        if name == "agent":
            summary = next((line.strip() for line in result.output.splitlines()[1:] if line.strip()), summary)
        elif name == "read_file":
            start, end = details.get("start_line"), details.get("end_line")
            if type(start) is int and type(end) is int:
                summary = f"Lines {start}–{end}"
        elif name == "write_file" and type(details.get("bytes")) is int:
            summary = f"Wrote {details['bytes']} bytes"
        elif name == "edit_file" and type(details.get("edits")) is int:
            noun = "operation" if details["edits"] == 1 else "operations"
            summary = f"Applied {details['edits']} replacement {noun}"
        elif name == "find_files":
            total, count = details.get("total"), details.get("count")
            if type(total) is int:
                summary = f"Found {total} files"
                if type(count) is int:
                    summary += f" · Returned {count}"
            elif type(count) is int:
                summary = f"Returned {count} files"
        elif name == "search_content" and type(details.get("count")) is int:
            noun = "line" if details["count"] == 1 else "lines"
            summary = f"Returned {details['count']} matching {noun}"
        elif name == "run_command" and type(details.get("exit_code")) is int:
            summary = f"Exited with code {details['exit_code']}"
    truncated = (
        bool(details.get("truncated_by")) or result.error_code == "output_limit_exceeded"
        or (name == "search_content" and any(line.endswith("... [line truncated]") for line in result.output.splitlines()))
    )
    return f"Truncated · {summary}" if truncated else summary


def _plan_failure(result: ToolResult) -> Static:
    summary = _tool_summary(RequestPlanApprovalTool.name, result)
    return Static(f"Plan not delivered · {summary}", classes="turn-status", markup=False)


class Prompt(TextArea):
    def __init__(self, commands: CommandDispatcher) -> None:
        super().__init__(placeholder="Enter to send, Ctrl+J for a new line", id="prompt")
        self.menu = CommandMenu(self, commands)

    def on_mount(self) -> None:
        setattr(self.vertical_scrollbar, "renderer", ThinScrollBarRender)

    def on_text_area_changed(self) -> None:
        self.menu.suggest()

    async def on_key(self, event: Key) -> None:
        if not self.menu.handle_prompt_key(event.key):
            if event.key not in {"enter", "ctrl+j"}:
                return
            # Keep submission and newlines ordered with typing and paste events.
            if event.key == "enter":
                await self.run_action("app.submit_prompt")
            else:
                self.replace("\n", *self.selection, maintain_selection_offset=False)
        event.stop()
        event.prevent_default()


def _token_count(tokens: int) -> str:
    if tokens < 1000:
        return str(tokens)
    return f"{tokens / 1000:.1f}".removesuffix(".0") + "k"


def _display_directory() -> str:
    directory, home = Path.cwd(), Path.home()
    return str(Path("~") / directory.relative_to(home)) if directory.is_relative_to(home) else str(directory)


class WorkingDirectory(Static):
    """Keep the project name visible when the full path does not fit."""

    def __init__(self) -> None:
        self.path = _display_directory()
        super().__init__(self.path, id="current-directory", markup=False)

    def on_resize(self, event: Resize) -> None:
        width = event.size.width
        path = self.path
        if Content(path).cell_length > width:
            tail = Content(path[::-1]).truncate(width, ellipsis=True).plain[::-1]
            _, slash, suffix = tail.partition("/")
            path = f"…/{suffix}" if slash else tail
        self.update(path)


class Composer(Vertical):
    """Keep the Turn activity above the prompt and the statusline at the bottom."""

    def __init__(self, commands: CommandDispatcher) -> None:
        super().__init__(id="composer")
        self._agent = commands.agent
        self._ui = commands.ui
        self._budget: ContextBudget | None = None
        self.prompt = Prompt(commands)
        self._can_escape = True
        self._started_at: float | None = None
        self._timer: Timer | None = None
        self._frame = 0

    def compose(self) -> ComposeResult:
        with Horizontal(id="activity"):
            yield Static("", id="activity-dot", markup=False)
            yield Static("Ready", id="status", markup=False)
            yield Static("", id="activity-time", markup=False)
            yield Static("Esc or Ctrl+C to cancel", id="activity-hint", markup=False)
        yield self.prompt.menu
        with Horizontal(id="prompt-entry"):
            yield Static("›", id="prompt-marker", markup=False)
            yield self.prompt
        with Vertical(id="statusline"):
            with Horizontal(id="model-info"):
                yield Static(self._ui.model, id="current-model", markup=False)
                yield Static("", id="reasoning-effort", markup=False)
                yield WorkingDirectory()
                yield Static("", id="task-count", markup=False)
            with Horizontal(id="session-info"):
                yield Static("", id="mode", markup=False)
                yield Static(" · ", id="mode-separator", markup=False)
                yield Static("", id="permission-mode", markup=False)
                yield Static("", id="context-budget", markup=False)
                yield Static("", id="context-usage", markup=False)
                yield Static("· / commands", id="commands-hint", markup=False)

    def update_modes(self) -> None:
        mode = self.query_one("#mode", Static)
        mode.update(f"{self._agent.mode.title()} Mode")
        mode.set_class(self._agent.mode == "plan", "plan")
        permission = self.query_one("#permission-mode", Static)
        permission.update(self._agent.permission_mode)
        permission.set_class(self._agent.permission_mode == "bypassPermissions", "warning")

    def on_mount(self) -> None:
        self._set_width(self.app.size.width)
        self.stop()
        self.update_modes()
        self.update_budget()

    def update_tasks(self) -> None:
        count = len(self._agent.tasks.active)
        label = self.query_one("#task-count", Static)
        width = self.size.width
        hint = "Ctrl+T · " if 80 <= width < 128 or width >= 152 else ""
        label.display = bool(hint or self._agent.tasks.all)
        value = f" {hint}{count} task{'s' if count != 1 else ''}"
        if label.content != value:
            label.update(value)

    def on_resize(self, event: Resize) -> None:
        self._set_width(event.size.width)

    def _set_width(self, width: int) -> None:
        self.update_tasks()
        single_line = width >= 128
        # Reserve room for the model and directory when both warnings are visible.
        self.set_class(width >= (140 if single_line else 72), "show-hint")
        self.set_class(width >= 80, "show-usage")
        self.set_class(single_line, "single-line")
        compact = width < 88
        if compact != self.has_class("compact"):
            self.set_class(compact, "compact")
            if self._budget is not None:
                self._show_token_counts(self._budget)

    def update_budget(self, draft: str = "") -> None:
        model = self._agent.skill_model(self._ui.model)
        label = self.query_one("#current-model", Static)
        if label.content != model:
            label.update(model)
        effort = self.query_one("#reasoning-effort", Static)
        value = f" · {self._agent.reasoning_effort} · "
        if effort.content != value:
            effort.update(value)
        budget = self._agent.context_budget(draft if CommandParser.parse(draft) is None else "")
        if budget == self._budget:
            return
        self._budget = budget
        self._show_token_counts(budget)

    def _show_token_counts(self, budget: ContextBudget) -> None:
        label = "Context"
        if budget.should_compact:
            label = "High" if self.has_class("compact") else "High context"
        indicator = self.query_one("#context-budget", Static)
        indicator.update(f"{label} ~{_token_count(budget.input_tokens)} / {_token_count(budget.context_window)}")
        indicator.set_class(budget.should_compact, "warning")
        percent = 100 * budget.input_tokens // budget.context_window
        usage = self.query_one("#context-usage", Static)
        usage.update("(<1%)" if percent == 0 and budget.input_tokens else f"({percent}%)")
        usage.set_class(budget.should_compact, "warning")

    @property
    def elapsed(self) -> float:
        assert self._started_at is not None
        return monotonic() - self._started_at

    def start(self) -> None:
        self._started_at = monotonic()
        self._frame = 0
        for selector in ("#activity-dot", "#activity-time", "#activity-hint"):
            self.query_one(selector).display = True
        self.show_action("Working…")
        self._tick()
        self._timer = self.set_interval(0.1, self._tick)

    def show_action(self, action: str | ToolCallView, *, can_escape: bool = True) -> None:
        self._can_escape = can_escape
        self.query_one("#activity").set_class(isinstance(action, ToolCallView), "tool")
        self.query_one("#status", Static).update(action if isinstance(action, str) else action.ongoing_title)

    def show_cancellation(self) -> None:
        self.prompt.menu.refresh_availability()
        self.show_action("Cancelling…")

    async def show_permission_request(self, panel: PermissionPanel) -> None:
        self.prompt.menu.display = False
        self.query_one("#prompt-entry").display = False
        self.show_action("Waiting for permission…", can_escape=False)
        await self.mount(panel, before="#statusline")

    def _tick(self) -> None:
        if not self._agent.is_idle:
            self.update_budget()
        hint = self.query_one("#activity-hint", Static)
        if not self._can_escape or self.prompt.menu.display or self.app.screen is not self.app.default_screen:
            message = "Ctrl+C to cancel"
        elif self._agent.tasks.waiting:
            message = "Esc to stop waiting · Ctrl+C to cancel"
        elif self._agent.tasks.foreground:
            message = "Esc to background · Ctrl+C to cancel"
        else:
            message = "Esc or Ctrl+C to cancel"
        if hint.content != message:
            hint.update(message)
        self.query_one("#activity-dot", Static).update("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self._frame % 10])
        self._frame += 1
        self.query_one("#activity-time", Static).update(f"{self.elapsed:.1f}s")

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self._started_at = None
        self.show_action("Ready")
        self.prompt.menu.refresh_availability()
        for selector in ("#activity-dot", "#activity-time", "#activity-hint"):
            self.query_one(selector).display = False


class RepluxApp(App[None]):
    TITLE = "Replux"
    VERTICAL_BREAKPOINTS = [(0, "-short"), (18, "-roomy")]
    BINDINGS = [
        Binding("ctrl+c", "cancel_or_quit", "Cancel / Quit", priority=True),
        Binding("ctrl+t", "tasks", "Tasks", priority=True),
    ]
    CSS = """
    #transcript, #prompt, ReplyHorizontal {
        scrollbar-size: 1 1;
        scrollbar-color: #626262;
        scrollbar-color-hover: #858585;
        scrollbar-color-active: #999999;
        scrollbar-background: transparent;
        scrollbar-background-hover: transparent;
        scrollbar-background-active: transparent;
        scrollbar-corner-color: transparent;
    }
    #transcript:focus-within, #prompt:focus, ReplyHorizontal:focus {
        scrollbar-color: #858585;
    }
    #composer { dock: bottom; height: auto; }
    #command-candidates {
        display: none; height: auto; padding: 0 2; color: $text-muted;
        text-wrap: nowrap; text-overflow: ellipsis;
    }
    #prompt-entry { height: auto; padding: 1 2; background: $foreground 7%; }
    Screen.-short #prompt-entry { padding: 0 2; }
    #prompt-marker { width: 2; height: 1; color: #c6b8eb; text-style: bold; }
    #prompt {
        width: 1fr; height: auto; min-height: 1; max-height: 8;
        background: transparent; border: none; padding: 0;
    }
    #prompt .text-area--cursor-line { background: transparent; }
    #activity { height: 1; padding: 0 2; color: $text-muted; }
    #activity-dot { width: 2; color: #c6b8eb; }
    #activity.tool #activity-dot, #activity.tool #status { color: #d9a36f; }
    #status { width: 1fr; height: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #activity-time, #activity-hint { width: auto; margin-left: 2; height: 1; }
    #statusline { height: auto; padding: 0 2; color: #a0a0a0; }
    #model-info, #session-info { height: 1; }
    #statusline Static { width: auto; height: 1; text-wrap: nowrap; }
    #statusline #current-model { max-width: 60%; text-overflow: ellipsis; text-style: bold; }
    #reasoning-effort { color: #c6b8eb; }
    #statusline #current-directory { width: 1fr; }
    #task-count { color: #c6b8eb; }
    #mode { color: #92cfaa; text-style: bold; }
    #mode.plan { color: #c6b8eb; }
    #context-budget, #commands-hint { margin-left: 2; }
    #statusline #context-budget { width: 1fr; text-align: right; }
    #context-usage { display: none; margin-left: 1; color: #92cfaa; }
    #composer.show-usage #context-usage { display: block; }
    #composer.single-line #statusline { layout: horizontal; height: 1; }
    #composer.single-line #model-info { width: 1fr; margin-right: 2; }
    #composer.single-line #session-info, #composer.single-line #context-budget { width: auto; }
    #composer.compact #statusline { padding: 0 1; }
    #composer.compact #context-budget, #composer.compact #commands-hint { margin-left: 1; }
    #commands-hint { display: none; }
    #composer.show-hint #commands-hint { display: block; }
    #statusline .warning { color: $warning; text-style: bold; }
    #transcript { height: 1fr; padding: 0 2 1 2; }
    #transcript-content { height: auto; min-height: 100%; }
    #startup { height: 5; }
    #startup-logo { width: 13; height: 5; margin-right: 3; color: #c6b8eb; text-wrap: nowrap; }
    #startup-info { width: 1fr; height: 5; }
    #startup-info Static { height: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #startup-model, #startup-directory { color: $text-muted; }
    #startup-guide { margin-top: 1; color: #c6b8eb; }
    .startup-warning { height: auto; color: $warning; }
    .message { height: auto; margin-top: 1; color: $foreground; }
    .message-marker { width: 2; height: 1; }
    .with-plan { layout: vertical; }
    .plan-draft { color: #c6b8eb; text-style: bold; }
    PlanHeading { height: 1; }
    PlanHeading Static { width: 1fr; color: $text-muted; }
    PlanHeading .message-marker { width: 6; color: #c6b8eb; text-style: bold; }
    PlanHeading Button { min-width: 11; color: #c6b8eb; }
    .plan-body { border-left: solid #c6b8eb; padding: 0 1; }
    .user-message { background: $foreground 7%; }
    .user, .reply { width: 1fr; }
    .thinking {
        margin: 1 0 0 2; padding: 0; border: none;
        background: transparent;
    }
    .thinking:focus-within { background-tint: transparent; }
    .thinking > CollapsibleTitle {
        height: 1; padding: 0; color: $text-muted;
        background: transparent; text-style: none;
    }
    .thinking > CollapsibleTitle:hover { color: $text; }
    .thinking > CollapsibleTitle:focus { color: $accent; background: $boost; text-style: bold; }
    .thinking > Contents { padding: 0; }
    .thinking-content { color: $text-muted; }
    .turn-status { margin-top: 1; color: $warning; }
    .task-notification { height: auto; margin-top: 1; border-left: solid #92cfaa; padding: 0 1; }
    .turn-outcome { margin: 1 0 0 2; color: $text-muted; }
    .tool-call { height: auto; margin-top: 1; }
    .tool-heading { height: 1; pointer: pointer; }
    .tool-heading:hover { background: $boost; }
    .tool-heading:focus { background: $boost; text-style: bold; }
    .tool-heading:focus .tool-arrow { color: $accent; }
    .tool-dot { width: 2; color: #d9a36f; }
    .tool-call .tool-call--action { color: #d9a36f; }
    .tool-call.failed .tool-call--action { color: $error; }
    .tool-dot.error { color: $error; }
    .tool-header { width: 1fr; margin-right: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    .tool-status { width: auto; color: $text-muted; }
    .tool-arrow { width: 2; margin-left: 1; color: $text-muted; }
    .tool-preview { height: 1; margin-left: 2; text-wrap: nowrap; text-overflow: ellipsis; }
    .tool-preview.questions { height: auto; text-wrap: wrap; }
    .tool-preview, .tool-details { color: $text-muted; }
    .tool-details { display: none; height: auto; margin-left: 2; }
    .tool-call.failed .tool-status, .tool-call.failed .tool-preview { color: $error; }
    .tool-log { height: auto; }
    """

    def __init__(self, agent: LLMClient, *, model: str, registry: CommandRegistry | None = None) -> None:
        super().__init__()
        self._agent = agent
        self._custom_registry = registry
        self._commands = CommandDispatcher(registry or create_command_registry(agent.skills), self, agent)
        self._startup_model = model
        self._composer = Composer(self._commands)
        self._generating = False
        self._cancelling = False
        self._manual_compaction: Literal["queued", "running", "standalone", "finished"] | None = None
        self._after_compaction: PlanApproval | None = None
        self._activity_task: asyncio.Task[None] | None = None
        self._panel: PermissionPanel | QuestionPanel | PlanReview | None = None

    @property
    def model(self) -> str:
        return self._agent.base_model or self._startup_model

    def compose(self) -> ComposeResult:
        yield self._composer
        with TranscriptScroll(id="transcript"):
            with Vertical(id="transcript-content"):
                with Horizontal(id="startup"):
                    yield Static(SPARK_LOGO, id="startup-logo", markup=False)
                    with Vertical(id="startup-info"):
                        yield Static(f"[bold]Replux[/bold] [dim]v{version('replux')}[/dim]", id="startup-title")
                        yield Static(self.model, id="startup-model", markup=False)
                        yield Static(_display_directory(), id="startup-directory", markup=False)
                        yield Static("[bold]/help[/bold] commands  ·  [bold]/session[/bold] history", id="startup-guide")
                for warning in self._agent.startup_warnings:
                    yield Static(warning, classes="startup-warning", markup=False)

    def on_mount(self) -> None:
        self.query_one("#transcript", VerticalScroll).anchor()
        self.query_one("#prompt", TextArea).focus()
        self._agent.start(on_skills_changed=self._skills_changed)
        self._agent.start_memory_updates(self._memory_updated)
        self._composer.set_interval(0.2, self._update_tasks)
        if self._agent.mcp_servers:
            self._show_discovered_budget()

    def _update_tasks(self) -> None:
        if not self.is_running:
            return
        self._composer.update_tasks()
        if self.is_busy or self._panel is not None or self._after_compaction is not None:
            return
        if self.screen is not self.default_screen and not isinstance(self.screen, TaskPanel):
            return
        if self._agent.tasks.take_wakeup():
            self._start_request(None, self._composer.prompt.text)

    def _memory_updated(self, error: str) -> None:
        if error:
            self.notify(error, severity="warning")
        if isinstance(self.screen, MemoryMenu):
            self.screen.reload_memories()

    def _skills_changed(self, warnings: tuple[str, ...]) -> None:
        if not self.is_running:
            return
        if self._custom_registry is None:
            self._commands.registry = create_command_registry(self._agent.skills)
            if self._composer.prompt.menu.display:
                self._composer.prompt.menu.suggest()
        if not self._generating:
            self._composer.update_budget(self._composer.prompt.text)
        content = self.query_one("#transcript-content", Vertical)
        for warning in warnings:
            content.mount(Static(warning, classes="startup-warning", markup=False))

    @work
    async def _show_discovered_budget(self) -> None:
        await self._agent.wait_for_mcp()
        if self.is_running and not self._generating:
            self._composer.update_budget(self.query_one("#prompt", TextArea).text)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if not self._generating:
            self._composer.update_budget(event.text_area.text)

    def on_key(self, event: Key) -> None:
        panel = self._panel
        if self.screen is not self.default_screen:
            return
        if event.key == "escape" and self._composer.prompt.menu.display:
            self._composer.prompt.menu.display = False
        elif panel is None:
            if event.key != "escape" or not self._generating:
                return
            if not self._agent.tasks.interrupt_wait():
                self.action_cancel_or_quit()
        elif event.key == "tab" and self.focused is self._composer.prompt and isinstance(panel, (QuestionPanel, PlanReview)):
            self._focus_panel(panel)
        elif isinstance(panel, QuestionPanel):
            if event.key != "escape":
                return
            panel.request.skip()
        elif self.focused is panel.choices and event.key == "pageup":
            self.query_one(TranscriptScroll).scroll_page_up()
        elif self.focused is panel.choices and event.key == "pagedown":
            self.query_one(TranscriptScroll).scroll_page_down()
        elif isinstance(panel, PlanReview):
            if event.key != "escape":
                return
            self._dismiss_panel()
        elif event.key == "escape" or event.key.isdecimal():
            index = panel.request.allowed_decisions.index("deny") if event.key == "escape" else int(event.key) - 1
            if 0 <= index < panel.choices.option_count:
                panel.choices.highlighted = index
                panel.choices.action_select()
        else:
            return
        event.stop()
        event.prevent_default()

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        panel = self._panel
        if isinstance(panel, PermissionPanel) and event.option_list is panel.choices:
            request = panel.request
            self._agent.resolve_permission(request.request_id, request.allowed_decisions[event.option_index])
            self._dismiss_panel()
            self._show_activity()
        elif isinstance(panel, PlanReview) and event.option_list is panel.choices:
            self._dismiss_panel()
            if event.option_id == "continue":
                return
            approval = PlanApproval(panel.plan, new_session=event.option_id == "new")
            if self.is_busy:
                self._after_compaction = approval
                self._update_plan_headings()
                self._show_activity()
            else:
                await self._implement_plan(approval)

    async def _implement_plan(self, approval: PlanApproval) -> None:
        if approval.new_session and self._agent.tasks.active:
            self._confirm_session_change(approval)
            return
        try:
            task = self._agent.approve_plan(approval.plan, new_session=approval.new_session)
        except SessionChanged as error:
            self._update_plan_headings()
            self.command_warning(str(error))
            return
        if approval.new_session:
            self._generating = True
            await self._show_session([])
        else:
            self._composer.update_modes()
            self._update_plan_headings()
        self._start_request(task, self._composer.prompt.text)

    async def _offer_panel(self, panel: QuestionPanel | PlanReview, *, focus: bool = False) -> None:
        self._panel = panel
        panel.display = False
        await self._composer.mount(panel, before="#command-candidates")
        if self._panel is panel:
            if self._composer.prompt.text and not focus:
                self._show_activity()
            else:
                self._focus_panel(panel)

    def _focus_panel(self, panel: QuestionPanel | PlanReview) -> None:
        self._composer.prompt.menu.display = False
        panel.display = True
        if isinstance(panel, QuestionPanel):
            self.query_one("#prompt-entry").display = False
            panel.show_question(0)
            self._show_activity()
        else:
            panel.choices.focus()
            heading = next(h for h in self.query(PlanHeading) if h.turn_id == panel.plan.turn_id)
            # The review panel reduces the height available to the Transcript.
            self.call_after_refresh(heading.scroll_visible, animate=False, top=True, immediate=True)
            self._show_activity("Ready")

    def _dismiss_panel(self) -> None:
        if self._panel is not None:
            self._panel.remove()
            self._panel = None
            self.query_one("#prompt-entry").display = True
            self._composer.prompt.focus()
            if not self.is_busy or self._manual_compaction == "standalone":
                self._show_activity("Ready")

    @property
    def is_busy(self) -> bool:
        return self._generating or not self._agent.is_idle

    @property
    def is_cleaning_up(self) -> bool:
        return self._cancelling or (self._generating and self._agent.is_idle)

    def action_submit_prompt(self) -> Awaitable[None] | None:
        return self._commands.dispatch(self._composer.prompt.text)

    def command_warning(self, message: str) -> None:
        self.notify(message, severity="warning", markup=False)

    def action_tasks(self, task_id: str | None = None) -> None:
        self.push_screen(TaskPanel(self._agent.tasks, self._stop_task, task_id))

    def show_tasks(self, task_id: str | None = None) -> None:
        self._composer.prompt.clear()
        self.action_tasks(task_id)

    def cancel_task(self, task_id: str) -> None:
        self._composer.prompt.clear()
        self._stop_task(task_id)
        self.notify(f"Stopping {task_id}.")

    def _stop_task(self, task_id: str) -> None:
        self._agent.cancel_task(task_id)
        if isinstance(self._panel, PermissionPanel):
            task = self._panel.request.task
            if task is not None and task.task_id == task_id:
                self._dismiss_panel()
                self._show_activity()

    def show_result(self, result: CommandResult) -> None:
        if not result.keep_draft:
            self.query_one("#prompt", TextArea).clear()
        if result.panel_title is not None:
            self.push_screen(CommandPanel(result.panel_title, result.content))
        else:
            self._follow_transcript()
            self.query_one("#transcript-content", Vertical).mount(Static(result.content, classes="message", markup=False))

    def open_menu(self, menu: Literal["memory", "session"]) -> None:
        self.query_one("#prompt", TextArea).clear()
        if menu == "memory":
            self.push_screen(MemoryMenu(self._agent))
        else:
            self.push_screen(SessionMenu(self._agent.session, ReadOnlyHistory), self._select_session)

    def _update_plan_headings(self) -> None:
        pending = self._agent.pending_plan if self._after_compaction is None else None
        for heading in self.query(PlanHeading):
            current = pending is not None and pending.turn_id == heading.turn_id
            heading.set_pending(current)

    async def on_plan_heading_implement(self, event: PlanHeading.Implement) -> None:
        pending = self._agent.pending_plan
        if pending is None or event.heading.turn_id != pending.turn_id:
            return
        if isinstance(self._panel, PlanReview):
            self._focus_panel(self._panel)
        elif not self.is_busy or (self._manual_compaction == "standalone" and not self._cancelling):
            await self._offer_panel(PlanReview(pending), focus=True)
        else:
            self.command_warning("Wait for the current Turn to finish before reviewing the plan.")

    def switch_agent_mode(self, mode: AgentMode, task: str) -> None:
        try:
            self._agent.switch_mode(mode)
        except SessionChanged as error:
            self.command_warning(str(error))
            return
        self._composer.update_modes()
        if mode == "work":
            self._dismiss_panel()
        self._update_plan_headings()
        if task.strip():
            self.submit_task(task)
            return
        self.query_one("#prompt", TextArea).clear()
        if self._agent.mode == "work":
            self.notify("Work Mode. Submit a new task to implement changes.")

    def show_model_menu(self) -> None:
        def choose_model(model: str | None) -> None:
            if model is None:
                return

            def choose_effort(effort: ReasoningEffort | None) -> None:
                if effort is not None:
                    self.switch_model(model, effort)

            self.push_screen(ReasoningEffortMenu(model, self._agent.reasoning_effort), choose_effort)

        self._composer.prompt.clear()
        self.push_screen(ChoiceMenu("Base model (1/2)", self.model, self._agent.model_choices), choose_model)

    def switch_model(self, model: str, effort: ReasoningEffort | None = None) -> None:
        self._agent.switch_model(model, effort)
        self._composer.prompt.clear()
        self._composer.update_budget()
        self.query_one("#startup-model", Static).update(model)
        active = self._agent.skill_model(model)
        message = f"Base model: {model} · Reasoning effort: {self._agent.reasoning_effort}."
        if active != model:
            message += f" Active Skill uses {active}."
        self.notify(message, markup=False)

    def show_permission_mode(self) -> None:
        def choose(mode: PermissionMode | None) -> None:
            if mode is not None:
                self.switch_permission_mode(mode)

        self._composer.prompt.clear()
        self.push_screen(PermissionModeMenu(self._agent.permission_mode), choose)

    def switch_permission_mode(self, mode: PermissionMode) -> None:
        self._agent.switch_permission_mode(mode)
        self.query_one("#prompt", TextArea).clear()
        self._composer.update_modes()
        if mode == "bypassPermissions":
            self.command_warning(
                "Permission mode set to bypassPermissions. Prompts are bypassed. Dangerous commands remain blocked."
            )
        else:
            self.notify(f"Permission mode set to {mode}.", markup=False)

    def queue_compaction(self, focus: str) -> None:
        self.query_one("#prompt", TextArea).clear()
        if self._manual_compaction == "queued":
            self.notify("Compaction already queued.")
        elif self._manual_compaction == "finished":
            self.notify("Compaction already requested for this Turn.")
        elif self._manual_compaction in {"running", "standalone"} or not self._agent.queue_compaction(focus):
            self.notify("Compaction already in progress.")
        else:
            self._manual_compaction = "queued"
            self._show_activity()

    def submit_task(self, text: str, *, kind: TaskKind = "reply") -> None:
        self._dismiss_panel()
        prompt = self.query_one("#prompt", TextArea)
        draft = prompt.text
        prompt.clear()
        self._start_request(text, draft, kind=kind)

    def _start_request(self, text: str | None, draft: str, *, kind: TaskKind = "reply") -> None:
        self._generating = True
        self._composer.start()
        self._run_request(text, draft, kind=kind)

    async def new_session(self) -> None:
        await self._select_session("new")

    def _confirm_session_change(self, selected: Selection | PlanApproval) -> None:
        async def choose(confirmed: bool | None) -> None:
            if isinstance(selected, PlanApproval):
                if confirmed:
                    await self._implement_plan(selected)
                else:
                    self._update_plan_headings()
                    await self._offer_panel(PlanReview(selected.plan), focus=True)
            elif confirmed:
                await self._select_session(selected)

        self.push_screen(ConfirmSessionChange(self._agent.tasks, delete=selected == "delete"), choose)

    async def _select_session(self, selected: Selection) -> None:
        prompt = self.query_one("#prompt", TextArea)
        prompt.focus()
        if selected is None:
            return
        if self._agent.tasks.active:
            self._confirm_session_change(selected)
            return
        self._dismiss_panel()
        try:
            previous = self._agent.session
            turns = self._agent.switch_session(selected.meta.id if isinstance(selected, Session) else None)
            if selected == "delete":
                previous.delete()
        except SessionChanged as error:
            self.command_warning(str(error))
            return
        prompt.load_text("")
        await self._show_session(turns)

    async def _show_session(self, turns: list[SavedTurn]) -> None:
        if self._custom_registry is None:
            self._commands.registry = create_command_registry(self._agent.skills)
        self._composer.update_modes()
        self._composer.update_budget(self._composer.prompt.text)
        content = self.query_one("#transcript-content", Vertical)
        await content.remove_children([child for child in content.children if child.id != "startup"])
        for warning in self._agent.startup_warnings:
            await content.mount(Static(warning, classes="startup-warning", markup=False))
        await _show_history(content, turns, self._agent.session.recovery)
        if gap := self._agent.session.resume_gap:
            await content.mount(Static(f"Resumed session · Last active {gap} ago", classes="turn-outcome", markup=False))
        self.query_one(TranscriptScroll).anchor()

    def action_cancel_or_quit(self) -> None:
        if not self._generating:
            self.exit()
        elif not self._cancelling:
            self._cancelling = True
            self._composer.show_cancellation()
            self._agent.cancel()
            if self._after_compaction is not None:
                self._after_compaction = None
                self._update_plan_headings()
            self._dismiss_panel()

    def _follow_transcript(self) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        if transcript.is_vertical_scroll_end:
            # Scrolling past the bottom can release Textual's anchor as well.
            transcript.anchor()

    def _show_activity(self, action: str | ToolCallView = "Working…") -> None:
        if self._cancelling or isinstance(self._panel, PermissionPanel):
            return
        if isinstance(self._panel, QuestionPanel):
            action = "Waiting for answers…" if self._panel.display else "Tab to answer questions"
            if self._manual_compaction == "queued":
                action += " · Compaction queued…"
        elif self._after_compaction is not None:
            action = "Implementation queued · Compacting context…"
        elif isinstance(self._panel, PlanReview) and not self._panel.display:
            action = "Tab to review plan"
            if self._manual_compaction == "standalone":
                action += " · Compacting context…"
        elif self._manual_compaction == "standalone":
            action = "Compacting context…"
        elif self._manual_compaction == "queued":
            action = "Compaction queued…"
        self._composer.show_action(action, can_escape=self._panel is None)

    @work(name="request", description="Show Agent activity")
    async def _run_request(self, text: str | None, draft: str, *, kind: TaskKind) -> None:
        if kind == "compact":
            assert text is not None
            operation = self._show_compaction(text)
        else:
            operation = self._show_reply(text, draft, kind=kind)
        task = self._activity_task = asyncio.create_task(operation)
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # Textual also cancels workers on exit. Forward cancellation once so
            # exiting during an existing cancellation cannot interrupt cleanup.
            self._agent.cancel()
            if not task.cancelling():
                task.cancel()
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    pass
            task.result()
            raise
        finally:
            self._activity_task = None
            self._generating = False
            self._cancelling = False
            self._manual_compaction = None
            if self.is_running:
                self._composer.stop()
                if isinstance(self._panel, PlanReview):
                    self._show_activity("Ready")
                else:
                    self._dismiss_panel()
                self._composer.update_budget(self.query_one("#prompt", TextArea).text)
        # The stream includes any independent compaction after TurnFinished.
        if self.is_running and self._after_compaction is not None:
            approval = self._after_compaction
            self._after_compaction = None
            await self._implement_plan(approval)

    async def _show_compaction(self, focus: str) -> None:
        try:
            stream = self._agent.compact(focus)
        except SessionChanged as error:
            self.notify(str(error), severity="warning", markup=False)
            return
        async with aclosing(stream) as events:
            if self._cancelling:
                self._agent.cancel()
            async for event in events:
                if isinstance(event, (CompactionStarted, CompactionFinished)) and self.is_running:
                    await self._show_compaction_event(event)

    async def _show_compaction_event(self, event: CompactionStarted | CompactionFinished) -> None:
        if isinstance(event, CompactionStarted):
            if event.turn_id is None:
                self._manual_compaction = "standalone"
            elif self._manual_compaction == "queued":
                self._manual_compaction = "running"
            self._show_activity("Compacting context…")
            return
        if self._manual_compaction is not None:
            self._manual_compaction = "finished"
        self._show_activity("Working…")
        message = _compaction_message(event)
        async with self.query_one(TranscriptScroll).preserve_reading_position():
            self._follow_transcript()
            await self.query_one("#transcript-content", Vertical).mount(
                Static(message, classes="turn-outcome", markup=False),
            )

    async def _show_reply(self, user_input: str | None, draft: str, *, kind: TaskKind) -> None:
        transcript = self.query_one("#transcript-content", Vertical)
        user = UserMessage(user_input) if user_input is not None else None
        reply: ReplyMessage | None = None
        text = ""
        thinking_text = ""
        thinking: Static | None = None
        thinking_control: Collapsible | None = None
        thinking_controls: list[Collapsible] = []
        current_step: int | None = None
        question_key: tuple[int | None, str] | None = None
        running_tools: dict[tuple[int | None, int | None, str], ToolCallView] = {}
        outcome: TurnReason | None = None
        terminal_reason: TurnReason | None = None

        async def show_outcome(elapsed: float | None = None) -> None:
            if outcome is not None and self.is_running:
                if elapsed is None:
                    elapsed = self._composer.elapsed
                self._follow_transcript()
                await _show_outcome(transcript, outcome, elapsed)

        async def current_reply() -> ReplyMessage:
            nonlocal reply
            if reply is None:
                reply = ReplyMessage()
                await transcript.mount(reply)
            return reply

        async def show(event: AgentEvent) -> None:
            if not self.is_running or isinstance(event, StepCacheUsage):
                return
            if isinstance(event, (CompactionStarted, CompactionFinished)):
                await self._show_compaction_event(event)
            elif isinstance(event, (TextDelta, PlanDelta, ReplyCompleted, PlanCompleted)):
                # Finish displaying the returned text before forwarding cancellation.
                rendering = asyncio.create_task(render_event(event))
                try:
                    await asyncio.shield(rendering)
                except asyncio.CancelledError:
                    await rendering
                    raise
            else:
                await render_event(event)

        async def render_event(event: AgentEvent) -> None:
            async with self.query_one(TranscriptScroll).preserve_reading_position():
                await show_event(event)

        async def show_event(event: AgentEvent) -> None:
            nonlocal reply, text, thinking, thinking_text, thinking_control, current_step, outcome, terminal_reason
            nonlocal question_key
            self._follow_transcript()
            if event.step is not None and event.step != current_step:
                current_step = event.step
                reply, text = None, ""
                thinking, thinking_text, thinking_control = None, "", None
            if isinstance(event, MCPWaitChanged):
                self._show_activity("Waiting for MCP…" if event.waiting else "Working…")
            elif isinstance(event, CompactionUsage) and event.skill is not None:
                await transcript.mount(Static(_skill_summary_usage(event), classes="turn-outcome", markup=False))
            elif isinstance(event, (TextDelta, ReplyCompleted)):
                if isinstance(event, TextDelta):
                    text += event.text
                    if event.text.strip():
                        self._show_activity("Writing reply…")
                elif event.text:
                    text = event.text
                if text.strip():
                    step_reply = await current_reply()
                    await step_reply.update(text)
            elif isinstance(event, PlanDelta):
                self._show_activity("Writing plan…")
                step_reply = await current_reply()
                await step_reply.append_plan(event.call_id, event.text)
            elif isinstance(event, PlanCompleted):
                step_reply = await current_reply()
                await step_reply.mark_plan(event.turn_id, event.text, event.surrounding)
                self._update_plan_headings()
            elif isinstance(event, ThinkingDelta) and event.text:
                thinking_text += event.text
                if event.text.strip():
                    self._show_activity("Thinking…")
                if thinking is None:
                    if not thinking_text.strip():
                        return
                    thinking = Static(thinking_text, classes="thinking-content", markup=False)
                    thinking_control = ThinkingView(
                        thinking, title="Thinking", collapsed=True,
                        collapsed_symbol="+", expanded_symbol="-", classes="thinking",
                    )
                    thinking_controls.append(thinking_control)
                    await transcript.mount(
                        thinking_control, after=user if event.step in {None, 1} else None,
                    )
                else:
                    thinking.update(thinking_text)
            elif isinstance(event, PermissionRequested):
                if event.task and self._agent.tasks.all[event.task.task_id].status != "running":
                    return
                if not self._cancelling:
                    panel = self._panel = PermissionPanel(event)
                    await self._composer.show_permission_request(panel)
                    if self._panel is panel:
                        panel.choices.focus()
            elif isinstance(event, UserInputRequested):
                if not self._cancelling:
                    question_key = event.step, event.call_id
                    await self._offer_panel(QuestionPanel(event.request))
            elif isinstance(event, ToolStarted):
                if event.name == RequestPlanApprovalTool.name:
                    return
                view = ToolCallView(event.name, event.arguments)
                running_tools[event.turn_id, event.step, event.call_id] = view
                await transcript.mount(view)
                self._show_activity(view)
                reply = None
                text = ""
            elif isinstance(event, ToolFinished):
                if event.name == RequestPlanApprovalTool.name:
                    if event.result.status != "success":
                        await transcript.mount(_plan_failure(event.result))
                        self._show_activity("Working…")
                    return
                if isinstance(self._panel, QuestionPanel) and question_key == (event.step, event.call_id):
                    self._dismiss_panel()
                    question_key = None
                key = (event.turn_id, event.step, event.call_id)
                finished = running_tools.pop(key, None)
                if finished is None:
                    finished = ToolCallView(event.name, event.arguments, running=False)
                    await transcript.mount(finished)
                finished.finish(event.result, event.duration_seconds)
                self._show_activity(next(reversed(running_tools.values()), "Working…"))
                reply = None
                text = ""
            elif isinstance(event, TaskNotification):
                await transcript.mount(_task_card(event))
            elif isinstance(event, AgentNotification):
                await transcript.mount(Static(event.message, classes="turn-status", markup=False))
            elif isinstance(event, AgentFailed):
                outcome = "failed"
                message = str(event.error) if isinstance(event.error, IncompleteReplyError) else f"Request failed: {event.error}"
                await transcript.mount(Static(message, classes="turn-status", markup=False))
            elif isinstance(event, TurnFinished):
                terminal_reason = event.reason
                outcome = event.reason
                await show_outcome(event.duration_seconds)
                pending = self._agent.pending_plan
                if pending is not None and pending.turn_id == event.turn_id and not self._cancelling:
                    await self._offer_panel(PlanReview(pending))

        try:
            self._follow_transcript()
            if user is not None:
                await transcript.mount(user)
            if self._cancelling:
                raise asyncio.CancelledError
            try:
                skill = kind if isinstance(kind, ActivateSkill) else None
                events = self._agent.stream_reply(user_input, skill=skill)
            except SessionChanged as error:
                if user is not None:
                    await user.remove()
                    self.query_one("#prompt", TextArea).load_text(draft)
                self.notify(str(error), severity="warning", markup=False)
                return
            async with aclosing(events):
                while True:
                    try:
                        event = await anext(events)
                    except StopAsyncIteration:
                        break
                    try:
                        await show(event)
                    except asyncio.CancelledError:
                        self._agent.cancel()
                        # Keep consuming actual cleanup results when display
                        # code was cancelled. The Agent owns their production.
                        async for remaining in events:
                            await show(remaining)
                        raise
            if outcome == "cancelled":
                raise asyncio.CancelledError
            if outcome is None:
                outcome = "completed"
        except asyncio.CancelledError:
            if terminal_reason in {None, "cancelled"}:
                outcome = "cancelled"
                for view in running_tools.values():
                    view.cancel()
                raise
        finally:
            for control in thinking_controls:
                control.title = "Thoughts"
            if terminal_reason is None:
                await show_outcome()

    async def on_unmount(self) -> None:
        try:
            # Textual already cancelled these workers; let stream cleanup finish.
            for worker in self.workers:
                try:
                    await worker.wait()
                except WorkerCancelled:
                    pass
        finally:
            await self._agent.aclose()
