"""Full-screen text chat displaying the Agent's Turn events."""

import asyncio
from contextlib import aclosing
from importlib.metadata import version
import json
from math import cos, tau
from pathlib import Path
from time import monotonic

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

from replux.events import (
    AgentEvent, AgentFailed, AgentNotification, CompactionFinished, CompactionStarted, MCPWaitChanged,
    PermissionRequested, PlanCompleted, ReplyCompleted, StepCacheUsage, TextDelta, ThinkingDelta, ToolFinished,
    ToolStarted, TurnFinished, TurnReason,
)
from replux.llm import IncompleteReplyError, LLMClient
from replux.memory_menu import MemoryMenu
from replux.permission_panel import PermissionPanel
from replux.permissions import PERMISSION_MODES, PermissionMode, validate_permission_mode
from replux.plan import PlanDelivery, parse_plan
from replux.tools import ToolResult
from replux.reply import ReplyMessage, plan_display_text
from replux.session_history import Recovery
from replux.session_menu import Selection, SessionMenu
from replux.sessions import SavedTurn, Session, SessionChanged
from replux.transcript import ThinScrollBarRender, TranscriptScroll


SPARK_LOGO = "\n".join((
    "     ▄█▄     ",
    "  ▄▄█████▄▄  ",
    "████  █  ████",
    "  ▀▀█████▀▀  ",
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
    "compact_context": ("Request compaction", "Requesting compaction…"),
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


async def _show_history(content: Vertical, turns: list[SavedTurn], recovery: Recovery) -> None:
    async def show_notes(turn_id: int, step: int | None) -> None:
        for note in recovery.notes.get((turn_id, step), ()):
            if isinstance(note, CompactionFinished):
                await content.mount(Static(_compaction_message(note), classes="turn-outcome", markup=False))
            else:
                await content.mount(Static(note, classes="turn-status", markup=False))

    await show_notes(0, None)
    for turn in turns:
        await content.mount(UserMessage(turn.user_input))
        await show_notes(turn.turn_id, 0)
        plan_mode = turn.mode == "plan"
        plan = parse_plan(turn.reply) if plan_mode and turn.reason == "completed" else PlanDelivery()
        for step in turn.steps:
            if step.thinking.strip():
                await content.mount(ThinkingView(
                    Static(step.thinking, classes="thinking-content", markup=False),
                    title="Thoughts", collapsed=True, collapsed_symbol="+", expanded_symbol="-", classes="thinking",
                ))
            text = plan_display_text(step.text, complete=True) if plan_mode else step.text
            if text.strip():
                reply = ReplyMessage()
                await content.mount(reply)
                await reply.update(text)
                if not step.calls and plan.text is not None:
                    reply.mark_plan()
            for call, saved in step.pairs():
                view = ToolCallView(call.name, call.arguments, running=False)
                await content.mount(view)
                view.finish(saved.display, saved.duration_seconds)
            await show_notes(turn.turn_id, step.step)
        if notice := turn.error or plan.notice:
            await content.mount(Static(notice, classes="turn-status", markup=False))
        if turn.duration_seconds is not None:
            await _show_outcome(content, turn.reason, turn.duration_seconds)
        await show_notes(turn.turn_id, None)
    if recovery.invalid or recovery.unknown or recovery.interrupted:
        report = (
            f"Recovered {len(turns)} Turn{'s' if len(turns) != 1 else ''} · "
            f"{recovery.invalid} invalid record{'s' if recovery.invalid != 1 else ''} · "
            f"{recovery.unknown} unknown call{'s' if recovery.unknown != 1 else ''}"
        )
        await content.mount(Static(report, classes="turn-status", markup=False))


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
        self.query_one(".tool-preview", Static).update(f"└ {_tool_summary(self._tool_name, result)}")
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
    key = "command" if name == "run_command" else "pattern" if name in {"find_files", "search_content"} else "path"
    target = values.get(key)
    title = f"{action} {target}" if isinstance(target, str) else action
    scope_key = "cwd" if name == "run_command" else "path"
    scope = values.get(scope_key)
    if not isinstance(scope, str) and result is not None:
        scope = result.details.get(scope_key)
    if key != "path" and isinstance(scope, str):
        title += f" in {scope}"
    return " ".join(title.split())


def _tool_summary(name: str, result: ToolResult) -> str:
    fallback = f"Failed ({result.error_code})" if result.status == "error" else _TOOL_STATUS_LABELS[result.status]
    summary = next((line.strip() for line in result.output.splitlines() if line.strip()), fallback)
    if result.status == "error" and result.error_code is not None and result.output.strip():
        reason = result.error_code.replace("_", " ").capitalize()
        if not summary.casefold().startswith(reason.casefold()):
            summary = f"{reason} · {summary}"
    details = result.details
    if result.status == "success":
        if name == "read_file":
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


class Prompt(TextArea):
    def on_mount(self) -> None:
        setattr(self.vertical_scrollbar, "renderer", ThinScrollBarRender)

    async def on_key(self, event: Key) -> None:
        if event.key in {"enter", "ctrl+j"}:
            # Keep submission and newlines ordered with typing and paste events.
            event.stop()
            event.prevent_default()
            if event.key == "enter":
                await self.run_action("app.submit_prompt")
            else:
                self.replace("\n", *self.selection, maintain_selection_offset=False)


def _token_count(tokens: int) -> str:
    if tokens < 1000:
        return str(tokens)
    return f"{tokens / 1000:.1f}".removesuffix(".0") + "k"


class TurnActivity(Horizontal):
    """Show one local clock and animation for the whole Turn, including cleanup."""

    def __init__(self, agent: LLMClient) -> None:
        super().__init__(id="activity")
        self._agent = agent
        self._started_at: float | None = None
        self._timer: Timer | None = None
        self._frame = 0

    def compose(self) -> ComposeResult:
        yield Static("", id="activity-dot", markup=False)
        yield Static("Ready", id="status", markup=False)
        yield Static("", id="context-budget", markup=False)
        yield Static(f"{self._agent.mode.title()} Mode", id="mode", markup=False)
        yield Static(
            self._agent.permission_mode,
            id="permission-mode",
            classes="warning" if self._agent.permission_mode == "bypassPermissions" else "",
            markup=False,
        )
        yield Static("", id="activity-time", markup=False)
        yield Static("Ctrl+C to cancel", id="activity-hint", markup=False)

    def set_permission_mode(self, mode: PermissionMode) -> None:
        indicator = self.query_one("#permission-mode", Static)
        indicator.update(mode)
        indicator.set_class(mode == "bypassPermissions", "warning")

    def on_mount(self) -> None:
        self.stop()
        self.update_budget()

    def on_resize(self, event: Resize) -> None:
        self.set_class(event.size.width < 100, "narrow")

    def update_budget(self, draft: str = "") -> None:
        budget = self._agent.context_budget(draft)
        text = f"Context ~{_token_count(budget.input_tokens)} / {_token_count(budget.context_window)}"
        indicator = self.query_one("#context-budget", Static)
        if text != indicator.content:
            indicator.update(text)

    @property
    def elapsed(self) -> float:
        assert self._started_at is not None
        return monotonic() - self._started_at

    def start(self) -> None:
        self.add_class("busy")
        self._started_at = monotonic()
        self._frame = 0
        for selector in ("#activity-dot", "#activity-time", "#activity-hint"):
            self.query_one(selector).display = True
        self.show_action("Working…")
        self._tick()
        self._timer = self.set_interval(0.1, self._tick)

    def show_action(self, action: str) -> None:
        self.query_one("#status", Static).update(action)

    def _tick(self) -> None:
        if not self._agent.is_idle:
            self.update_budget()
        self.query_one("#activity-dot", Static).update("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[self._frame % 10])
        self._frame += 1
        self.query_one("#activity-time", Static).update(f"{self.elapsed:.1f}s")

    def stop(self) -> None:
        self.remove_class("busy")
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self._started_at = None
        self.show_action("Ready")
        for selector in ("#activity-dot", "#activity-time", "#activity-hint"):
            self.query_one(selector).display = False


class RepluxApp(App[None]):
    TITLE = "Replux"
    BINDINGS = [Binding("ctrl+c", "cancel_or_quit", "Cancel / Quit", priority=True)]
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
    #prompt-entry { height: auto; border-top: solid $foreground 20%; padding: 0 2; }
    #prompt-marker { width: 2; height: 1; }
    #prompt { width: 1fr; height: auto; min-height: 1; max-height: 8; border: none; padding: 0; }
    #activity { height: 1; padding: 0 2; color: $text-muted; }
    #activity-dot { width: 2; color: #c6b8eb; }
    #status { width: 1fr; height: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #context-budget, #mode, #permission-mode, #activity-time, #activity-hint { width: auto; margin-left: 2; height: 1; }
    #activity.narrow.busy { height: 2; }
    #activity.narrow.busy #context-budget { dock: bottom; margin-left: 0; }
    #permission-mode.warning { color: $warning; text-style: bold; }
    #transcript { height: 1fr; padding: 1 2; }
    #transcript-content { height: auto; min-height: 100%; }
    #startup { height: 5; }
    #startup-logo { width: 13; height: 5; margin-right: 3; color: #c6b8eb; text-wrap: nowrap; }
    #startup-info { width: 1fr; height: 3; margin-top: 1; }
    #startup-info Static { height: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #startup-model, #startup-directory { color: $text-muted; }
    .startup-warning { height: 1; color: $warning; text-wrap: nowrap; text-overflow: ellipsis; }
    .message { height: auto; margin-top: 1; color: $foreground; }
    .message-marker { width: 2; height: 1; }
    .plan-message > .message-marker { width: 6; color: #c6b8eb; }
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
    .tool-preview, .tool-details { color: $text-muted; }
    .tool-details { display: none; height: auto; margin-left: 2; }
    .tool-call.failed .tool-status, .tool-call.failed .tool-preview { color: $error; }
    .tool-log { height: auto; }
    """

    def __init__(self, agent: LLMClient, *, model: str) -> None:
        super().__init__()
        self._agent = agent
        self._model = model
        self._generating = False
        self._cancelling = False
        self._compaction_queued = False
        self._activity_task: asyncio.Task[None] | None = None
        self._permission_panel: PermissionPanel | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="composer"):
            yield TurnActivity(self._agent)
            with Horizontal(id="prompt-entry"):
                yield Static("›", id="prompt-marker", markup=False)
                yield Prompt(placeholder="Enter to send, Ctrl+J for a new line", id="prompt")
        directory = Path.cwd()
        home = Path.home()
        display_directory = str(Path("~") / directory.relative_to(home)) if directory.is_relative_to(home) else str(directory)
        with TranscriptScroll(id="transcript"):
            with Vertical(id="transcript-content"):
                with Horizontal(id="startup"):
                    yield Static(SPARK_LOGO, id="startup-logo", markup=False)
                    with Vertical(id="startup-info"):
                        yield Static(f"[bold]Replux[/bold] [dim]v{version('replux')}[/dim]", id="startup-title")
                        yield Static(self._model, id="startup-model", markup=False)
                        yield Static(display_directory, id="startup-directory", markup=False)
                for warning in self._agent.startup_warnings:
                    yield Static(warning, classes="startup-warning", markup=False)

    def on_mount(self) -> None:
        self.query_one("#transcript", VerticalScroll).anchor()
        self.query_one("#prompt", TextArea).focus()
        self._agent.start()
        self._agent.start_memory_updates(self._memory_updated)
        if self._agent.mcp_servers:
            self._show_discovered_budget()

    def _memory_updated(self, error: str) -> None:
        if error:
            self.notify(error, severity="warning")
        if isinstance(self.screen, MemoryMenu):
            self.screen.reload_memories()

    @work
    async def _show_discovered_budget(self) -> None:
        await self._agent.wait_for_mcp()
        if self.is_running and not self._generating:
            self.query_one(TurnActivity).update_budget(self.query_one("#prompt", TextArea).text)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if not self._generating:
            self.query_one(TurnActivity).update_budget(event.text_area.text)

    def on_key(self, event: Key) -> None:
        panel = self._permission_panel
        if panel is None:
            return
        if self.focused is panel.choices and event.key == "pageup":
            self.query_one(TranscriptScroll).scroll_page_up()
        elif self.focused is panel.choices and event.key == "pagedown":
            self.query_one(TranscriptScroll).scroll_page_down()
        elif event.key == "escape" or event.key.isdecimal():
            index = panel.request.allowed_decisions.index("deny") if event.key == "escape" else int(event.key) - 1
            if 0 <= index < panel.choices.option_count:
                panel.choices.highlighted = index
                panel.choices.action_select()
        else:
            return
        event.stop()
        event.prevent_default()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        panel = self._permission_panel
        if panel is not None and event.option_list is panel.choices:
            request = panel.request
            self._agent.resolve_permission(request.request_id, request.allowed_decisions[event.option_index])
            self._dismiss_permission()
            self._show_activity("Working…")

    def _dismiss_permission(self) -> None:
        if self._permission_panel is not None:
            self._permission_panel.remove()
            self._permission_panel = None
            self.query_one("#prompt-entry").display = True
            self.query_one("#prompt", TextArea).focus()

    def _mcp_report(self, command: str) -> str:
        servers = self._agent.mcp_servers
        parts = command.split(maxsplit=2)
        if len(parts) == 1:
            if not servers:
                return "No MCP servers configured."
            lines = []
            for name, status in servers.items():
                line = (
                    f"{name} ({status.transport}) {status.state} · "
                    f"{len(status.tools)} available, {len(status.loaded)} loaded"
                )
                if status.error:
                    line += f" · {status.error}"
                if status.tool_errors:
                    line += f" · {len(status.tool_errors)} skipped (see /mcp tools {name})"
                lines.append(line)
            return "\n".join(lines)
        if len(parts) != 3 or parts[1] not in {"tools", "reconnect"}:
            return "Usage: /mcp, /mcp tools <server> or /mcp reconnect <server>"
        name = parts[2]
        if parts[1] == "reconnect":
            try:
                self._agent.reconnect_mcp(name)
            except ValueError as error:
                return str(error)
            return f"Reconnecting to {name}…"
        if name not in servers:
            return f"Unknown MCP server: {name}"
        status = servers[name]
        if not status.tools and not status.tool_errors:
            return f"{name} ({status.state}) · {status.error or 'No tools available.'}"
        lines = [f"{name} tools"]
        for tool in status.tools:
            lines.append(f"  {tool} ({'loaded' if tool in status.loaded else 'not loaded'})")
        lines.extend(f"  Skipped {reason}" for reason in status.tool_errors)
        return "\n".join(lines)

    def action_submit_prompt(self) -> None:
        prompt = self.query_one("#prompt", TextArea)
        user_input = prompt.text
        command = user_input.strip()
        if command in {"/memory", "/session"}:
            if self._generating or not self._agent.is_idle:
                self.notify(f"Wait for the active Turn to finish before using {command}.", severity="warning")
                return
            prompt.clear()
            if command == "/memory":
                self.push_screen(MemoryMenu(self._agent))
            else:
                self.push_screen(SessionMenu(self._agent.session, ReadOnlyHistory), self._select_session)
            return
        if command in {"/plan", "/work"}:
            if self._generating or not self._agent.is_idle:
                self.notify("Cancel the active Turn and wait for cleanup before switching modes.", severity="warning")
                return
            try:
                self._agent.switch_mode("plan" if command == "/plan" else "work")
            except SessionChanged as error:
                self.notify(str(error), severity="warning")
                return
            prompt.clear()
            self.query_one("#mode", Static).update(f"{self._agent.mode.title()} Mode")
            if self._agent.mode == "work":
                self.notify("Work Mode. Submit a new task to implement changes.")
            return
        parts = command.split()
        if parts and parts[0] == "/mcp":
            if self._generating or not self._agent.is_idle:
                self.notify("Cancel the active Turn and wait for cleanup before using /mcp.", severity="warning")
                return
            prompt.clear()
            self._follow_transcript()
            self.query_one("#transcript-content", Vertical).mount(
                Static(self._mcp_report(command), classes="message", markup=False),
            )
            return
        if parts and parts[0] == "/permission":
            if self._generating or not self._agent.is_idle:
                self.notify(
                    "Cancel the active Turn and wait for cleanup before switching permission modes.",
                    severity="warning",
                    markup=False,
                )
                return
            if len(parts) == 1:
                prompt.clear()
                self.notify(
                    f"Permission mode: {self._agent.permission_mode}. "
                    f"Available modes: {', '.join(PERMISSION_MODES)}.",
                    markup=False,
                )
                return
            if len(parts) != 2:
                self.notify(
                    f"Usage: /permission [{'|'.join(PERMISSION_MODES)}]",
                    severity="warning",
                    markup=False,
                )
                return
            try:
                target = validate_permission_mode(parts[1])
            except ValueError:
                self.notify(
                    f"Unknown permission mode: {parts[1]}. "
                    f"Available modes: {', '.join(PERMISSION_MODES)}.",
                    severity="error",
                    markup=False,
                )
                return
            self._agent.switch_permission_mode(target)
            prompt.clear()
            self.query_one(TurnActivity).set_permission_mode(self._agent.permission_mode)
            if self._agent.permission_mode == "bypassPermissions":
                self.notify(
                    "Permission mode set to bypassPermissions. Prompts are bypassed; dangerous commands remain blocked.",
                    severity="warning",
                    markup=False,
                )
            else:
                self.notify(f"Permission mode set to {self._agent.permission_mode}.", markup=False)
            return
        if not parts or self._cancelling:
            return
        compact = parts[0] == "/compact"
        text = command.removeprefix("/compact").strip() if compact else user_input
        if self._generating or not self._agent.is_idle:
            if compact and not self._agent.is_idle:
                prompt.clear()
                if self._agent.queue_compaction(text):
                    self._compaction_queued = True
                    self.query_one(TurnActivity).show_action("Compaction queued…")
                else:
                    status = "queued" if self._compaction_queued else "in progress"
                    self.notify(f"Compaction already {status}.")
            return
        self._generating = True
        prompt.clear()
        self.query_one(TurnActivity).start()
        self._run_request(text, compact=compact)

    async def _select_session(self, selected: Selection) -> None:
        prompt = self.query_one("#prompt", TextArea)
        prompt.focus()
        if selected is None:
            return
        turns = self._agent.switch_session(None if selected == "new" else selected.meta.id)
        prompt.load_text("")
        self.query_one("#mode", Static).update("Work Mode")
        activity = self.query_one(TurnActivity)
        activity.set_permission_mode(self._agent.permission_mode)
        activity.update_budget()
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
            self.query_one(TurnActivity).show_action("Cancelling…")
            self._agent.cancel()
            self._dismiss_permission()

    def _follow_transcript(self) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        if transcript.is_vertical_scroll_end:
            # Scrolling past the bottom can release Textual's anchor as well.
            transcript.anchor()

    def _show_activity(self, action: str) -> None:
        if not self._cancelling and self._permission_panel is None:
            self.query_one(TurnActivity).show_action("Compaction queued…" if self._compaction_queued else action)

    @work(name="request", description="Show Agent activity")
    async def _run_request(self, text: str, *, compact: bool = False) -> None:
        operation = self._show_compaction(text) if compact else self._show_reply(text)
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
            self._compaction_queued = False
            if self.is_running:
                self._dismiss_permission()
                activity = self.query_one(TurnActivity)
                activity.stop()
                activity.update_budget(self.query_one("#prompt", TextArea).text)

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
        self._compaction_queued = False
        if isinstance(event, CompactionStarted):
            self._show_activity("Compacting context…")
            return
        self._show_activity("Working…")
        message = _compaction_message(event)
        async with self.query_one(TranscriptScroll).preserve_reading_position():
            self._follow_transcript()
            await self.query_one("#transcript-content", Vertical).mount(
                Static(message, classes="turn-outcome", markup=False),
            )

    async def _show_reply(self, user_input: str) -> None:
        transcript = self.query_one("#transcript-content", Vertical)
        user = UserMessage(user_input)
        reply: ReplyMessage | None = None
        text = ""
        displayed_text = ""
        thinking_text = ""
        thinking: Static | None = None
        thinking_control: Collapsible | None = None
        thinking_controls: list[Collapsible] = []
        current_step: int | None = None
        tools: dict[tuple[int | None, int | None, str], ToolCallView] = {}
        outcome: TurnReason | None = None
        terminal_reason: TurnReason | None = None
        plan_mode = self._agent.mode == "plan"

        async def show_outcome(elapsed: float | None = None) -> None:
            if outcome is not None and self.is_running:
                if elapsed is None:
                    elapsed = self.query_one(TurnActivity).elapsed
                self._follow_transcript()
                await _show_outcome(transcript, outcome, elapsed)

        async def update_reply(*, complete: bool) -> None:
            nonlocal reply, displayed_text
            display_text = plan_display_text(text, complete=complete) if plan_mode else text
            if reply is None:
                if not display_text.strip():
                    return
                reply = ReplyMessage()
                await transcript.mount(reply)
            elif display_text == displayed_text:
                return
            await reply.update(display_text)
            displayed_text = display_text

        async def show(event: AgentEvent) -> None:
            if not self.is_running or isinstance(event, StepCacheUsage):
                return
            if isinstance(event, (CompactionStarted, CompactionFinished)):
                await self._show_compaction_event(event)
            elif isinstance(event, (TextDelta, ReplyCompleted, PlanCompleted)):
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
            self._follow_transcript()
            if event.step is not None and event.step != current_step:
                await update_reply(complete=True)
                current_step = event.step
                reply, text = None, ""
                thinking, thinking_text, thinking_control = None, "", None
            if isinstance(event, MCPWaitChanged):
                self._show_activity("Waiting for MCP…" if event.waiting else "Working…")
            elif isinstance(event, TextDelta):
                text += event.text
                if event.text.strip():
                    self._show_activity("Writing reply…")
                await update_reply(complete=False)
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
                if not self._cancelling:
                    panel = self._permission_panel = PermissionPanel(event)
                    self.query_one("#prompt-entry").display = False
                    self.query_one(TurnActivity).show_action("Waiting for permission…")
                    await self.query_one("#composer").mount(panel)
                    if self._permission_panel is panel:
                        panel.choices.focus()
            elif isinstance(event, ToolStarted):
                await update_reply(complete=True)
                view = ToolCallView(event.name, event.arguments)
                tools[event.turn_id, event.step, event.call_id] = view
                await transcript.mount(view)
                self._show_activity(_tool_title(event.name, event.arguments, ongoing=True))
                reply = None
                text = ""
            elif isinstance(event, ToolFinished):
                await update_reply(complete=True)
                key = (event.turn_id, event.step, event.call_id)
                finished = tools.get(key)
                if finished is None:
                    finished = ToolCallView(event.name, event.arguments, running=False)
                    tools[key] = finished
                    await transcript.mount(finished)
                finished.finish(event.result, event.duration_seconds)
                self._show_activity("Working…")
                reply = None
                text = ""
            elif isinstance(event, (ReplyCompleted, PlanCompleted)):
                if isinstance(event, PlanCompleted):
                    text = event.response_text
                elif event.text:
                    text = event.text
                await update_reply(complete=True)
                if isinstance(event, PlanCompleted):
                    assert reply is not None
                    reply.mark_plan()
            elif isinstance(event, AgentNotification):
                await transcript.mount(Static(event.message, classes="turn-status", markup=False))
            elif isinstance(event, AgentFailed):
                outcome = "failed"
                message = str(event.error) if isinstance(event.error, IncompleteReplyError) else f"Request failed: {event.error}"
                await transcript.mount(Static(message, classes="turn-status", markup=False))
            elif isinstance(event, TurnFinished):
                await update_reply(complete=True)
                terminal_reason = event.reason
                outcome = event.reason
                await show_outcome(event.duration_seconds)

        try:
            self._follow_transcript()
            await transcript.mount(user)
            if self._cancelling:
                raise asyncio.CancelledError
            try:
                events = self._agent.stream_reply(user_input)
            except SessionChanged as error:
                await user.remove()
                self.query_one("#prompt", TextArea).load_text(user_input)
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
                for view in tools.values():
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
