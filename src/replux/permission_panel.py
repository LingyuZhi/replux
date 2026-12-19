"""Inline details and choices for a pending permission request."""

from itertools import islice
import json

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import OptionList, Static

from replux.events import PermissionRequested
from replux.permissions import PermissionResolution


_LABELS: dict[PermissionResolution, str] = {
    "allow_once": "Allow once",
    "allow_session": "Allow for session",
    "allow_always": "Always allow",
    "deny": "Deny",
}


def _argument_preview(arguments: dict[str, object]) -> tuple[str, bool]:
    fields = []
    hidden = False
    for key, value in islice(arguments.items(), 4):
        if isinstance(value, (dict, list)) and value:
            text = "{…}" if isinstance(value, dict) else "[…]"
            hidden = True
        else:
            text = json.dumps(value, ensure_ascii=False)
            if len(text) > 40:
                text = text[:38] + '…"' if isinstance(value, str) else text[:39] + "…"
                hidden = True
        fields.append(f"{key}={text}")
    if remaining := len(arguments) - len(fields):
        fields.append(f"+{remaining} more")
        hidden = True
    return "  ".join(fields) or "No arguments", hidden


class PermissionPanel(Vertical):
    BINDINGS = [Binding("e", "toggle_arguments", "Expand / collapse arguments", show=False)]

    DEFAULT_CSS = """
    PermissionPanel { height: auto; border-top: solid $warning; padding: 0 2; }
    PermissionPanel > VerticalScroll { height: 20vh; min-height: 1; max-height: 8; scrollbar-size: 1 1; }
    PermissionPanel > .task-goal { height: auto; max-height: 3; }
    PermissionPanel > .verification-details { height: auto; max-height: 36vh; }
    PermissionPanel > .mcp-details { min-height: 4; max-height: 5; }
    PermissionPanel > .skill-details { height: auto; max-height: 8; }
    PermissionPanel > .expanded { height: 36vh; max-height: 16; }
    PermissionPanel > .permission-hint { color: $text-muted; }
    """

    def __init__(self, request: PermissionRequested) -> None:
        super().__init__()
        self.request = request
        self._arguments: dict[str, object] = json.loads(request.arguments)
        self._preview: str | None = None
        self._expanded = False
        labels = _LABELS.copy()
        if request.task is not None:
            labels["allow_session"] = "Allow for task"
        choices = (f"{number}. {labels[decision]}" for number, decision in enumerate(request.allowed_decisions, 1))
        self.choices = OptionList(*choices, compact=True)

    def compose(self) -> ComposeResult:
        request = self.request
        if task := request.task:
            yield Static(f"Task: {task.role.name} · {task.task_id}", markup=False)
            with VerticalScroll(classes="task-goal"):
                yield Static(f"Goal: {task.prompt}", markup=False)
        if verification := request.plan_verification:
            with VerticalScroll(classes="verification-details"):
                yield Static(
                    "Plan Mode verification\n"
                    f"Purpose: {verification.purpose}\n"
                    "Impact: Tests and scripts may write caches or other files.\n"
                    f"Directory: {verification.cwd.resolve()}\n"
                    f"Command: {self._arguments['command']}",
                    markup=False,
                )
        elif request.mcp_selection is not None or request.skill_tool is not None:
            headers: tuple[str, ...]
            if request.mcp_selection is not None:
                server, _, original = request.mcp_selection.partition("/")
                headers = (f"Server: {server}  Tool: {original}",)
                details_class = "mcp-details"
            else:
                assert request.skill_tool is not None
                skill_tool = request.skill_tool
                headers = (
                    f"Skill: {skill_tool.skill_name}  Tool: {request.tool_name}",
                    f"Script: {skill_tool.entrypoint} ({skill_tool.script})",
                )
                details_class = "skill-details"
            preview, hidden = _argument_preview(self._arguments)
            if hidden:
                self._preview = preview
            with VerticalScroll(classes=details_class):
                for line in headers:
                    yield Static(line, markup=False)
                yield Static(preview, classes="tool-arguments", markup=False)
                yield Static(f"Reason: {request.reason}", markup=False)
            if "allow_session" in request.allowed_decisions:
                yield Static(
                    f"Session and permanent approvals allow {request.tool_name} with any arguments.", markup=False,
                )
        else:
            with VerticalScroll():
                yield Static(self._builtin_details(), markup=False)
        yield self.choices
        yield Static(self._hint(), classes="permission-hint", markup=False)

    def _hint(self) -> str:
        actions = "↑/↓ select · Enter confirm · Esc deny"
        if self.request.plan_verification is not None or self.request.task is not None:
            return f"{actions} · Shift+Tab scroll"
        if self._preview is None:
            return f"{actions} · PgUp/PgDn history"
        toggle = "collapse" if self._expanded else "expand"
        return f"E {toggle} arguments · Shift+Tab scroll · ↑↓ pick · Enter confirm · Esc deny"

    def action_toggle_arguments(self) -> None:
        if self._preview is None:
            return
        self._expanded = not self._expanded
        text = json.dumps(self._arguments, ensure_ascii=False, indent=2) if self._expanded else self._preview
        self.query_one(".tool-arguments", Static).update(text)
        self.query_one(".permission-hint", Static).update(self._hint())
        details = self.query_one(VerticalScroll)
        details.set_class(self._expanded, "expanded")
        details.scroll_home(animate=False)

    def _builtin_details(self) -> str:
        request = self.request
        arguments = self._arguments
        if request.tool_name in {"find_files", "search_content"}:
            arguments.setdefault("path", ".")
        fields = (
            ("command", "Command"), ("cwd", "Directory"), ("path", "Target"), ("pattern", "Pattern"),
            ("subagent_type", "Role"), ("prompt", "Goal"),
        )
        targets = [f"{label}: {arguments[key]}" for key, label in fields if arguments.get(key) is not None]
        lines = [f"Tool: {request.tool_name}", *(targets or [request.summary]), f"Reason: {request.reason}"]
        if request.suggested_rule is not None and "allow_always" in request.allowed_decisions:
            lines.append(f"Suggested rule: {request.suggested_rule}")
        return "\n".join(lines)
