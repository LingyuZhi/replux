"""Inline details and choices for a pending permission request."""

import json

from textual.app import ComposeResult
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


class PermissionPanel(Vertical):
    DEFAULT_CSS = """
    PermissionPanel { height: auto; border-top: solid $warning; padding: 0 2; }
    PermissionPanel > VerticalScroll { height: 20vh; min-height: 1; max-height: 8; scrollbar-size: 1 1; }
    PermissionPanel > .permission-hint { color: $text-muted; }
    """

    def __init__(self, request: PermissionRequested) -> None:
        super().__init__()
        self.request = request
        choices = (
            f"{number}. {_LABELS[decision]}" for number, decision in enumerate(request.allowed_decisions, 1)
        )
        self.choices = OptionList(*choices, compact=True)

    def compose(self) -> ComposeResult:
        request = self.request
        arguments = json.loads(request.arguments)
        if request.tool_name in {"find_files", "search_content"}:
            arguments.setdefault("path", ".")
        fields = (("command", "Command"), ("cwd", "Directory"), ("path", "Target"), ("pattern", "Pattern"))
        targets = [f"{label}: {arguments[key]}" for key, label in fields if arguments.get(key) is not None]
        lines = [f"Tool: {request.tool_name}", *(targets or [request.summary]), f"Reason: {request.reason}"]
        if request.suggested_rule is not None and "allow_always" in request.allowed_decisions:
            lines.append(f"Suggested rule: {request.suggested_rule}")
        with VerticalScroll():
            yield Static("\n".join(lines), markup=False)
        yield self.choices
        yield Static("↑/↓ select · Enter confirm · Esc deny · PgUp/PgDn history", classes="permission-hint", markup=False)
