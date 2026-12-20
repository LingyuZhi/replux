"""Local keyboard menu for the startup directory's Conversations."""

from collections.abc import Callable
from datetime import datetime
from typing import Literal

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Input, OptionList, Static

from replux.sessions import Session
from replux.tasks import TaskManager


Selection = Session | Literal["new", "delete"] | None


def _title(text: str) -> str:
    return text[:60] + "…" if len(text) > 60 else text


class ConfirmSessionChange(ModalScreen[bool]):
    """Keep the old Conversation on screen until all of its workers have stopped."""

    BINDINGS = [Binding("escape", "stay", "Stay", priority=True)]
    DEFAULT_CSS = """
    ConfirmSessionChange { align: center middle; }
    ConfirmSessionChange > Vertical {
        width: 92%; max-width: 96; height: auto;
        border: round #c6b8eb; background: $surface; padding: 0 1;
    }
    ConfirmSessionChange OptionList { height: auto; margin-top: 1; }
    """

    def __init__(self, tasks: TaskManager, *, delete: bool) -> None:
        super().__init__()
        self.tasks = tasks
        self.delete = delete

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("Leaving this session will stop these background tasks:")
            for task in self.tasks.active:
                request = task.request
                title = _title(" ".join(request.prompt.split()))
                yield Static(f"{request.task_id} · {request.role.name} · {title}", markup=False)
            action = "delete this session" if self.delete else "switch sessions"
            yield OptionList("Stay in this session", f"Stop tasks and {action}", compact=True)

    def action_stay(self) -> None:
        self.dismiss(False)

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_index == 0:
            self.action_stay()
            return
        event.option_list.set_options(["Stopping tasks…"])
        await self.tasks.cancel()
        self.dismiss(True)


class SessionMenu(ModalScreen[Selection]):
    BINDINGS = [
        Binding("escape", "back", "Back", priority=True),
        Binding("tab", "actions", "Actions", priority=True),
    ]
    DEFAULT_CSS = """
    SessionMenu { align: center middle; }
    SessionMenu > Vertical {
        width: 92%; max-width: 100; height: auto; max-height: 90%;
        border: round #c6b8eb; background: $surface; padding: 0 1;
    }
    SessionMenu .heading { text-style: bold; color: #c6b8eb; }
    SessionMenu OptionList { height: auto; max-height: 45vh; margin: 1 0; }
    SessionMenu .hint { color: $text-muted; margin-top: 1; }
    """

    def __init__(self, current: Session, history: Callable[[Session], ModalScreen[None]]) -> None:
        super().__init__()
        self.current = current
        self.history = history
        self.sessions = current.list_sessions()
        self.heading = Static("", classes="heading", markup=False)
        self.choices = OptionList(compact=True)
        self.actions = OptionList(compact=True)
        self.rename = Input(placeholder="New title")
        self.location = Static("", markup=False)
        self.confirm = OptionList("Cancel", "Delete", compact=True)
        self.panels = (self.choices, self.actions, self.rename, self.location, self.confirm)
        self.detail = Static("", markup=False)
        self.hint = Static("", classes="hint", markup=False)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield self.heading
            yield from self.panels
            yield self.detail
            yield self.hint

    def on_mount(self) -> None:
        self._show_sessions()

    def _show(self, panel: Widget, heading: str, hint: str, detail: str = "") -> None:
        self.heading.update(heading)
        self.hint.update(hint)
        self.detail.update(detail)
        for widget in self.panels:
            widget.display = widget is panel
        panel.focus()

    def _show_sessions(self, index: int = 0) -> None:
        self._show(self.choices, "Sessions · Last active", "↑/↓ select · Enter open · Tab actions · Esc back")
        rows = [Content("New session")]
        for session in self.sessions:
            meta = session.meta
            active = datetime.fromisoformat(meta.last_active_at).astimezone()
            marker = "Current · " if session is self.current else ""
            if meta.protocol != self.current.meta.protocol:
                marker = "Read-only · "
            rows.append(Content(f"{active:%Y-%m-%d %H:%M}  {marker}{_title(meta.title)}"))
        self.choices.set_options(rows)
        self.choices.highlighted = index

    @property
    def selected(self) -> Session:
        index = self.choices.highlighted
        assert index
        return self.sessions[index - 1]

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list is not self.choices or not self.choices.display:
            return
        if event.option_index:
            meta = self.sessions[event.option_index - 1].meta
            self.detail.update(f"{meta.model} · {meta.protocol}\n{meta.summary or 'No summary yet.'}")
        else:
            self.detail.update("Start a blank conversation in Work Mode.")

    def action_actions(self) -> None:
        if not self.choices.display or not self.choices.highlighted:
            return
        compatible = self.selected.meta.protocol == self.current.meta.protocol
        self.actions.set_options(["Resume" if compatible else "View history", "Rename", "Show file path", "Delete"])
        self.actions.highlighted = 0
        self._show_actions()

    def _show_actions(self) -> None:
        meta = self.selected.meta
        self._show(self.actions, "Actions", "↑/↓ select · Enter open · Esc back", f"{meta.id}\n{_title(meta.title)}")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        index = event.option_index
        if event.option_list is self.choices and index == 0:
            self.dismiss("new")
            return
        selected = self.selected
        meta = selected.meta
        if event.option_list is self.confirm:
            if index == 0:
                self._show_actions()
                return
            if selected is self.current:
                self.dismiss("delete")
            else:
                selected.delete()
                self.sessions.remove(selected)
                self._show_sessions()
        elif event.option_list is self.choices or index == 0:
            if meta.protocol != self.current.meta.protocol:
                self.app.push_screen(self.history(selected))
            else:
                self.dismiss(selected)
        elif index == 1:
            self.rename.value = ""
            self._show(self.rename, "Rename", "Enter save · Esc back", _title(meta.title))
        elif index == 2:
            self.location.update(str(selected.path))
            self._show(self.location, "Session file path", "Esc back")
        else:
            self.confirm.highlighted = 0
            self._show(
                self.confirm, "Delete session and its attachments?", "↑/↓ select · Enter confirm · Esc cancel",
                f"{meta.id}\n{_title(meta.title)}",
            )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if title := event.value.strip():
            self.selected.rename(title)
            self._show_sessions(self.choices.highlighted or 0)

    def action_back(self) -> None:
        if self.choices.display:
            self.dismiss(None)
        elif self.actions.display:
            self._show_sessions(self.choices.highlighted or 0)
        else:
            self._show_actions()
