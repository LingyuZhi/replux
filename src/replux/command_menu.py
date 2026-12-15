"""Command candidates above the prompt. The prompt keeps keyboard focus."""

from dataclasses import dataclass

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.content import Content
from textual.events import Click
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static, TextArea

from replux.commands import Command, CommandDispatcher, CommandParser, ParsedCommand
from replux.permissions import PERMISSION_MODES, PermissionMode


@dataclass(frozen=True)
class Candidate:
    text: str | None
    label: str
    description: str = ""

    def render(self, *, highlighted: bool = False) -> Content:
        marker = "▸ " if highlighted else "  "
        # Each screen row must stay aligned with its click target.
        line = f"{marker}{self.label:<20}  {self.description}"
        row = Content(line.replace("\n", r"\n"))
        if self.text is None:
            return row.stylize("#707070")
        return row.stylize("bold #c6b8eb") if highlighted else row


class CommandMenu(Static):
    VISIBLE_ROWS = 6

    def __init__(self, prompt: TextArea, commands: CommandDispatcher) -> None:
        super().__init__(id="command-candidates", markup=False)
        self.prompt = prompt
        self.commands = commands
        self.matches: list[Candidate] = []
        self.index = self.first = 0
        self.explicit = False
        self.submit_draft = False
        self.needs_more = False

    def suggest(self) -> None:
        self.index = self.first = 0
        self.explicit = False
        self._update_candidates()

    def refresh_availability(self) -> None:
        if self.display:
            self._update_candidates()

    def _update_candidates(self) -> None:
        draft = self.prompt.text
        parsed = CommandParser.parse(draft)
        self.matches = []
        self.needs_more = False
        if parsed is None:
            self.display = False
            return
        registry = self.commands.registry
        command = registry.get(parsed.name)
        self.submit_draft = command is not None
        if draft == "/" or draft == f"/{parsed.name}":
            self.matches = [self._command_row(match) for match in registry.complete(draft[1:])]
        elif command and not command.hidden and command.argument_hint:
            row = self._command_row(command)
            if row.text is None:
                self.update(row.render())
                self.display = True
                return
            self._suggest_arguments(command, parsed)
            if not self.matches:
                self.update(Content(f"{command.usage}  {command.argument_hint}"))
                self.display = True
                return
        self.display = bool(self.matches)
        if self.matches:
            self._show_rows()

    def _command_row(self, command: Command) -> Candidate:
        if reason := self.commands.disabled_reason(command):
            label = command.usage if len(command.usage) <= 20 else f"/{command.name}"
            return Candidate(None, label, f"Busy · {reason}")
        text = f"/{command.name}" + (" " if command.argument_hint else "")
        return Candidate(text, command.usage, command.description)

    def _suggest_arguments(self, command: Command, parsed: ParsedCommand) -> None:
        choices = self.commands.argument_candidates(command, parsed)
        prefix = choices.typed.casefold()
        self.needs_more = choices.needs_more
        suffix = " " if choices.needs_more else ""
        self.matches = [
            Candidate(f"/{parsed.name} {choices.preceding}{value}{suffix}", value)
            for value in choices.values if value.casefold().startswith(prefix)
        ]
        # Let the handler validate fully typed arguments, including their original case.
        self.submit_draft = not prefix or any(value.casefold() == prefix for value in choices.values)

    def _show_rows(self) -> None:
        visible = self.matches[self.first:self.first + self.VISIBLE_ROWS]
        self.update(Content("\n").join(
            candidate.render(highlighted=index == self.index) for index, candidate in enumerate(visible, self.first)
        ))

    def handle_prompt_key(self, key: str) -> bool:
        """Return True if the menu consumed the key. Otherwise the prompt handles it."""
        if not self.display:
            return False
        if key == "escape":
            self.display = False
        elif not self.matches:
            return False
        elif key in {"up", "down"}:
            self.explicit = True
            step = 1 if key == "down" else -1
            self.index = min(max(0, self.index + step), len(self.matches) - 1)
            self.first = max(self.index - self.VISIBLE_ROWS + 1, min(self.first, self.index))
            self._show_rows()
        elif key == "tab":
            self._fill(self.index)
        elif key == "enter":
            if not self.explicit and self.submit_draft:
                return False
            filled = self._fill(self.index)
            return not (filled and self.explicit and not self.needs_more)
        else:
            return False
        return True

    def on_click(self, event: Click) -> None:
        if self.matches:
            self._fill(self.first + event.y)
            self.prompt.focus()

    def _fill(self, index: int) -> bool:
        text = self.matches[index].text
        if text is None:
            return False
        self.prompt.replace(text, (0, 0), self.prompt.document.end, maintain_selection_offset=False)
        return True


_MODE_DESCRIPTIONS: dict[PermissionMode, str] = {
    "strict": "Confirm each tool call.",
    "default": "Allow reads. Ask for edits and commands.",
    "acceptEdits": "Allow reads and edits. Ask for commands.",
    "auto": "Allow edits and classify shell commands.",
    "bypassPermissions": "Skip prompts. Deny rules still apply.",
}


class PermissionModeMenu(ModalScreen[PermissionMode | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True)]
    DEFAULT_CSS = """
    PermissionModeMenu { align: center middle; }
    PermissionModeMenu > Vertical {
        width: 96%; max-width: 72; height: auto;
        border: round #c6b8eb; background: $surface; padding: 0 1;
    }
    PermissionModeMenu .heading { text-style: bold; color: #c6b8eb; }
    PermissionModeMenu OptionList { height: auto; max-height: 70vh; margin: 1 0; }
    PermissionModeMenu .hint { color: $text-muted; }
    """

    def __init__(self, current: PermissionMode) -> None:
        super().__init__()
        self.current = current

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"Permission mode: {self.current}", classes="heading")
            rows = [
                f"{'✓' if mode == self.current else ' '} {mode:<17}  {_MODE_DESCRIPTIONS[mode]}"
                for mode in PERMISSION_MODES
            ]
            yield OptionList(*rows, compact=True)
            yield Static("↑/↓ select · Enter confirm · Esc cancel", classes="hint")

    def on_mount(self) -> None:
        self.query_one(OptionList).highlighted = PERMISSION_MODES.index(self.current)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(PERMISSION_MODES[event.option_index])

    def action_cancel(self) -> None:
        self.dismiss(None)
