"""Command candidates above the prompt. The prompt keeps keyboard focus."""

from dataclasses import dataclass
from typing import Generic, TypeVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.content import Content
from textual.events import Click
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static, TextArea

from replux.commands import Command, CommandDispatcher, CommandParser, ParsedCommand
from replux.config import REASONING_EFFORTS, ReasoningEffort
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
        self.submit_draft = choices.allow_custom or not prefix or any(
            value.casefold() == prefix for value in choices.values
        )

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


Choice = TypeVar("Choice", bound=str)


class ChoiceMenu(ModalScreen[Choice | None], Generic[Choice]):
    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True)]
    hint = "↑/↓ select · Enter confirm · Esc cancel"
    DEFAULT_CSS = """
    ChoiceMenu { align: center middle; }
    ChoiceMenu > Vertical {
        width: 96%; max-width: 72; height: auto;
        border: round #c6b8eb; background: $surface; padding: 0 1;
    }
    ChoiceMenu .heading { text-style: bold; color: #c6b8eb; }
    ChoiceMenu OptionList { height: auto; max-height: 65vh; margin: 1 0; }
    ChoiceMenu .hint { color: $text-muted; }
    """

    def __init__(
        self, heading: str, current: Choice, choices: tuple[Choice, ...],
        descriptions: dict[Choice, str] | None = None,
    ) -> None:
        super().__init__()
        self.heading = heading
        self.current = current
        self.choices = choices
        self.descriptions = descriptions

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"{self.heading}: {self.current}", classes="heading", markup=False)
            rows = []
            width = max(map(len, self.choices)) if self.descriptions else 0
            for choice in self.choices:
                label = f"{choice:<{width}}  {self.descriptions[choice]}" if self.descriptions else choice
                rows.append(f"{'✓' if choice == self.current else ' '} {label}")
            yield OptionList(*rows, compact=True, markup=False)
            yield Static(self.hint, classes="hint")

    def on_mount(self) -> None:
        self.query_one(OptionList).highlighted = self.choices.index(self.current)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self.choices[event.option_index])

    def action_cancel(self) -> None:
        self.dismiss(None)


class PermissionModeMenu(ChoiceMenu[PermissionMode]):
    def __init__(self, current: PermissionMode) -> None:
        super().__init__("Permission mode", current, PERMISSION_MODES, _MODE_DESCRIPTIONS)


class ReasoningEffortMenu(ChoiceMenu[ReasoningEffort]):
    hint = f"Supported levels vary by model.\n{ChoiceMenu.hint}"

    def __init__(self, model: str, current: ReasoningEffort) -> None:
        super().__init__(f"Reasoning effort (2/2) · {model}", current, REASONING_EFFORTS, {
            "auto": "Use the provider default.",
            "low": "Favor faster replies.",
            "medium": "Balance speed and reasoning.",
            "high": "Allow more time for reasoning.",
            "xhigh": "Request extra reasoning time.",
            "max": "Request the highest effort.",
        })
