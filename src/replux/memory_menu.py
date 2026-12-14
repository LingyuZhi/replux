"""Keyboard access to the current project's and user's long-term notes."""

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static

from replux.llm import LLMClient, LLMError
from replux.memories import read_memories
from replux.sessions import Session, SessionChanged


def _usage_text(session: Session) -> str:
    requests = session.memory_usage()
    if not requests:
        return ""

    def total(field: str) -> str:
        reported = [value for row in requests if (value := getattr(row, field)) is not None]
        if not reported:
            return "—"
        value = sum(reported)
        text = f"{value:.10g}" if field == "cost" else f"{value:,}"
        return text if len(reported) == len(requests) else text + " + ?"

    return (
        f"Session extraction usage · Input {total('input_tokens')} · Output {total('output_tokens')}\n"
        f"Cache read {total('cache_read_input_tokens')} · write {total('cache_creation_input_tokens')} "
        f"· Cost {total('cost')}"
    )


class MemoryMenu(ModalScreen[None]):
    BINDINGS = [Binding("escape", "back", "Back", priority=True)]
    DEFAULT_CSS = """
    MemoryMenu { align: center middle; }
    MemoryMenu > Vertical {
        width: 92%; max-width: 100; height: auto; max-height: 90%;
        border: round #c6b8eb; background: $surface; padding: 0 1;
    }
    MemoryMenu .heading { text-style: bold; color: #c6b8eb; }
    MemoryMenu VerticalScroll { height: auto; max-height: 40vh; margin-top: 1; }
    MemoryMenu OptionList { height: auto; margin: 1 0; }
    MemoryMenu .hint { color: $text-muted; }
    """

    def __init__(self, agent: LLMClient) -> None:
        super().__init__()
        self.agent = agent
        self.heading = Static("", classes="heading", markup=False)
        self.choices = OptionList(compact=True)
        self.status = Static("", markup=False)
        self.body = Static("", markup=False)
        self.viewer = VerticalScroll(self.body)
        self.actions = OptionList("Show file path", "Back", compact=True)
        self.hint = Static("", classes="hint", markup=False)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield self.heading
            yield self.choices
            yield self.status
            yield self.viewer
            yield self.actions
            yield self.hint

    def on_mount(self) -> None:
        self._show_menu()

    def _show_menu(self, message: str = "") -> None:
        self.notes = read_memories(self.agent.session)
        self.heading.update("Memory")
        self.viewer.display = self.actions.display = False
        self.choices.display = True
        status = "\n".join(filter(None, (message, _usage_text(self.agent.session))))
        self.status.display = bool(status)
        self.status.update(status)
        index = self.choices.highlighted or 0
        rows = [f"{note.name} · ~{note.tokens:,} / {note.limit:,} tokens" for note in self.notes]
        self.choices.set_options([*rows, "Extract memories now"])
        self.choices.highlighted = index
        self.choices.focus()
        self.hint.update("↑/↓ select · Enter open · Esc back")

    def _show_note(self, *, path: bool = False) -> None:
        index = self.choices.highlighted
        assert index is not None
        note = self.notes[index]
        self.heading.update(note.name + (" · File path" if path else ""))
        self.body.update(str(note.path) if path else note.text or "No memories yet.")
        self.choices.display = False
        self.status.display = False
        self.viewer.display = True
        self.viewer.scroll_home(animate=False)
        self.actions.display = not path
        self.actions.highlighted = 0
        if path:
            self.viewer.focus()
            self.hint.update("Esc back")
        else:
            self.actions.focus()
            self.hint.update("↑/↓ select · Enter open · Tab scroll · Esc back")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list is self.choices:
            if event.option_index < len(self.notes):
                self._show_note()
            else:
                self.choices.disabled = True
                self.status.display = False
                self.hint.update("Extracting memories… · Esc cancel")
                self._extract()
        elif event.option_index == 0:
            self._show_note(path=True)
        else:
            self._show_menu()

    @work
    async def _extract(self) -> None:
        start = self.agent.session.meta.extraction_position
        try:
            result = await self.agent.extract_memories()
        except (LLMError, SessionChanged, OSError) as error:
            saved = self.agent.session.meta.extraction_position > start
            progress = " Earlier batches saved. Retry to continue." if saved else ""
            message = f"Extraction failed.{progress}\n{error}"
        else:
            message = {
                "updated": "Memories updated.",
                "unchanged": "No changes needed.",
                "empty": "No new exchanges.",
            }[result]
        self.choices.disabled = False
        self._show_menu(message)

    def action_back(self) -> None:
        if self.choices.display:
            self.dismiss()
        elif self.actions.display:
            self._show_menu()
        else:
            self._show_note()
