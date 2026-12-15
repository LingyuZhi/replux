"""Inline questions for one request_user_input call."""

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Input, OptionList, Static

from replux.tools.request_user_input import Answer, Question, UserInput


class QuestionPage(Vertical):
    """Retain the selection and both edits when navigating between questions."""

    def __init__(self, question: Question, number: int, count: int) -> None:
        super().__init__()
        self.question = question
        self.heading = f"Question {number}/{count} · {question.question}"
        rows = [
            f"{option.label}{' (Recommended)' if index == 0 else ''} · {option.description}"
            for index, option in enumerate(question.options)
        ]
        self.choices = OptionList(*rows, "Other…", compact=True, markup=False)
        self.note = Input(placeholder="Tab to add a note", select_on_focus=False)
        self.other = Input(placeholder="Enter to type your answer", select_on_focus=False)
        self.other.display = False

    def compose(self) -> ComposeResult:
        yield Static(self.heading, classes="question", markup=False)
        yield self.choices
        yield self.note
        yield self.other

    @property
    def editor(self) -> Input:
        return self.other if self.choices.highlighted == len(self.question.options) else self.note

    def on_option_list_option_highlighted(self) -> None:
        self.note.display = self.editor is self.note
        self.other.display = self.editor is self.other

    def answer(self) -> Answer:
        if self.editor is self.other:
            return Answer(self.other.value)
        index = self.choices.highlighted
        assert index is not None
        return Answer(self.question.options[index].label, self.note.value)


class QuestionPanel(Vertical):
    BINDINGS = [
        Binding("tab", "toggle_editor", "Edit / select", show=False),
        Binding("left", "previous", "Previous question", show=False),
    ]
    DEFAULT_CSS = """
    QuestionPanel { height: auto; border-top: solid #c6b8eb; padding: 0 2; }
    QuestionPage { height: auto; }
    QuestionPanel .question { text-style: bold; color: #c6b8eb; }
    QuestionPanel OptionList { height: auto; max-height: 36vh; scrollbar-size: 1 1; }
    QuestionPanel Input { height: 1; border: none; padding: 0 1; }
    QuestionPanel .hint { color: $text-muted; }
    """

    def __init__(self, request: UserInput) -> None:
        super().__init__()
        self.request = request
        self.pages = [QuestionPage(q, i, len(request.questions)) for i, q in enumerate(request.questions, 1)]
        self.index = 0
        self.hint = Static(classes="hint")

    def compose(self) -> ComposeResult:
        yield from self.pages
        yield self.hint

    def show_question(self, index: int) -> None:
        self.index = index
        for i, page in enumerate(self.pages):
            page.display = i == index
        action = "submit" if index == len(self.pages) - 1 else "next"
        back = " · ← previous" if index else ""
        self.hint.update(f"↑/↓ select · Tab edit/select · Enter {action}{back} · Esc skip")
        self.pages[index].choices.focus()

    def action_toggle_editor(self) -> None:
        page = self.pages[self.index]
        if page.choices.has_focus:
            page.editor.focus()
        else:
            page.choices.focus()

    def action_previous(self) -> None:
        if self.index:
            self.show_question(self.index - 1)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        page = self.pages[self.index]
        if page.editor is page.other:
            page.other.focus()
        else:
            self._advance()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if self.pages[self.index].answer().text.strip():
            self._advance()

    def _advance(self) -> None:
        if self.index + 1 < len(self.pages):
            self.show_question(self.index + 1)
        else:
            self.request.submit([page.answer() for page in self.pages])
