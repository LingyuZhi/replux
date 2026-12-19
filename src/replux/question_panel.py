"""Inline questions for one request_user_input call."""

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.events import Key
from textual.message import Message
from textual.widgets import OptionList, Static, TextArea

from replux.tools.request_user_input import Answer, Question, UserInput


class AnswerSubmitted(Message):
    pass


class AnswerEditor(TextArea):
    def on_key(self, event: Key) -> None:
        if event.key == "enter":
            self.post_message(AnswerSubmitted())
        elif event.key == "ctrl+j":
            self.replace("\n", *self.selection, maintain_selection_offset=False)
        else:
            return
        event.stop()
        event.prevent_default()


class QuestionPage(Vertical):
    """Retain the selection and both edits when navigating between questions."""

    BINDINGS = [Binding("tab", "toggle_editor", "Edit / select", show=False)]

    def __init__(self, question: Question, number: int, count: int) -> None:
        super().__init__()
        self.question = question
        self.heading = f"Question {number}/{count} · {question.question}"
        rows = [
            f"{index}. {option.label}{' (Recommended)' if index == 1 else ''} · {option.description}"
            for index, option in enumerate(question.options, 1)
        ]
        self.choices = OptionList(*rows, f"{len(rows) + 1}. Other…", compact=True, markup=False)
        self._number = 0
        self.note = AnswerEditor(placeholder="Tab to add a note", compact=True)
        self.other = AnswerEditor(placeholder="Enter to type your answer", compact=True)
        self.other.display = False

    def compose(self) -> ComposeResult:
        yield Static(self.heading, classes="question", markup=False)
        yield self.choices
        yield self.note
        yield self.other

    @property
    def editor(self) -> AnswerEditor:
        return self.other if self.choices.highlighted == len(self.question.options) else self.note

    def on_option_list_option_highlighted(self) -> None:
        self.note.display = self.editor is self.note
        self.other.display = self.editor is self.other

    def on_key(self, event: Key) -> None:
        if not self.choices.has_focus or not event.key.isdecimal():
            self._number = 0
            return
        # Accept multi-digit positions when there are ten or more choices.
        digit = int(event.key)
        number = 10 * self._number + digit
        if number > self.choices.option_count:
            number = digit
        self._number = number if number * 10 <= self.choices.option_count else 0
        if 1 <= number <= self.choices.option_count:
            self.choices.highlighted = number - 1
        event.stop()
        event.prevent_default()

    def action_toggle_editor(self) -> None:
        if self.choices.has_focus:
            self.editor.focus()
        else:
            self.choices.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if self.editor is self.other:
            self.other.focus()
        else:
            self.post_message(AnswerSubmitted())

    def answer(self) -> Answer:
        if self.editor is self.other:
            return Answer(self.other.text)
        index = self.choices.highlighted
        assert index is not None
        return Answer(self.question.options[index].label, self.note.text)


class QuestionPanel(Vertical):
    BINDINGS = [Binding("left", "previous", "Previous question", show=False)]
    DEFAULT_CSS = """
    QuestionPanel { height: auto; border-top: solid #c6b8eb; padding: 0 2; }
    QuestionPage { height: auto; }
    QuestionPanel .question { text-style: bold; color: #c6b8eb; }
    QuestionPanel OptionList { height: auto; max-height: 36vh; scrollbar-size: 1 1; }
    AnswerEditor { height: auto; min-height: 1; max-height: 4; scrollbar-size: 1 1; }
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
        back = " · ← back" if index else ""
        self.hint.update(f"↑/↓ or number · Tab edit · Enter {action}{back} · Esc skip")
        self.pages[index].choices.focus()

    def action_previous(self) -> None:
        if self.index:
            self.show_question(self.index - 1)

    def on_answer_submitted(self, event: AnswerSubmitted) -> None:
        event.stop()
        if not self.pages[self.index].answer().text.strip():
            return
        if self.index + 1 < len(self.pages):
            self.show_question(self.index + 1)
        else:
            self.request.submit([page.answer() for page in self.pages])
