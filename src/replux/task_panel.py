"""Live, Conversation-local task list and read-only task details."""

from collections.abc import Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from replux.tasks import Task, TaskManager
from replux.tracing import Metric, Usage


def _number(value: int | float | None) -> str:
    if value is None:
        return "—"
    return f"{value:,}" if isinstance(value, int) else f"{value:.10g}"


def _metric(metric: Metric) -> str:
    return _number(metric.value) + (" + ?" if metric.partial else "")


def _count(value: int, unit: str) -> str:
    return f"{value} {unit}" if value == 1 else f"{value} {unit}s"


def _usage(name: str, usage: Usage) -> str:
    return (
        f"{name} · {_count(usage.requests, 'request')} · {_count(usage.steps, 'Step')} · "
        f"{_count(usage.tool_calls, 'tool call')}\n"
        f"  Input {_metric(usage.input_tokens)} · Output {_metric(usage.output_tokens)} · "
        f"Cache read {_metric(usage.cache_read)} · Cache write {_metric(usage.cache_write)} · Cost {_metric(usage.cost)}"
    )


def _operation(task: Task) -> str:
    if task.status == "cancelling":
        return "Cleaning up…"
    if task.ended_at is not None:
        return task.result.failure or task.result.result or "—"
    trace = task.trace
    active = [t for t in trace.tools if t.status in {"preparing", "running", "approval"}]
    if active:
        return " · ".join(
            f"{'Waiting for approval · ' if t.status == 'approval' else ''}{t.name} {t.summary}" for t in active
        )
    if not trace.requests:
        return "Starting…"
    if trace.requests[-1].purpose in {"summary", "recovery"}:
        return "Compacting context…"
    return "Generating…"


def _progress(task: Task) -> str:
    request = task.request
    mode = "background" if request.background else "foreground"
    return (
        f"{request.role.name} · {mode} · {task.status} · "
        f"{task.trace.steps}/{request.role.max_steps} Steps · {task.duration_ms / 1000:.1f}s"
    )


def _row(task: Task, width: int) -> str:
    def line(text: str) -> str:
        return Content(" ".join(text[:width * 2].split())).truncate(width, ellipsis=True).plain

    return f"{task.request.task_id} · {_progress(task)}\n  {line(task.request.prompt)}\n  {line(_operation(task))}"


def _details(task: Task) -> str:
    request, trace = task.request, task.trace
    end = task.ended_at
    access = "read-only" if request.role.read_only else trace.scope
    lines = [
        _progress(task), request.prompt, "",
        f"Turn {trace.turn_id} · Tool Call {trace.call_id}",
        f"Model {trace.decision_model} · Permissions {access} · {trace.permission_mode}",
        f"Started {trace.started_at:%Y-%m-%d %H:%M:%S} · Ended {end.strftime('%Y-%m-%d %H:%M:%S') if end else '—'}",
        "", _usage("Usage", trace.usage),
    ]
    if end is None:
        lines.extend(("", _operation(task)))
    if trace.tools:
        lines.extend(("", "Tool activity"))
        for tool in trace.tools:
            duration = "" if tool.duration_seconds is None else f" · {tool.duration_seconds:.2f}s"
            lines.append(f"Step {tool.step} · {tool.call_id} · {tool.name} {tool.summary} · {tool.status}{duration}")
            if tool.result:
                lines.append(f"  {tool.result}")
    if end is not None:
        lines.extend(("", "Report", task.result.result or task.result.failure or "—"))
    if trace.requests:
        lines.extend(("", "Model requests"))
        for index, record in enumerate(trace.requests, 1):
            usage = record.usage
            lines.append(
                f"{index}. {record.purpose} · {record.model} · Input {_metric(Metric.total(record.input_counts))} · "
                f"Output {_number(usage.output_tokens)} · Cache read {_number(usage.cache_read_input_tokens)} · "
                f"Cache write {_number(usage.cache_creation_input_tokens)} · Cost {_number(usage.cost)}"
            )
    return "\n".join(lines)


class TaskPanel(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "back", "Back", priority=True),
        Binding("x", "stop_task", "Stop task", priority=True),
        Binding("ctrl+c", "app.cancel_or_quit", "Cancel / Quit", priority=True),
    ]
    DEFAULT_CSS = """
    TaskPanel { align: center middle; }
    TaskPanel > Vertical {
        width: 96%; max-width: 116; height: 92%;
        border: round #c6b8eb; background: $surface; padding: 0 1;
    }
    TaskPanel .heading { text-style: bold; color: #c6b8eb; }
    TaskPanel OptionList, TaskPanel VerticalScroll { height: 1fr; scrollbar-size: 1 1; }
    TaskPanel .usage { height: auto; max-height: 34vh; border-top: solid $primary-background; }
    TaskPanel .hint { color: $text-muted; }
    """

    def __init__(self, tasks: TaskManager, stop: Callable[[str], None], task_id: str | None = None) -> None:
        super().__init__()
        self.tasks = tasks
        self.stop = stop
        self.task_id = task_id
        self.direct = task_id is not None
        self.heading = Static("", classes="heading", markup=False)
        self.choices = OptionList(compact=True, markup=False)
        self.details = Static("", markup=False)
        self.scroll = VerticalScroll(self.details)
        self.usage = Static("", markup=False)
        self.totals = VerticalScroll(self.usage, classes="usage")
        self.hint = Static("", classes="hint", markup=False)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield self.heading
            yield self.choices
            yield self.scroll
            yield self.totals
            yield self.hint

    def on_mount(self) -> None:
        self._show_view()
        self.set_interval(0.2, self._update_tasks)

    def _show_view(self) -> None:
        listing = self.task_id is None
        self.choices.display = self.totals.display = listing
        self.scroll.display = not listing
        self._update_tasks()
        if listing:
            self.choices.focus()
        else:
            self.scroll.scroll_home(animate=False)
            self.scroll.focus()

    def _update_tasks(self) -> None:
        if self.task_id is not None:
            task = self.tasks.all[self.task_id]
            details = _details(task)
            if self.details.content != details:
                self.details.update(details)
            self._set_header(f"Task · {self.task_id}", "↑/↓ scroll")
            return
        for index, (task_id, task) in enumerate(self.tasks.all.items()):
            row = _row(task, max(20, (self.choices.size.width or self.app.size.width) - 8))
            if index >= self.choices.option_count:
                self.choices.add_option(Option(row, id=task_id))
            elif self.choices.get_option_at_index(index).prompt != row:
                self.choices.replace_option_prompt_at_index(index, row)
        if self.choices.option_count and self.choices.highlighted is None:
            self.choices.highlighted = 0
        self._list_header()
        traces = self.tasks.traces
        usage = "\n".join((
            _usage("Main agent", traces.main.usage),
            _usage("Subagents", traces.subagents),
            _usage("Overall", traces.overall),
        ))
        if self.usage.content != usage:
            self.usage.update(usage)

    def _list_header(self) -> None:
        title = f"Tasks · {len(self.tasks.active)} active" if self.tasks.all else "Tasks · No tasks yet"
        self._set_header(title, "↑↓ pick · Enter open · Tab usage")

    def _set_header(self, title: str, actions: str) -> None:
        hint = actions + (" · x stop" if self._stoppable_id() else "") + " · Esc back"
        if self.heading.content != title:
            self.heading.update(title)
        if self.hint.content != hint:
            self.hint.update(hint)

    def on_option_list_option_highlighted(self) -> None:
        if self.task_id is None:
            self._list_header()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.task_id = event.option_id
        self._show_view()

    def _stoppable_id(self) -> str | None:
        task_id = self.task_id
        if task_id is None and self.choices.highlighted is not None:
            task_id = self.choices.get_option_at_index(self.choices.highlighted).id
        return task_id if task_id and self.tasks.all[task_id].status == "running" else None

    def action_stop_task(self) -> None:
        if task_id := self._stoppable_id():
            self.stop(task_id)
            self._update_tasks()

    def action_back(self) -> None:
        if self.task_id is None or self.direct:
            self.dismiss()
        else:
            self.task_id = None
            self._show_view()
