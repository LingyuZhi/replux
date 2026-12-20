"""Recover independent Turns and Tool Batches from an append-only session log."""

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import chain, pairwise
import json
from pathlib import Path
from typing import Any, get_args

from replux.compaction import extract_summary
from replux.events import CompactionFinished, CompactionSource, TaskNotification, TurnReason
from replux.llm import AgentMode, ToolCall
from replux.plan import PlanDelivery, parse_legacy_plan
from replux.tasks import restore_notification
from replux.tools import ToolResult
from replux.tools.agent import AgentTool
from replux.tools.base import CommandLog
from replux.tools.load_skill import LoadSkillTool


@dataclass
class SavedResult:
    result: ToolResult
    duration_seconds: float | None
    preview: ToolResult | None = None

    @property
    def display(self) -> ToolResult:
        """Expose saved file locations alongside the tool's original bounded output."""
        if self.preview is None:
            return self.result
        paths = {key: value for key, value in self.preview.details.items() if key in {"result_path", "path"}}
        return replace(self.result, details={**self.result.details, **paths})


@dataclass(frozen=True)
class ExecutionGroup:
    """Exclusive end in the Tool Batch and maximum simultaneous ordinary tools."""

    end: int
    limit: int

    @staticmethod
    def uses_slot(call: ToolCall) -> bool:
        # TaskManager admits delegations separately, including when all read slots are occupied.
        return call.name != AgentTool.name


@dataclass
class SavedStep:
    seq: int
    step: int
    text: str
    thinking: str
    native: list[Any]
    feedback: str
    calls: list[ToolCall]
    groups: list[ExecutionGroup]
    results: dict[str, SavedResult] = field(default_factory=dict)
    plan: PlanDelivery = field(default_factory=PlanDelivery)
    plan_drafts: dict[str, str] = field(default_factory=dict)
    review_context: str | None = None
    fork_result: str = ""
    notifications: tuple[TaskNotification, ...] = ()

    def pairs(self) -> Iterator[tuple[ToolCall, SavedResult]]:
        """Replay in call order, independent of the order in which reads finished."""
        for call in self.calls:
            yield call, self.results[call.id]

    def model_results(self) -> list[tuple[ToolCall, ToolResult]]:
        return [(call, saved.preview or saved.result) for call, saved in self.pairs()]

    def recover_results(self, *, interrupted: bool) -> int:
        if len(self.calls) == len(self.results):
            return 0
        unknown = 0
        blocked = None
        not_started = ToolResult("skipped", "Not run before the Turn was interrupted.")
        start = 0
        # Without saved group boundaries, any call could have started.
        for group in self.groups or [ExecutionGroup(len(self.calls), len(self.calls))]:
            calls = self.calls[start:group.end]
            start = group.end
            missing = [c for c in calls if c.id not in self.results]
            failed = any(c.id in self.results and self.results[c.id].result.status != "success" for c in calls)
            occupied = 0
            for call in missing:
                occupied += group.uses_slot(call)
                if interrupted and occupied > group.limit and blocked is None:
                    blocked = not_started
                if blocked is None:
                    unknown += 1
                self.results[call.id] = SavedResult(blocked or ToolResult(
                    "unknown", "Execution status unknown. Verify the actual state before retrying.",
                ), None)
            if failed:
                blocked = ToolResult.skipped_after_failure()
            elif interrupted and missing and blocked is None:
                blocked = not_started
        return unknown


@dataclass
class SavedTurn:
    turn_id: int
    user_input: str | None
    mode: AgentMode
    steps: list[SavedStep]
    seq: int
    started_at: datetime
    reason: TurnReason = "failed"
    duration_seconds: float | None = None
    error: str = "Interrupted before the Turn ended."
    committed: bool = False
    damaged: bool = False
    rejected_step: int | None = None
    task_reports: list[tuple[int, TaskNotification]] = field(default_factory=list)

    def recover_results(self) -> int:
        unknown = 0
        for step in self.steps:
            # A gap can hide earlier completions. Only a clean interruption proves
            # that an unfinished group could not have released the next group.
            interrupted = not self.damaged and self.duration_seconds is None and step is self.steps[-1]
            unknown += step.recover_results(interrupted=interrupted)
            if unknown or any(saved.duration_seconds is not None for saved in step.results.values()):
                self.committed = True
        return unknown

    @property
    def reply(self) -> str:
        return self.steps[-1].text if self.steps and not self.steps[-1].calls else ""

    @property
    def plan(self) -> PlanDelivery:
        return self.steps[-1].plan if self.steps else PlanDelivery()

    @property
    def thinking(self) -> str:
        return self.steps[-1].thinking if self.steps else ""

    def context_steps(self) -> Iterator[SavedStep]:
        if not self.committed:
            return
        for step in self.steps:
            if step.calls or step.fork_result or (self.reason == "completed" and not self.damaged):
                yield step


@dataclass
class SavedCompaction:
    """Step references are assistant sequence numbers, independent of the current prefix."""

    summary: str
    covered_through: int
    retained_steps: list[int]
    request_seq: int
    plan_seq: int | None
    source: CompactionSource
    before_tokens: int
    after_tokens: int
    task_request_seqs: list[int] = field(default_factory=list)

    def matches(self, steps: dict[int, SavedTurn], ordered: list[int], positions: dict[int, int]) -> bool:
        if self.covered_through not in positions:
            return False
        for seq in self.task_request_seqs:
            if seq not in steps or steps[seq].steps[0].seq != seq or steps[seq].user_input is None:
                return False
        start = positions[self.covered_through] + 1
        if ordered[start:start + len(self.retained_steps)] != self.retained_steps:
            return False
        latest = steps[self.retained_steps[-1]]
        if latest.steps[0].seq != self.request_seq:
            return False
        if self.plan_seq is None:
            return True
        turn = steps.get(self.plan_seq)
        return turn is not None and turn.steps[-1].seq == self.plan_seq and turn.plan.text is not None


def _require(valid: bool) -> None:
    if not valid:
        raise ValueError("Invalid session record")


def _text(row: dict[str, Any], key: str) -> str:
    value = row[key]
    if not isinstance(value, str):
        raise ValueError(f"Invalid {key}")
    return value


def _duration(value: Any) -> float:
    _require(type(value) in (int, float) and value >= 0)
    return float(value)


def _saved_result(row: dict[str, Any]) -> SavedResult:
    log = CommandLog(**row["log"]) if row["log"] is not None else None
    if log is not None:
        _require(isinstance(log.path, str) and type(log.preview_start) is int and "exit_code" in row["details"])
    _require(isinstance(row["details"], dict) and (row["error_code"] is None or isinstance(row["error_code"], str)))
    result = ToolResult(row["status"], _text(row, "content"), row["error_code"], row["details"], log=log)
    duration = row["duration_seconds"]
    return SavedResult(result, _duration(duration) if duration is not None else None)


def _blocks(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("Invalid content blocks")
    return value


def _assistant(row: dict[str, Any], protocol: str) -> SavedStep:
    calls = [ToolCall(**call) for call in _blocks(row.get("calls", []))]
    groups = [ExecutionGroup(**group) for group in _blocks(row.get("groups", []))]
    end = 0
    for group in groups:
        _require(type(group.end) is int and group.end > end and type(group.limit) is int and group.limit > 0)
        end = group.end
    _require(not groups or end == len(calls))
    step = SavedStep(
        row["seq"], row["step"], _text(row, "content"), _text(row, "thinking"), _blocks(row["native"]),
        _text(row, "feedback"), calls, groups,
    )
    drafts = row.get("plan_drafts", {})
    _require(isinstance(drafts, dict) and all(isinstance(value, str) for value in drafts.values()))
    step.plan_drafts = drafts
    if "review_context" in row:
        step.review_context = _text(row, "review_context")
    if "fork_result" in row:
        step.fork_result = _text(row, "fork_result")
    if "notifications" in row:
        notices = row["notifications"]
        _require(isinstance(notices, list) and all(isinstance(item, str) for item in notices))
        step.notifications = tuple(restore_notification(item) for item in notices)
    if not step.native:
        _require(not calls and not step.feedback)
        return step
    # The Transcript and the native response must describe the same batch.
    _require(len({c.id for c in calls}) == len(calls))
    _require(all(isinstance(c.id, str) and c.id and isinstance(c.name, str) and isinstance(c.arguments, str)
                 for c in calls))
    text = []
    if protocol == "anthropic":
        [message] = step.native
        _require(message["role"] == "assistant")
        blocks = _blocks(message["content"])
        for block in blocks:
            if block["type"] == "text":
                text.append(_text(block, "text"))
            else:
                _require(block["type"] in ("thinking", "redacted_thinking", "tool_use"))
        _require([(b["id"], b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"] == [
            (c.id, c.name, json.loads(c.arguments)) for c in calls
        ])
    else:
        for item in step.native:
            if item["type"] == "message":
                _require(item["role"] == "assistant" and item["status"] == "completed")
                for part in _blocks(item["content"]):
                    _require(part["type"] in ("output_text", "refusal"))
                    text.append(_text(part, "text" if part["type"] == "output_text" else "refusal"))
            else:
                _require(item["type"] in ("reasoning", "function_call"))
        _require([ToolCall(b["call_id"], b["name"], b["arguments"]) for b in step.native
                  if b["type"] == "function_call"] == calls)
    _require("".join(text) == step.text)
    return step


def _end_turn(turn: SavedTurn, row: dict[str, Any]) -> None:
    reason, step = row["reason"], row["step"]
    _require(reason in get_args(TurnReason))
    last = turn.steps[-1] if turn.steps else None
    plan = PlanDelivery()
    if reason == "completed":
        if last is None or last.step != step:
            raise ValueError("Missing final response")
        if not last.native:
            # A direct Fork Skill stopped during a wait saves its operations without a final Reply.
            _require(bool(last.fork_result) and not last.text)
        if last.calls and row.get("plan") is None:
            # An interrupted wait also ends its enclosing Fork Skill without another decision.
            interrupted = any(
                call.name in {AgentTool.name, LoadSkillTool.name} and saved.result.error_code == "wait_interrupted"
                for call, saved in last.pairs()
            )
            outcomes = {
                (call.name, saved.result.status) for call, saved in last.pairs() if saved.result.status != "skipped"
            }
            _require(interrupted or outcomes == {(AgentTool.name, "cancelled")})
        elif last.calls:
            [call] = last.calls
            body = _text(row, "plan")
            _require(turn.mode == "plan" and call.name == "request_plan_approval"
                     and last.results[call.id].result.status == "success"
                     and bool(body.strip()) and json.loads(call.arguments)["plan"] == body)
            plan = PlanDelivery(body, surrounding=(last.text, ""))
        elif turn.mode == "plan" and "plan" not in row:
            # Only archives written before tool delivery used inline tags.
            plan = parse_legacy_plan(last.text)
    elif reason == "step_limit":
        _require(last is not None and bool(last.calls or last.fork_result) and last.step == step)
    elif last is not None and not last.calls:
        _require(not last.native and last.step == step)
    else:
        previous = max(last.step if last else 0, turn.rejected_step or 0)
        _require(step in (previous, previous + 1))
    committed = row.get("committed", reason == "completed" and not row.get("has_tools"))
    _require(type(committed) is bool)
    error = _text(row, "error")
    turn.duration_seconds = _duration(row["duration_seconds"])
    turn.reason, turn.error, turn.committed = reason, error, committed and not turn.damaged
    # Older archives could display a Plan without retaining its tool history for replay.
    if last is not None and not turn.damaged:
        last.plan = plan
        if plan.text is not None:
            last.plan_drafts.clear()


@dataclass
class Recovery:
    """Keep diagnostics at their Transcript positions, outside the model context."""

    last_seq: int = 0
    last_turn_id: int = 0
    needs_newline: bool = False
    invalid: int = 0
    unknown: int = 0
    interrupted: bool = False
    notes: dict[tuple[int, int | None], list[str | CompactionFinished]] = field(default_factory=dict)
    compaction: SavedCompaction | None = None
    _summaries: list[tuple[int, SavedCompaction]] = field(default_factory=list)

    def _note(self, turn: SavedTurn | None, message: str | CompactionFinished) -> None:
        position = (self.last_turn_id, None) if turn is None else (turn.turn_id, turn.steps[-1].step if turn.steps else 0)
        self.notes.setdefault(position, []).append(message)

    def _gap(self, turn: SavedTurn | None, message: str, count: int = 1) -> None:
        self.invalid += count
        if turn is not None:
            turn.damaged = True
        self._note(turn, f"History gap · {message}")

    def _lines(self, path: Path) -> Iterator[dict[str, Any] | None]:
        with path.open("rb") as file:
            for line in file:
                self.needs_newline = not line.endswith(b"\n")
                try:
                    row = json.loads(line)
                    _require(isinstance(row, dict) and type(row.get("seq")) is int)
                except ValueError:
                    yield None
                else:
                    yield row

    def read(self, path: Path, protocol: str, recorded_seq: int, *, after_seq: int = 0) -> list[SavedTurn]:
        self.last_seq = after_seq
        turns: list[SavedTurn] = []
        turn = None
        unnumbered = 0
        reserved_turn = 0
        # One line of lookahead keeps an isolated jump from hiding the rest of the file.
        rows = chain(self._lines(path), [None])
        for number, (row, following) in enumerate(pairwise(rows), 1):
            if row is None:
                self._gap(turn, f"Invalid line {number}.")
                unnumbered += 1
                continue
            seq = row["seq"]
            if after_seq and seq <= after_seq:
                continue
            if following and self.last_seq < following["seq"] < seq:
                self._gap(turn, f"Out-of-order record {seq}.")
                unnumbered += 1
                continue
            if seq <= self.last_seq:
                self._gap(turn, f"Out-of-order record {seq}.")
                continue
            missing = seq - self.last_seq - 1 - unnumbered
            if missing > 0:
                self._gap(turn, f"Missing records before {seq}.", missing)
            self.last_seq, unnumbered = seq, 0
            turn_id = row.get("turn_id")
            next_id = following.get("turn_id") if following else None
            if type(turn_id) is int:
                if type(next_id) is int and self.last_turn_id < next_id < turn_id:
                    self._gap(turn, f"Out-of-order Turn at record {seq}.")
                    continue
                # A surviving result reserves its Turn even when the user line was lost.
                if turn_id == self.last_turn_id + 1:
                    reserved_turn = turn_id
            try:
                turn = self._record(row, protocol, turn, turns)
            except (KeyError, TypeError, ValueError):
                self._gap(None if row.get("type") == "compaction" else turn, f"Invalid record {seq}.")
        missing = recorded_seq - self.last_seq - unnumbered
        if missing > 0:
            self._gap(turn, f"Missing records through {recorded_seq}.", missing)
        for saved in turns:
            self.unknown += saved.recover_results()
            if saved.duration_seconds is None:
                self.interrupted = True
        if self._summaries:
            self._select_summary(turns)
        self.last_turn_id = max(reserved_turn, self.last_turn_id)
        return turns

    def _select_summary(self, turns: list[SavedTurn]) -> None:
        steps = {step.seq: turn for turn in turns for step in turn.context_steps()}
        ordered = list(steps)
        positions = {seq: i for i, seq in enumerate(ordered)}
        for seq, summary in reversed(self._summaries):
            if summary.matches(steps, ordered, positions):
                self.compaction = summary
                break
            self._gap(None, f"Cannot restore compaction {seq}.")
        self._summaries.clear()

    def _compaction(self, turn: SavedTurn | None, row: dict[str, Any]) -> None:
        _require(row["turn_id"] == self.last_turn_id)
        step = row["step"]
        previous = turn.steps[-1].step if turn and turn.steps else 0
        rejected = row["source"] == "recovery" and step > 0
        if rejected:
            _require(turn is not None and turn.rejected_step is None and step == previous + 1)
        else:
            _require(step == previous or (step == 0 and row["source"] == "manual"))
        summary = _text(row, "summary")
        _require(extract_summary(f"<summary>\n{summary}\n</summary>", prefix=()) is not None)
        retained = row["retained_steps"]
        task_requests = row.get("task_request_seqs", [])
        _require(isinstance(task_requests, list))
        _require(isinstance(retained, list) and bool(retained))
        _require(all(type(seq) is int and 0 < seq < row["seq"] for seq in [
            *retained, *task_requests, row["covered_through"], row["request_seq"],
        ]))
        _require(row["plan_seq"] is None or type(row["plan_seq"]) is int and 0 < row["plan_seq"] <= retained[-1])
        source, before, after = row["source"], row["before_tokens"], row["after_tokens"]
        _require(source in get_args(CompactionSource) and type(before) is int and type(after) is int and before > after > 0)
        self._summaries.append((row["seq"], SavedCompaction(
            summary, row["covered_through"], retained, row["request_seq"], row["plan_seq"], source, before, after,
            task_requests,
        )))
        self._note(turn, CompactionFinished("completed", source=source, before_tokens=before, after_tokens=after))
        if turn is not None and rejected:
            turn.rejected_step = step

    def _record(
        self, row: dict[str, Any], protocol: str, turn: SavedTurn | None, turns: list[SavedTurn],
    ) -> SavedTurn | None:
        timestamp = datetime.fromisoformat(_text(row, "ts"))
        kind, turn_id, step = row["type"], row["turn_id"], row["step"]
        _require(type(turn_id) is int and turn_id > 0 and type(step) is int and step >= 0)
        if kind == "compaction":
            self._compaction(turn, row)
            return turn
        if kind == "task_turn" or (kind == "message" and row["role"] == "user"):
            _require(step == 1 and turn_id > self.last_turn_id and row["mode"] in get_args(AgentMode))
            user_input = None if kind == "task_turn" else _text(row, "content")
            turn = SavedTurn(turn_id, user_input, row["mode"], [], row["seq"], timestamp)
            turns.append(turn)
            self.last_turn_id = turn_id
            return turn

        last = turn.steps[-1] if turn and turn.steps else None
        if kind == "message" and row["role"] == "tool_result":
            call_id = _text(row, "tool_use_id")
            result = _saved_result(row)
            if (turn is None or turn_id != turn.turn_id or last is None or last.step != step
                    or call_id in last.results or not any(call.id == call_id for call in last.calls)):
                self._gap(turn, f"Unpaired result for {call_id} (Turn {turn_id}, Step {step})\n{result.result.to_json()}")
            else:
                last.results[call_id] = result
            return turn
        if turn is None or turn_id != turn.turn_id:
            raise ValueError("No matching Turn")
        if kind == "turn_end":
            _end_turn(turn, row)
            return None
        if kind == "tool_previews" and last is not None and last.step == step:
            _require(isinstance(row["previews"], dict) and len(last.results) == len(last.calls))
            previews = {}
            for call_id, preview in row["previews"].items():
                saved = last.results[call_id]
                _require(isinstance(preview["details"], dict))
                previews[call_id] = replace(saved.result, output=_text(preview, "output"), details=preview["details"])
            for call_id, result_preview in previews.items():
                last.results[call_id].preview = result_preview
        elif kind == "message" and row["role"] == "assistant":
            expected = last.step + 1 if last else 1
            _require(step == expected + (expected == turn.rejected_step) and (last is None or bool(last.calls)))
            turn.steps.append(_assistant(row, protocol))
        else:
            raise ValueError("Unexpected session record")
        return turn
