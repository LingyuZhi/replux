"""User commands submitted from the prompt."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import re
from typing import Literal, Protocol

from replux.config import REASONING_EFFORTS, ReasoningEffort
from replux.environment import current_git_branch
from replux.llm import AgentMode, LLMClient
from replux.permissions import PERMISSION_MODES, PermissionMode, validate_permission_mode
from replux.skills import ActivateSkill, SkillCatalog, SkillEntry


TaskKind = Literal["reply", "compact"] | ActivateSkill


@dataclass(frozen=True)
class ParsedCommand:
    raw: str
    name: str
    arguments: str


class CommandParser:
    @staticmethod
    def parse(text: str) -> ParsedCommand | None:
        if not text.startswith("/"):
            return None
        if text.rstrip() == "/":
            return ParsedCommand(text, "help", "")
        match = re.match(r"/([\w-]+)(?=\s|$)", text)
        if match is None:
            return None
        arguments = text[match.end():].lstrip(" \t").removeprefix("\n")
        return ParsedCommand(text, match[1], arguments)


@dataclass(frozen=True)
class CommandResult:
    """Local output goes to the Transcript unless it has a temporary panel title."""

    content: str
    panel_title: str | None = None
    keep_draft: bool = False


@dataclass(frozen=True)
class ArgumentCandidates:
    """Values for the current argument, following any already completed arguments."""

    typed: str
    values: tuple[str, ...]
    preceding: str = ""
    needs_more: bool = False
    allow_custom: bool = False


@dataclass(frozen=True)
class Command:
    name: str
    description: str
    usage: str
    type: Literal["local", "local.ui", "prompt"]
    handler: Callable[["CommandContext"], CommandResult | Awaitable[CommandResult | None] | None]
    aliases: tuple[str, ...] = ()
    argument_hint: str = ""
    hidden: bool = False
    candidates: tuple[str, ...] | Callable[["CommandContext"], ArgumentCandidates] = ()
    busy_policy: Literal["deny", "allow", "queue"] = "deny"


class CommandRegistry:
    """Names and aliases share a single case-insensitive namespace."""

    def __init__(self) -> None:
        self._commands: list[Command] = []
        self._names: dict[str, Command] = {}

    def register(self, command: Command) -> None:
        names: dict[str, Command] = {}
        for name in (command.name, *command.aliases):
            key = name.casefold()
            if key in self._names or key in names:
                raise ValueError(f"Duplicate command name or alias: /{name}")
            names[key] = command
        self._names.update(names)
        self._commands.append(command)

    def get(self, name: str) -> Command | None:
        return self._names.get(name.casefold())

    def complete(self, prefix: str = "") -> list[Command]:
        """List visible commands, preferring exact matches, then names, then aliases."""
        prefix = prefix.casefold()
        exact = self.get(prefix)
        matches: list[Command] = []
        aliases = []
        for command in self._commands:
            if command.hidden:
                continue
            if command is exact:
                matches.insert(0, command)
            elif command.name.casefold().startswith(prefix):
                matches.append(command)
            elif any(alias.casefold().startswith(prefix) for alias in command.aliases):
                aliases.append(command)
        return matches + aliases


class UIController(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def is_busy(self) -> bool: ...

    @property
    def is_cleaning_up(self) -> bool: ...

    def command_warning(self, message: str) -> None: ...
    def show_result(self, result: CommandResult) -> None: ...
    def open_menu(self, menu: Literal["memory", "session"]) -> None: ...
    def show_tasks(self, task_id: str | None = None) -> None: ...
    def cancel_task(self, task_id: str) -> None: ...
    async def new_session(self) -> None: ...
    def exit(self) -> None: ...
    def switch_agent_mode(self, mode: AgentMode, task: str) -> None: ...
    def show_permission_mode(self) -> None: ...
    def switch_permission_mode(self, mode: PermissionMode) -> None: ...
    def show_model_menu(self) -> None: ...
    def switch_model(self, model: str, effort: ReasoningEffort | None = None) -> None: ...
    def submit_task(self, text: str, *, kind: TaskKind = "reply") -> None: ...
    def queue_compaction(self, focus: str) -> None: ...


@dataclass(frozen=True)
class CommandContext:
    input: ParsedCommand
    registry: CommandRegistry
    ui: UIController
    agent: LLMClient


class InvalidArguments(ValueError):
    """Show the command's usage and leave the input in place."""


class CommandDispatcher:
    def __init__(self, registry: CommandRegistry, ui: UIController, agent: LLMClient) -> None:
        self.registry = registry
        self.ui = ui
        self.agent = agent

    def _context(self, parsed: ParsedCommand) -> CommandContext:
        return CommandContext(parsed, self.registry, self.ui, self.agent)

    def argument_candidates(self, command: Command, parsed: ParsedCommand) -> ArgumentCandidates:
        source = command.candidates
        if callable(source):
            return source(self._context(parsed))
        return ArgumentCandidates(parsed.arguments.lstrip(), source)

    def disabled_reason(self, command: Command) -> str | None:
        if not self.ui.is_busy:
            return None
        if command.busy_policy == "deny":
            return f"Cancel the active Turn and wait for cleanup before using /{command.name}."
        if command.busy_policy == "queue" and self.ui.is_cleaning_up:
            return "Wait for cleanup before requesting compaction."
        return None

    def dispatch(self, text: str) -> Awaitable[None] | None:
        """Submit tasks immediately and return any pending command work to the caller."""
        parsed = CommandParser.parse(text)
        if parsed is None:
            if text.strip() and not self.ui.is_busy:
                self.ui.submit_task(text)
            return None
        command = self.registry.get(parsed.name)
        if command is None:
            self.ui.command_warning(f"Unknown command: /{parsed.name}. Try /help.")
            return None
        if reason := self.disabled_reason(command):
            self.ui.command_warning(reason)
            return None
        try:
            if parsed.arguments.strip() and not command.argument_hint:
                raise InvalidArguments
            result = command.handler(self._context(parsed))
        except InvalidArguments:
            self.ui.command_warning(f"Usage: {command.usage}")
            return None
        if isinstance(result, Awaitable):
            return self._finish_async(command, result)
        self._finish(command, result)
        return None

    async def _finish_async(self, command: Command, result: Awaitable[CommandResult | None]) -> None:
        self._finish(command, await result)

    def _finish(self, command: Command, result: CommandResult | None) -> None:
        if command.type == "local":
            assert result is not None
            self.ui.show_result(result)


def _help(context: CommandContext) -> CommandResult:
    lines = ["Commands"]
    for command in context.registry.complete():
        aliases = ", ".join(f"/{alias}" for alias in command.aliases)
        usage = command.usage + (f" ({aliases})" if aliases else "")
        if command.busy_policy == "deny":
            usage += " · idle only"
        lines.append(f"{usage}  {command.description}")
        if command.argument_hint:
            lines.append(f"  {command.argument_hint}")
    lines.extend((
        "",
        "Keyboard shortcuts",
        "  ↑ / ↓               Select a suggestion",
        "  Tab / click         Fill in a suggestion without submitting",
        "  Enter               Complete a prefix or submit a selection, command or message",
        "  Ctrl+J              Insert a new line",
        "  Ctrl+T              View tasks and usage",
        "  Tab / Shift+Tab     Move focus when suggestions are closed",
        "  PageUp / PageDown   Scroll the focused view",
        "  Home / End          Jump to the top or bottom",
        "  Esc                 Close a menu, skip questions, deny a request, or cancel the Turn",
        "  Ctrl+C              Cancel the Turn or quit when idle",
    ))
    return CommandResult("\n".join(lines), panel_title="Help")


async def _status(context: CommandContext) -> CommandResult:
    agent = context.agent
    meta = agent.session.meta
    branch = await asyncio.to_thread(current_git_branch, meta.cwd)
    budget = agent.context_budget()
    lines = (
        f"Model: {agent.skill_model(context.ui.model)}",
        f"Reasoning effort: {agent.reasoning_effort}",
        f"Mode: {agent.mode.title()} Mode",
        f"Permissions: {agent.permission_mode}",
        f"Context: ~{budget.input_tokens} / {budget.context_window} tokens",
        "",
        f"Session: {meta.title}",
        f"Session ID: {meta.id}",
        f"Working directory: {meta.cwd}",
        f"Git branch: {branch}",
        "",
        "MCP servers",
        _mcp_status(agent),
    )
    return CommandResult("\n".join(lines), panel_title="Status")


def _task_candidates(context: CommandContext) -> ArgumentCandidates:
    cancel = context.input.name.casefold() == "taskcancel"
    ids = tuple(key for key, task in context.agent.tasks.all.items() if not cancel or task.status == "running")
    return ArgumentCandidates(context.input.arguments.strip(), ids)


def _task_command(context: CommandContext) -> None:
    parts = context.input.arguments.split()
    if len(parts) != 1:
        raise InvalidArguments
    task_id = parts[0]
    task = context.agent.tasks.all.get(task_id)
    if task is None:
        context.ui.command_warning(f"Unknown Task ID: {task_id}. Use /tasks to list tasks.")
    elif context.input.name.casefold() == "taskinfo":
        context.ui.show_tasks(task_id)
    elif task.status != "running":
        context.ui.command_warning(f"Task {task_id} is already {task.status}.")
    else:
        context.ui.cancel_task(task_id)


def _compact(context: CommandContext) -> None:
    focus = context.input.arguments
    if context.ui.is_busy:
        context.ui.queue_compaction(focus)
    else:
        context.ui.submit_task(focus, kind="compact")


def _model_candidates(context: CommandContext) -> ArgumentCandidates:
    parts = re.split(r"\s+", context.input.arguments.lstrip())
    if len(parts) == 1:
        return ArgumentCandidates(parts[0], context.agent.model_choices, allow_custom=True)
    if len(parts) == 2:
        return ArgumentCandidates(parts[1], REASONING_EFFORTS, preceding=f"{parts[0]} ")
    return ArgumentCandidates("", ())


def _model(context: CommandContext) -> None:
    parts = context.input.arguments.split()
    if not parts:
        context.ui.show_model_menu()
    elif len(parts) == 1:
        context.ui.switch_model(parts[0])
    elif len(parts) == 2 and parts[1] in REASONING_EFFORTS:
        context.ui.switch_model(parts[0], parts[1])
    else:
        raise InvalidArguments


def _permission(context: CommandContext) -> None:
    parts = context.input.arguments.split()
    if not parts:
        context.ui.show_permission_mode()
        return
    if len(parts) != 1:
        raise InvalidArguments
    try:
        mode = validate_permission_mode(parts[0])
    except ValueError as error:
        context.ui.command_warning(str(error))
        return
    context.ui.switch_permission_mode(mode)


_MCP_ACTIONS = ("tools", "reconnect")


def _mcp_parts(arguments: str) -> list[str]:
    # Only the first separator belongs to the action. The server name may start with spaces.
    return re.split(r"\s", arguments.lstrip(), maxsplit=1)


def _mcp_candidates(context: CommandContext) -> ArgumentCandidates:
    parts = _mcp_parts(context.input.arguments)
    if len(parts) == 1:
        return ArgumentCandidates(parts[0], _MCP_ACTIONS, needs_more=True)
    if parts[0] not in _MCP_ACTIONS:
        return ArgumentCandidates("", ())
    return ArgumentCandidates(parts[1], tuple(context.agent.mcp_servers), preceding=f"{parts[0]} ")


def _mcp_status(agent: LLMClient) -> str:
    lines = []
    for name, status in agent.mcp_servers.items():
        line = (
            f"{name} ({status.transport}) {status.state} · "
            f"{len(status.tools)} available, {len(status.loaded)} loaded"
        )
        if status.error:
            line += f" · {status.error}"
        if status.tool_errors:
            line += f" · {len(status.tool_errors)} skipped (see /mcp tools {name})"
        lines.append(line)
    return "\n".join(lines) or "No MCP servers configured."


def _mcp(context: CommandContext) -> CommandResult:
    parts = _mcp_parts(context.input.arguments)
    if not parts[0]:
        return CommandResult(_mcp_status(context.agent))
    if len(parts) != 2 or parts[0] not in _MCP_ACTIONS or not parts[1].strip():
        raise InvalidArguments
    action, name = parts
    servers = context.agent.mcp_servers
    # A configured name can itself start or end with spaces.
    if name not in servers:
        name = name.strip()
    if action == "reconnect":
        try:
            context.agent.reconnect_mcp(name)
        except ValueError as error:
            return CommandResult(str(error), keep_draft=True)
        return CommandResult(f"Reconnecting to {name}…")
    if name not in servers:
        return CommandResult(f"Unknown MCP server: {name}", keep_draft=True)
    status = servers[name]
    if not status.tools and not status.tool_errors:
        return CommandResult(f"{name} ({status.state}) · {status.error or 'No tools available.'}")
    lines = [f"{name} tools"]
    for tool in status.tools:
        lines.append(f"  {tool} ({'loaded' if tool in status.loaded else 'not loaded'})")
    lines.extend(f"  Skipped {reason}" for reason in status.tool_errors)
    return CommandResult("\n".join(lines))


def _skill_parts(arguments: str) -> list[str]:
    return re.split(r"\s+", arguments.casefold().lstrip())


def _skill_candidates(context: CommandContext) -> ArgumentCandidates:
    parts = _skill_parts(context.input.arguments)
    if len(parts) == 1:
        return ArgumentCandidates(parts[0], ("list", "info", "reload", "off"), needs_more=True)
    if len(parts) == 2 and parts[0] == "info":
        names = tuple(dict.fromkeys((*context.agent.skills, *context.agent.active_skills)))
        return ArgumentCandidates(parts[1], names, preceding="info ")
    if len(parts) == 2 and parts[0] == "off":
        deactivatable = tuple(
            name for name, item in context.agent.active_skills.items() if item.skill.scope == "session"
        )
        return ArgumentCandidates(parts[1], deactivatable, preceding="off ")
    return ArgumentCandidates("", ())


def _append_skill_metadata(lines: list[str], entry: SkillEntry, detail: CommandContext | None) -> None:
    skill = entry.skill
    if skill is None:
        return
    lines.append(
        f"  user-invocable: {str(skill.user_invocable).lower()} · "
        f"disable-model-invocation: {str(skill.disable_model_invocation).lower()}"
    )
    if not entry.allow_implicit_invocation:
        lines.append("  agents/openai.yaml policy.allow_implicit_invocation: false")
    if detail is not None:
        model = detail.agent.skill_model(detail.ui.model, skill)
        if skill.model == "inherit":
            model = f"inherit ({model})"
        history: str = skill.history
        if skill.history == "recent":
            history = f"recent · recentTurns: {skill.recent_turns}"
        elif skill.mode == "inline":
            history = "none (inline uses the current conversation)"
        tools = "unrestricted"
        if "allowed_tools" in skill.model_fields_set:
            tools = f"[{', '.join(skill.allowed_tools)}]"
        lines.extend((
            f"  {skill.description}",
            f"  mode: {skill.mode} · scope: {skill.scope} · model: {model} · history: {history}",
            f"  allowedTools: {tools}",
            f"  allowed-tools: {skill.external_tools or 'none'} (no permissions granted)",
        ))
        if entry.tools:
            declared = ", ".join(f"{tool.name} ({tool.entrypoint})" for tool in entry.tools)
            lines.append(f"  tools: {declared}")


def _skill(context: CommandContext) -> CommandResult:
    parts = _skill_parts(context.input.arguments.rstrip())
    if parts == ["reload"]:
        warnings = context.agent.reload_skills()
        catalog = context.agent.skills
        available = sum(1 for entries in catalog.values() if entries[0].skill is not None)
        errors = sum(1 for entries in catalog.values() if entries[0].skill is None)
        summary = f"Reloaded Skills: {available} available"
        if errors:
            summary += f", {errors} error{'s' if errors != 1 else ''}"
        summary += "."
        if warnings:
            return CommandResult("\n\n".join((summary, *warnings)))
        return CommandResult(summary)
    catalog = context.agent.skills
    active = context.agent.active_skills
    if len(parts) == 2 and parts[0] == "off":
        name = parts[1]
        if not context.agent.deactivate_skill(name):
            return CommandResult(f"Skill is not active: {name}", keep_draft=True)
        return CommandResult(f"Deactivated Skill: {name}.")
    if parts == ["list"]:
        names = list(dict.fromkeys((*catalog, *active)))
    elif len(parts) == 2 and parts[0] == "info":
        names = parts[1:]
        if names[0] not in catalog and names[0] not in active:
            return CommandResult(f"Unknown Skill: {names[0]}", keep_draft=True)
    else:
        raise InvalidArguments
    detail = context if parts[0] == "info" else None
    lines: list[str] = []
    for name in names:
        active_item = active.get(name)
        entries = catalog.get(name, ())
        if not entries and active_item is not None:
            entry = active_item.entry
            lines.append(f"{name} · active ({active_item.skill.scope}, removed) · {entry.source} · {entry.path}")
            _append_skill_metadata(lines, entry, detail)
            continue
        for index, entry in enumerate(entries):
            skill = entry.skill
            status = "shadowed" if index else "available"
            if entry.error:
                status = ("shadowed · " if index else "") + f"error: {entry.error}"
            elif not index and skill is not None:
                command = context.registry.get(name)
                if command and command.handler is not _invoke_skill:
                    status = f"shadowed by /{command.name}"
                elif skill.manual_restriction:
                    status = f"manual invocation disabled ({skill.manual_restriction})"
            differs = not index and active_item is not None and active_item.entry != entry
            if not index and active_item is not None:
                if differs:
                    status = f"active ({active_item.skill.scope}, differs from catalog) · {status}"
                else:
                    tag = f"active ({active_item.skill.scope})"
                    status = tag if status == "available" else f"{tag} · {status}"
            lines.append(f"{name} · {status} · {entry.source} · {entry.path}")
            _append_skill_metadata(lines, entry, detail)
            if differs:
                assert active_item is not None
                if detail is not None or active_item.entry.path != entry.path:
                    lines.append(f"  active version: {active_item.entry.source} · {active_item.entry.path}")
                if detail is not None:
                    _append_skill_metadata(lines, active_item.entry, detail)
    return CommandResult("\n".join(lines) or "No Skills found.")


def _invoke_skill(context: CommandContext) -> None:
    command = context.input
    entry = context.agent.resolve_skill(command.name)
    if entry is None:
        context.ui.command_warning(f"Unknown command: /{command.name}. Try /help.")
        return
    if reason := entry.manual_error:
        context.ui.show_result(CommandResult(reason, keep_draft=True))
        return
    # Only the first separator belongs to the command. Keep any indentation after it.
    arguments = command.raw[len(command.name) + 2:]
    context.ui.submit_task(command.raw, kind=ActivateSkill(entry, arguments))


def create_command_registry(skills: SkillCatalog | None = None) -> CommandRegistry:
    registry = CommandRegistry()
    catalog = skills or {}

    def register_skill(name: str, usage: str, hint: str) -> None:
        entry = catalog[name][0]
        registry.register(Command(
            name=name, description=entry.skill.description if entry.skill else "",
            usage=usage, argument_hint=hint, type="prompt", handler=_invoke_skill, hidden=bool(entry.manual_error),
        ))

    registry.register(Command(
        name="help", aliases=("h",), description="Show commands and keyboard shortcuts.", usage="/help",
        type="local", handler=_help, busy_policy="allow",
    ))
    registry.register(Command(
        name="status", description="Show the model, context budget, session and workspace.", usage="/status",
        type="local", handler=_status, busy_policy="allow",
    ))
    registry.register(Command(
        name="plan", description="Explore and plan with one-time approval for extra checks.", usage="/plan [task]",
        argument_hint="Add a task to start planning immediately.",
        type="local.ui", handler=lambda ctx: ctx.ui.switch_agent_mode("plan", ctx.input.arguments),
    ))
    registry.register(Command(
        name="work", description="Switch to Work Mode.", usage="/work [task]",
        argument_hint="Add a task to start work immediately.",
        type="local.ui", handler=lambda ctx: ctx.ui.switch_agent_mode("work", ctx.input.arguments),
    ))
    if "review" in catalog:
        register_skill("review", "/review [focus]", "Add a focus for the review.")
    registry.register(Command(
        name="compact", aliases=("compress",), description="Summarize older context and keep the Transcript.",
        usage="/compact [focus]", argument_hint="Describe what to keep. Can be queued once per Turn.",
        type="prompt", busy_policy="queue", handler=_compact,
    ))
    registry.register(Command(
        name="session", aliases=("sessions",), description="Open the session menu.", usage="/session",
        type="local.ui", handler=lambda ctx: ctx.ui.open_menu("session"),
    ))
    registry.register(Command(
        name="memory", description="View and manage project and user memories.", usage="/memory",
        type="local.ui", handler=lambda ctx: ctx.ui.open_menu("memory"),
    ))
    registry.register(Command(
        name="model", description="Choose a model and reasoning effort for this run.", usage="/model [id [effort]]",
        type="local.ui", handler=_model, candidates=_model_candidates,
        argument_hint="Effort: " + ", ".join(REASONING_EFFORTS) + ". Omit it to keep the current setting.",
    ))
    registry.register(Command(
        name="permission", aliases=("permissions",), description="Show or change the permission mode.",
        usage="/permission [mode]", type="local.ui", handler=_permission,
        argument_hint=", ".join(PERMISSION_MODES), candidates=PERMISSION_MODES,
    ))
    registry.register(Command(
        name="mcp", description="Show MCP server status, list tools or reconnect.",
        usage="/mcp [tools <server> | reconnect <server>]", argument_hint="Use the server name shown by /mcp.",
        candidates=_mcp_candidates,
        type="local", handler=_mcp,
    ))
    registry.register(Command(
        name="clear", aliases=("new",), description="Start a new session and keep the current one in history.",
        usage="/clear", type="local.ui", handler=lambda ctx: ctx.ui.new_session(),
    ))
    registry.register(Command(
        name="exit", aliases=("quit",), description="Exit Replux.", usage="/exit",
        type="local.ui", handler=lambda ctx: ctx.ui.exit(),
    ))
    registry.register(Command(
        name="skill", description="List, inspect, reload or deactivate Skills.",
        usage="/skill list | info <name> | reload | off <name>",
        argument_hint="Use list, info <name>, reload or off <name>.", candidates=_skill_candidates,
        type="local", handler=_skill,
    ))
    registry.register(Command(
        name="tasks", description="View tasks and usage (Ctrl+T).", usage="/tasks",
        type="local.ui", handler=lambda ctx: ctx.ui.show_tasks(), busy_policy="allow",
    ))
    registry.register(Command(
        name="taskinfo", description="View task details and usage.", usage="/taskinfo <id>",
        type="local.ui", handler=_task_command, busy_policy="allow",
        argument_hint="Choose a Task ID from /tasks.", candidates=_task_candidates,
    ))
    registry.register(Command(
        name="taskcancel", description="Stop one task.", usage="/taskcancel <id>",
        type="local.ui", handler=_task_command, busy_policy="allow",
        argument_hint="Choose a running Task ID from /tasks.", candidates=_task_candidates,
    ))
    for name in catalog:
        if not registry.get(name):
            register_skill(name, f"/{name} [arguments]", "Add arguments for this Skill.")
    return registry
