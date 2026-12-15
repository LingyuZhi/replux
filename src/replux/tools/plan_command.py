"""Check a deliberately small Bash language before any part of a Plan call runs.

Environment references, pipelines, read-only redirections, and AND lists are supported here.
Re-quoting parsed words keeps checked argument boundaries identical to execution.
Command rules follow the Bash, coreutils, grep, ripgrep, find, and Git manuals;
see PLAN_MODE.md for sources and the supported subset.
"""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
import re
import shlex
from typing import Literal

from replux.tools.base import FILE_OPERATION_TIMEOUT_SECONDS, OUTPUT_LIMIT_BYTES, PlanVerification
from replux.tools.process import run_process_group


class PlanCommandError(ValueError):
    """The command is outside the supported Plan Mode operations."""


@dataclass
class _Command:
    connector: Literal["", "&&", "|"] = ""
    words: list[str] = field(default_factory=list)
    redirections: list[tuple[str, str]] = field(default_factory=list)


async def checked_plan_command(
    command: str, *, cwd: Path, env: Mapping[str, str],
    timeout_seconds: float = FILE_OPERATION_TIMEOUT_SECONDS, review: bool = False,
) -> tuple[str, PlanVerification | None]:
    """Return literal Bash and the approval required for a single verification."""
    commands = _literal_commands(command, env)
    if len(commands) == 1 and not commands[0].redirections and "$" not in command:
        words = commands[0].words
        if verification := _plan_verification(words, cwd):
            return shlex.join(["command", *words]), verification
    checked = [
        (_check_command(item.words, review=review),
         _check_redirections(item.redirections, piped_input=item.connector == "|"))
        for item in commands
    ]
    for item in commands:
        words = item.words
        if words[0] == "git" and cwd.is_dir():
            prefix, subcommand, _ = _git_parts(words[1:])
            if subcommand in {"status", "diff", "ls-files"}:
                await _check_git_filters(prefix, cwd, min(timeout_seconds, FILE_OPERATION_TIMEOUT_SECONDS), env)
    return "".join(
        (f" {item.connector} " if item.connector else "") + ("GREP_OPTIONS='' " if words[0] == "grep" else "")
        + shlex.join(["command", *words]) + redirections
        for item, (words, redirections) in zip(commands, checked, strict=True)
    ), None


def _literal_commands(source: str, env: Mapping[str, str]) -> list[_Command]:
    commands = [_Command()]
    word: list[tuple[str, bool]] = []
    started = False
    io_number = True
    redirection: str | None = None
    quote: str | None = None
    index = 0

    def finish_word() -> None:
        nonlocal started, io_number, redirection
        if started:
            values = _expand_word(word)
            if "POSIXLY_CORRECT" in env:
                quoted = any(not value and not split for value, split in word)
                if redirection is not None:
                    # POSIX redirects skip splitting but still remove implicit nulls.
                    if quoted or any(value for value, _ in word):
                        values = ["".join(value for value, _ in word)]
                elif quoted and any(split for _, split in word):
                    raise PlanCommandError(
                        "Mixed quoted and unquoted variable fragments are not supported in POSIX mode. "
                        "Quote the whole word."
                    )
            if redirection is None:
                commands[-1].words.extend(values)
            else:
                if len(values) != 1:
                    raise PlanCommandError("A redirection target must expand to exactly one word; quote the variable.")
                commands[-1].redirections.append((redirection, values[0]))
                redirection = None
            word.clear()
            started = False
            io_number = True

    while index < len(source):
        char = source[index]
        if ord(char) < 32 and char != "\t":
            raise PlanCommandError("Control characters and multiline Bash are not supported in Plan Mode.")
        if quote == "'":
            if char == "'":
                quote = None
            else:
                word.append((char, False))
        elif quote == '"':
            if char == '"':
                quote = None
            elif char == "$":
                value, index = _parameter(source, index, env)
                word.append((value, False))
            elif char == "`":
                raise PlanCommandError("Command substitution is not supported in Plan Mode.")
            elif char == "\\" and index + 1 < len(source) and source[index + 1] in '$`"\\':
                index += 1
                word.append((source[index], False))
            else:
                word.append((char, False))
        elif char in " \t":
            finish_word()
        elif source.startswith("&&", index) or char == "|":
            finish_word()
            connector: Literal["&&", "|"] = "&&" if char == "&" else "|"
            if char == "|" and source[index:index + 2] in {"||", "|&"}:
                raise PlanCommandError("Only | pipelines and && lists are supported in Plan Mode.")
            if redirection is not None:
                raise PlanCommandError("Each redirection must have a literal target.")
            if not commands[-1].words:
                raise PlanCommandError(f"Each side of {connector} must contain a command.")
            commands.append(_Command(connector=connector))
            index += len(connector) - 1
        elif char in "'\"":
            started = True
            io_number = False
            quote = char
            word.append(("", False))
        elif char == "\\":
            index += 1
            if index == len(source) or ord(source[index]) < 32:
                raise PlanCommandError("Incomplete escapes and line continuations are not supported in Plan Mode.")
            started = True
            io_number = False
            word.append((source[index], False))
        elif char == "$":
            started = True
            io_number = False
            value, index = _parameter(source, index, env)
            if any(char in value for char in "*?["):
                raise PlanCommandError("Unquoted variable filename expansion characters are not supported; quote it.")
            word.append((value, True))
        elif char in "<>":
            descriptor = ""
            if started and io_number:
                descriptor = "".join(value for value, _ in word)
                word.clear()
                started = False
            else:
                finish_word()
            if redirection is not None:
                raise PlanCommandError("Each redirection must have a literal target.")
            operator = next(
                value for value in ("<<<", "<<-", "<<", "<&", "<>", ">>", ">|", ">&", "<", ">")
                if source.startswith(value, index)
            )
            redirection = descriptor + operator
            index += len(operator) - 1
        elif char in "&;()":
            raise PlanCommandError(f"Shell operator {char!r} is not supported in Plan Mode.")
        elif char in "`*?[]{}~#!":
            raise PlanCommandError(
                f"Unquoted shell syntax {char!r} is not supported in Plan Mode yet. Quote literal arguments."
            )
        else:
            started = True
            io_number = io_number and char in "0123456789"
            word.append((char, False))
        index += 1
    if quote is not None:
        raise PlanCommandError("The command has an unclosed quote.")
    finish_word()
    if redirection is not None:
        raise PlanCommandError("Each redirection must have a literal target.")
    if not commands[-1].words:
        raise PlanCommandError("Expected a command, including after && or |.")
    return commands


def _expand_word(parts: list[tuple[str, bool]]) -> list[str]:
    """Split only unquoted expansion text on Bash's initial IFS whitespace."""
    if not any(text for text, _ in parts):
        return [""] if any(not split for _, split in parts) else []
    fields: list[str] = []
    current: list[str] = []
    for text, split in parts:
        if not split:
            if text:
                current.append(text)
            continue
        for char in text:
            if char in " \t\n":
                if current:
                    fields.append("".join(current))
                    current.clear()
            else:
                current.append(char)
    if current:
        fields.append("".join(current))
    return fields


_BASH_PARAMETERS = set((
    "_ BASHOPTS BASHPID COPROC DIRSTACK EPOCHREALTIME EPOCHSECONDS EUID FUNCNAME GROUPS HISTCMD "
    "HISTFILE HISTFILESIZE HISTSIZE HOSTNAME HOSTTYPE IFS LINENO MACHTYPE MAILCHECK OLDPWD OPTARG "
    "OPTERR OPTIND OSTYPE PIPESTATUS PPID PS0 PS1 PS2 PS3 PS4 PWD RANDOM SECONDS SHELL SHELLOPTS SHLVL SRANDOM UID"
).split())


def _parameter(source: str, index: int, env: Mapping[str, str]) -> tuple[str, int]:
    start = index + 1
    if start < len(source) and source[start] == "{":
        end = source.find("}", start + 1)
        name = source[start + 1:end] if end != -1 else ""
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name) is None:
            raise PlanCommandError("Only $NAME and ${NAME} environment references are supported in Plan Mode.")
    else:
        match = re.match(r"[a-zA-Z_][a-zA-Z_0-9]*", source[start:])
        if match is None:
            raise PlanCommandError("Only $NAME and ${NAME} environment references are supported in Plan Mode.")
        name = match.group()
        end = start + len(name) - 1
    if name.startswith(("BASH", "COMP_")) or name in _BASH_PARAMETERS:
        raise PlanCommandError(f"Bash-managed variable {name!r} cannot be confirmed from the environment.")
    if name not in env and name in {"HOME", "PATH", "TERM"}:
        raise PlanCommandError(f"Bash may initialize {name!r}; its value cannot be confirmed from the environment.")
    return env.get(name, ""), end


def _check_redirections(redirections: list[tuple[str, str]], *, piped_input: bool) -> str:
    # The process runner closes stdin; later pipeline stages receive a readable pipe.
    descriptors = {1: "output", 2: "output"}
    if piped_input:
        descriptors[0] = "input"
    for operator, target in redirections:
        match = re.fullmatch(r"([0-9]?)(<|<&|>&)", operator)
        if match is None:
            raise PlanCommandError(
                f"Redirection {operator + target!r} is not a supported read-only redirection; "
                "file output and unknown forms are refused."
            )
        number, kind = match.groups()
        descriptor = int(number) if number else (0 if kind.startswith("<") else 1)
        direction = "input" if kind.startswith("<") else "output"
        if kind == "<":
            if target.startswith(("/dev/tcp/", "/dev/udp/", "/dev/fd/")) or target in {
                "/dev/stdin", "/dev/stdout", "/dev/stderr",
            }:
                raise PlanCommandError("Special network and descriptor paths are not supported as input targets.")
        elif target == "-":
            descriptors.pop(descriptor, None)
            continue
        elif re.fullmatch(r"[0-9]", target) is None or descriptors.get(int(target)) != direction:
            raise PlanCommandError(
                f"Redirection {operator + target!r} requires a known {direction} descriptor; "
                "output files and unconfirmed descriptors are refused."
            )
        descriptors[descriptor] = direction
    return "".join(f" {operator}{shlex.quote(target)}" for operator, target in redirections)


def _flags(short: str = "", long: str = "") -> dict[str, str | None]:
    return {**{f"-{char}": None for char in short}, **{f"--{name}": None for name in long.split()}}


_COUNT = r"[+-]?[0-9]+"
_TEXT = r"[\s\S]*"
_RULES: dict[str, dict[str, str | None]] = {
    "pwd": _flags("LP"),
    "ls": {
        **_flags("aAbBcCdFghHilLmnpqQrRsStTuUvx1", "all almost-all directory human-readable recursive reverse"),
        "--color": r"always|auto|never", "--sort": r"none|size|time|version|extension",
        "--time": r"atime|access|use|ctime|status|birth|creation", "--width": _COUNT,
    },
    "cat": _flags("AbBenstTuvE", "number number-nonblank squeeze-blank show-ends show-tabs show-nonprinting show-all"),
    "head": {
        **_flags("qv", "quiet silent verbose"),
        "-n": _COUNT, "--lines": _COUNT, "-c": _COUNT, "--bytes": _COUNT,
    },
    "tail": {
        **_flags("qvr", "quiet silent verbose"),
        "-n": _COUNT, "--lines": _COUNT, "-c": _COUNT, "--bytes": _COUNT,
    },
    "wc": _flags("clmwL", "bytes chars lines words max-line-length"),
    "grep": {
        **_flags("EFGivwxcLlnHhsoqabrRIsz", "extended-regexp fixed-strings basic-regexp ignore-case invert-match "
                 "word-regexp line-regexp count files-without-match files-with-matches line-number "
                 "with-filename no-filename only-matching quiet silent text recursive dereference-recursive "
                 "no-messages null null-data line-buffered"),
        "-e": _TEXT, "--regexp": _TEXT, "-f": _TEXT, "--file": _TEXT,
        "-A": _COUNT, "--after-context": _COUNT, "-B": _COUNT, "--before-context": _COUNT,
        "-C": _COUNT, "--context": _COUNT, "-m": _COUNT, "--max-count": _COUNT,
        "--include": _TEXT, "--exclude": _TEXT, "--exclude-dir": _TEXT, "--exclude-from": _TEXT,
        "--color": r"always|auto|never", "--colour": r"always|auto|never",
    },
    "rg": {
        **_flags("FivwxcLlnNHhoqabsISUu0", "fixed-strings ignore-case smart-case case-sensitive invert-match "
                 "word-regexp line-regexp count count-matches files-without-match files-with-matches "
                 "line-number no-line-number with-filename no-filename only-matching quiet text "
                 "hidden no-ignore no-ignore-vcs no-ignore-parent no-ignore-global files follow "
                 "multiline multiline-dotall null null-data json stats no-heading heading no-config"),
        "-e": _TEXT, "--regexp": _TEXT, "-f": _TEXT, "--file": _TEXT,
        "-g": _TEXT, "--glob": _TEXT, "--iglob": _TEXT, "-t": _TEXT, "--type": _TEXT,
        "-T": _TEXT, "--type-not": _TEXT, "-r": _TEXT, "--replace": _TEXT,
        "-A": _COUNT, "--after-context": _COUNT, "-B": _COUNT, "--before-context": _COUNT,
        "-C": _COUNT, "--context": _COUNT, "-m": _COUNT, "--max-count": _COUNT,
        "-M": _COUNT, "--max-columns": _COUNT, "--max-depth": _COUNT,
        "-j": _COUNT, "--threads": _COUNT, "--color": r"always|auto|never|ansi",
    },
}

_FIND_RULES: dict[str, str | None] = {
    **{name: None for name in (
        "-print", "-print0", "-ls", "-prune", "-quit", "-true", "-false", "-empty", "-depth", "-xdev", "-mount",
        "-a", "-and", "-o", "-or", "-not", "!", "(", ")",
    )},
    **{name: _TEXT for name in ("-name", "-iname", "-path", "-ipath", "-regex", "-iregex", "-newer")},
    **{name: _COUNT for name in ("-maxdepth", "-mindepth", "-mtime", "-mmin", "-atime", "-amin", "-ctime", "-cmin")},
    "-type": r"[bcdpfls]", "-size": r"[+-]?[0-9]+[bcwkMG]?",
}

_GIT_DIFF_RULES: dict[str, str | None] = {
    **_flags("pUsbwaR", "patch no-patch raw patch-with-stat numstat shortstat stat name-only name-status summary "
             "check binary full-index color-moved no-color no-ext-diff no-textconv no-renames "
             "ignore-all-space ignore-space-change ignore-space-at-eol ignore-blank-lines cached staged "
             "exit-code quiet relative"),
    "-U": _COUNT, "--unified": _COUNT, "-S": _TEXT, "-G": _TEXT,
    "--diff-filter": r"[ACDMRTUXBacdmrtuxb*]+", "--color": r"always|auto|never",
    "--word-diff-regex": _TEXT,
}
_GIT_LOG_RULES: dict[str, str | None] = {
    **_flags("", "oneline graph all branches tags remotes decorate no-decorate reverse first-parent merges "
             "no-merges no-walk no-show-signature abbrev-commit"),
    "-n": _COUNT, "--max-count": _COUNT, "--skip": _COUNT,
    "--since": _TEXT, "--until": _TEXT, "--author": _TEXT, "--committer": _TEXT, "--grep": _TEXT,
    # Signature placeholders can invoke GPG. Limit formatting to built-in display formats.
    "--format": r"oneline|short|medium|full|fuller|reference|raw",
    "--pretty": r"oneline|short|medium|full|fuller|reference|raw",
}
_GIT_RULES: dict[str, dict[str, str | None]] = {
    "status": {
        **_flags("sbz", "short branch porcelain ignored no-renames show-stash"),
        "--untracked-files": r"no|normal|all", "--ignore-submodules": r"all",
    },
    "diff": _GIT_DIFF_RULES,
    "log": {**_GIT_DIFF_RULES, **_GIT_LOG_RULES},
    "show": {**_GIT_DIFF_RULES, **_GIT_LOG_RULES},
    "ls-files": {
        **_flags("zcsdomkitv", "cached deleted modified others ignored stage unmerged killed directory "
                 "no-empty-directory exclude-standard error-unmatch full-name deduplicate eol"),
        "-x": _TEXT, "--exclude": _TEXT, "-X": _TEXT, "--exclude-from": _TEXT,
        "--exclude-per-directory": _TEXT, "--with-tree": _TEXT,
    },
}
_GIT_GUARDS = (
    "git", "--no-pager", "--no-optional-locks", "--no-lazy-fetch",
    "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
    "-c", "diff.submodule=short", "-c", "status.submoduleSummary=false",
    "-c", "log.showSignature=false", "-c", "format.pretty=medium",
)


def _check_options(arguments: list[str], rules: dict[str, str | None]) -> list[str]:
    """Check exact option names, short clusters, arity, and value domains."""
    operands: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            return [*operands, *arguments[index + 1:]]
        if argument == "-" or not argument.startswith("-"):
            operands.append(argument)
        elif argument.startswith("--"):
            name, separator, value = argument.partition("=")
            if name not in rules:
                raise PlanCommandError(f"Option {name!r} is not a supported read-only option.")
            pattern = rules[name]
            if pattern is None:
                if separator:
                    raise PlanCommandError(f"Option {name!r} does not take a value.")
            else:
                if not separator:
                    index += 1
                    if index == len(arguments):
                        raise PlanCommandError(f"Option {name!r} requires a value.")
                    value = arguments[index]
                _check_value(name, value, pattern)
        else:
            offset = 1
            while offset < len(argument):
                name = f"-{argument[offset]}"
                if name not in rules:
                    raise PlanCommandError(f"Option {name!r} is not a supported read-only option.")
                pattern = rules[name]
                offset += 1
                if pattern is not None:
                    value = argument[offset:]
                    if not value:
                        index += 1
                        if index == len(arguments):
                            raise PlanCommandError(f"Option {name!r} requires a value.")
                        value = arguments[index]
                    _check_value(name, value, pattern)
                    break
        index += 1
    return operands


def _check_value(name: str, value: str, pattern: str) -> None:
    if re.fullmatch(pattern, value) is None:
        raise PlanCommandError(f"Unsupported value {value!r} for {name!r} in Plan Mode.")


def _plan_verification(words: list[str], cwd: Path) -> PlanVerification | None:
    """Recognize explicit checks independently of the model's stated purpose."""
    match words:
        case [("python" | "python3" | "node" | "npm" | "uv" | "git") as tool, "--version"]:
            return PlanVerification(cwd, f"Check the installed {tool} version.")
        case ["npm", "test"]:
            return PlanVerification(cwd, "Run the project's tests.")
        case ["npm", "run", task] | ["make", task] if task in {"test", "check", "verify", "lint", "typecheck"}:
            return PlanVerification(cwd, f"Run the project's {task} task.")
        case [script] if re.fullmatch(r"\./(?:scripts/)?(?:test|check|verify)\.sh", script):
            return PlanVerification(cwd, "Run the project's verification script.", (cwd / script,))

    if words[:3] == ["uv", "run", "--no-sync"]:
        words = words[3:]
    match words:
        case ["pytest", *args] | ["python" | "python3", "-m", "pytest", *args]:
            operands = _check_options(args, {
                **_flags("qsxv", "quiet verbose exitfirst collect-only disable-warnings"),
                "-k": _TEXT, "-m": _TEXT, "--maxfail": _COUNT,
            })
            operands = [target.partition("::")[0] for target in operands]
            purpose = "Run the selected Python tests."
        case ["python" | "python3", "-m", "unittest", *args]:
            operands = _check_options(args, _flags("qvfb", "quiet verbose failfast buffer"))
            purpose = "Run the selected Python tests."
        case ["mypy", *args] | ["python" | "python3", "-m", "mypy", *args]:
            operands = _check_options(args, _flags("", "strict no-incremental"))
            purpose = "Check Python types."
        case ["ruff", "check", "--no-fix", "--no-fix-only", *args]:
            operands = _check_options(args, _flags("q", "quiet"))
            purpose = "Check Python code for lint errors."
        case _:
            return None
    if any(arg.startswith("@") for arg in args):
        raise PlanCommandError("Verification arguments must be provided directly, not loaded from a file.")
    return PlanVerification(cwd, purpose, tuple(cwd / target for target in operands))


def _check_command(words: list[str], *, review: bool) -> list[str]:
    name, *arguments = words
    if name == "find":
        _check_find(arguments)
        return words
    if name == "git":
        return _check_git(arguments, review=review)
    rules = _RULES.get(name)
    if rules is None:
        raise PlanCommandError(
            f"Command {name!r} is not a supported read-only command or standalone verification. "
            "Builds, dependency installation and source changes require Work Mode."
        )
    operands = _check_options(arguments, rules)
    if name == "pwd" and operands:
        raise PlanCommandError("pwd only accepts -L or -P in Plan Mode.")
    if name == "rg":
        # Config files can inject preprocessors and other program-launching flags.
        return [name, "--no-config", *arguments]
    return words


def _check_find(arguments: list[str]) -> None:
    index = 0
    while index < len(arguments) and arguments[index] in {"-H", "-L", "-P"}:
        index += 1
    while index < len(arguments) and not arguments[index].startswith("-") and arguments[index] not in {"!", "(", ")"}:
        index += 1
    while index < len(arguments):
        name = arguments[index]
        if name not in _FIND_RULES:
            raise PlanCommandError(f"find predicate {name!r} is not supported; writes and program execution are refused.")
        pattern = _FIND_RULES[name]
        if pattern is not None:
            index += 1
            if index == len(arguments):
                raise PlanCommandError(f"find predicate {name!r} requires a value.")
            _check_value(name, arguments[index], pattern)
        index += 1


def _git_parts(arguments: list[str]) -> tuple[list[str], str, list[str]]:
    prefix: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in {"--no-pager", "-P", "--no-optional-locks", "--literal-pathspecs"}:
            prefix.append(argument)
        elif argument == "-C":
            index += 1
            if index == len(arguments):
                raise PlanCommandError("git -C requires a directory.")
            prefix.extend(["-C", arguments[index]])
        else:
            break
        index += 1
    if index == len(arguments) or arguments[index] not in _GIT_RULES:
        raise PlanCommandError("Plan Mode supports only git status/diff/log/show/ls-files with checked options.")
    return prefix, arguments[index], arguments[index + 1:]


def _check_git(arguments: list[str], *, review: bool) -> list[str]:
    prefix, subcommand, remaining = _git_parts(arguments)
    _check_options(remaining, _GIT_RULES[subcommand])
    options: list[str] = []
    if subcommand in {"diff", "log", "show"}:
        options.extend(["--no-ext-diff", "--no-textconv"])
    if subcommand in {"log", "show"}:
        options.append("--no-show-signature")
    if review and subcommand in {"status", "diff"}:
        # Show gitlink changes. A review inspects each nested worktree separately.
        options.append("--ignore-submodules=dirty")
    elif subcommand != "ls-files":
        options.append("--ignore-submodules=all")
    return [*_GIT_GUARDS, *prefix, subcommand, *options, *remaining]


async def _check_git_filters(prefix: list[str], cwd: Path, timeout_seconds: float, env: Mapping[str, str]) -> None:
    """Git worktree comparisons can run clean/process drivers, even without textconv."""
    output = bytearray()
    environment = dict(env)
    # GIT_CONFIG acts as --file only for `git config`; other Git commands ignore it.
    environment.pop("GIT_CONFIG", None)

    def capture(chunk: bytes) -> bool:
        if len(output) + len(chunk) > OUTPUT_LIMIT_BYTES:
            return False
        output.extend(chunk)
        return True

    try:
        outcome = await run_process_group(
            [*_GIT_GUARDS, *prefix, "config", "--includes", "--null", "--get-regexp", r"^filter\..*\.(clean|process)$"],
            cwd=cwd, on_output=capture, timeout_seconds=timeout_seconds, env=environment,
        )
    except OSError as error:
        raise PlanCommandError(f"Cannot check Git filters: {error.strerror}.") from error
    if outcome.cancelled:
        raise asyncio.CancelledError
    if outcome.timed_out or outcome.output_limited:
        raise PlanCommandError("Cannot check Git filters: configuration reading timed out or exceeded the output limit.")
    if outcome.return_code == 1 and not output:
        return
    if outcome.return_code != 0 or not output or not output.endswith(b"\0"):
        raise PlanCommandError("Cannot check Git filters: configuration reading failed.")
    values: dict[bytes, bytes] = {}
    for record in bytes(output[:-1]).split(b"\0"):
        key, separator, value = record.partition(b"\n")
        if not separator or re.fullmatch(rb"filter\.[^\n]*\.(clean|process)", key) is None:
            raise PlanCommandError("Cannot check Git filters: unrecognized configuration output.")
        values[key] = value
    if any(values.values()):
        raise PlanCommandError(
            "Git worktree queries are refused while clean/process filters are configured, "
            "because these filters can execute programs. Use file read tools instead."
        )
