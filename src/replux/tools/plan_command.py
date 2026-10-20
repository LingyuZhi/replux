"""Check a deliberately small Bash language before any part of a Plan call runs.

Only literal words and AND lists are supported here. Re-quoting the parsed words
keeps the checked argument boundaries identical to the executed boundaries.
Command rules follow the Bash, coreutils, grep, ripgrep, find, and Git manuals;
see PLAN_MODE.md for sources and the supported subset.
"""

import asyncio
import os
from pathlib import Path
import re
import shlex

from replux.tools.base import FILE_OPERATION_TIMEOUT_SECONDS, OUTPUT_LIMIT_BYTES
from replux.tools.process import run_process_group


class PlanCommandError(ValueError):
    """The command cannot be confirmed as a supported read-only operation."""


async def checked_plan_command(
    command: str, *, cwd: Path, timeout_seconds: float = FILE_OPERATION_TIMEOUT_SECONDS,
) -> str:
    """Check the whole AND list, then return Bash with literal argument boundaries."""
    commands = _literal_commands(command)
    checked = [_check_command(words) for words in commands]
    for words in commands:
        if words[0] == "git" and cwd.is_dir():
            prefix, subcommand, _ = _git_parts(words[1:])
            if subcommand in {"status", "diff", "ls-files"}:
                await _check_git_filters(prefix, cwd, min(timeout_seconds, FILE_OPERATION_TIMEOUT_SECONDS))
    return " && ".join(
        ("GREP_OPTIONS='' " if words[0] == "grep" else "") + shlex.join(["command", *words])
        for words in checked
    )


def _literal_commands(source: str) -> list[list[str]]:
    commands: list[list[str]] = [[]]
    word: list[str] = []
    started = False
    quote: str | None = None
    index = 0

    def finish_word() -> None:
        nonlocal started
        if started:
            commands[-1].append("".join(word))
            word.clear()
            started = False

    while index < len(source):
        char = source[index]
        if ord(char) < 32 and char != "\t":
            raise PlanCommandError("Control characters and multiline Bash are not supported in Plan Mode.")
        if quote == "'":
            if char == "'":
                quote = None
            else:
                word.append(char)
        elif quote == '"':
            if char == '"':
                quote = None
            elif char in "$`":
                raise PlanCommandError("Expansion and command substitution are not supported in Plan Mode yet.")
            elif char == "\\" and index + 1 < len(source) and source[index + 1] in '$`"\\':
                index += 1
                word.append(source[index])
            else:
                word.append(char)
        elif char in " \t":
            finish_word()
        elif source.startswith("&&", index):
            finish_word()
            if not commands[-1]:
                raise PlanCommandError("Each side of && must contain a command.")
            commands.append([])
            index += 1
        elif char in "'\"":
            started = True
            quote = char
        elif char == "\\":
            index += 1
            if index == len(source) or ord(source[index]) < 32:
                raise PlanCommandError("Incomplete escapes and line continuations are not supported in Plan Mode.")
            started = True
            word.append(source[index])
        elif char in "|&;()<>":
            raise PlanCommandError(f"Shell operator {char!r} is not supported in Plan Mode yet; use literal commands or &&.")
        elif char in "$`*?[]{}~#!":
            raise PlanCommandError(
                f"Unquoted shell syntax {char!r} is not supported in Plan Mode yet. Quote literal arguments."
            )
        else:
            started = True
            word.append(char)
        index += 1
    if quote is not None:
        raise PlanCommandError("The command has an unclosed quote.")
    finish_word()
    if not commands[-1]:
        raise PlanCommandError("Expected a command, including after &&.")
    return commands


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


def _check_command(words: list[str]) -> list[str]:
    name, *arguments = words
    if name == "find":
        _check_find(arguments)
        return words
    if name == "git":
        return _check_git(arguments)
    rules = _RULES.get(name)
    if rules is None:
        raise PlanCommandError(
            f"Command {name!r} is not a supported read-only command. Tests, builds, installations, "
            "and project scripts require Work Mode."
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


def _check_git(arguments: list[str]) -> list[str]:
    prefix, subcommand, remaining = _git_parts(arguments)
    _check_options(remaining, _GIT_RULES[subcommand])
    options: list[str] = []
    if subcommand in {"diff", "log", "show"}:
        options.extend(["--no-ext-diff", "--no-textconv"])
    if subcommand in {"log", "show"}:
        options.append("--no-show-signature")
    if subcommand != "ls-files":
        options.append("--ignore-submodules=all")
    return [*_GIT_GUARDS, *prefix, subcommand, *options, *remaining]


async def _check_git_filters(prefix: list[str], cwd: Path, timeout_seconds: float) -> None:
    """Git worktree comparisons can run clean/process drivers, even without textconv."""
    output = bytearray()
    environment = dict(os.environ)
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
