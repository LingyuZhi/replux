"""Layer 1 built-in detector for irreversible destructive and remote-exec commands."""

from dataclasses import dataclass
import re


_SYSTEM_ROOTS = (
    r"(?:etc|usr|var|System|bin|sbin|lib|lib64|boot|dev|proc|sys|root|Library|Applications|Users|home)"
)
_SYS_TARGET_RE = re.compile(rf"^(?:/+(?:\*|\.\*)?|/+{_SYSTEM_ROOTS}(?:/\*?|/)?)$")
_RM_TARGET_RE = re.compile(
    rf"^(?:/+(?:\*|\.\*)?|/+{_SYSTEM_ROOTS}(?:/\*?|/)?|~(?:/\*?|/)?|\$(?:HOME|\{{HOME\}})(?:/\*?|/)?)$"
)
_DD_DEV_TARGET_RE = re.compile(r"^of=/dev/(?!null$|zero$|stdout$|stderr$|fd/).+$")
_BLOCK_DEVICE_RE = re.compile(r"^/dev/(?:sd|nvme|r?disk|hd|vd|xvd|mmcblk)[a-zA-Z0-9_-]*$")
_INTERPRETER_RE = re.compile(r"^(?:(?:ba|z|da|k)?sh|python(?:\d+(?:\.\d+)*)?)$")
_PROC_SUB_REMOTE_RE = re.compile(r"^<\(\s*(?:curl|wget)\b")
_CMD_SUB_REMOTE_RE = re.compile(r"(?:\$\(|`)\s*(?:curl|wget)\b")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_]\w*=.*$")
_WORLD_WRITABLE_MODE_RE = re.compile(r"^(?:0?777|(?:a|ugo)[+=]rwx)$")
_SHORT_RECURSIVE_RM_RE = re.compile(r"^-[a-zA-Z]*[rR][a-zA-Z]*$")
_SHORT_RECURSIVE_UPPER_RE = re.compile(r"^-[a-zA-Z]*R[a-zA-Z]*$")
_SHORT_C_FLAG_RE = re.compile(r"^-[a-zA-Z]*c[a-zA-Z]*$")
_FORK_BOMB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*;?\s*\}\s*;\s*:"),
    re.compile(r"\b([A-Za-z_]\w*)\s*\(\s*\)\s*\{\s*\1\s*\|\s*\1\s*&\s*;?\s*\}\s*;\s*\1\b"),
)
_SUDO_VALUE_FLAGS = frozenset({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-T", "-U", "-D", "-R"})
_ENV_VALUE_FLAGS = frozenset({"-u", "-C", "-S"})
_POWER_COMMANDS = frozenset({"shutdown", "reboot", "halt", "poweroff"})


@dataclass
class _CommandStage:
    words: list[str]
    output_redirects: list[str]


def _scan_shell(command: str) -> tuple[list[list[_CommandStage]], str]:
    """Split a Bash command into pipelines of stages while collecting unquoted syntax text."""
    pipelines: list[list[_CommandStage]] = []
    current_pipeline: list[_CommandStage] = []
    current_stage = _CommandStage([], [])
    unquoted: list[str] = []

    token_chars: list[str] = []
    in_token = False
    expect_output_redirect = False
    expect_fd_target = False

    def flush_token() -> None:
        nonlocal in_token, expect_output_redirect, expect_fd_target
        if not in_token:
            return
        word = "".join(token_chars)
        token_chars.clear()
        in_token = False
        if expect_fd_target:
            expect_fd_target = False
            if not (word == "-" or word.isdigit()):
                current_stage.output_redirects.append(word)
        elif expect_output_redirect:
            expect_output_redirect = False
            current_stage.output_redirects.append(word)
        else:
            current_stage.words.append(word)

    def end_stage() -> None:
        nonlocal current_stage, expect_output_redirect, expect_fd_target
        flush_token()
        expect_output_redirect = False
        expect_fd_target = False
        if current_stage.words or current_stage.output_redirects:
            current_pipeline.append(current_stage)
            current_stage = _CommandStage([], [])

    def end_pipeline() -> None:
        nonlocal current_pipeline
        end_stage()
        if current_pipeline:
            pipelines.append(current_pipeline)
            current_pipeline = []

    index = 0
    length = len(command)
    while index < length:
        char = command[index]
        if char == "\n":
            unquoted.append(char)
            end_pipeline()
            index += 1
            continue
        if char.isspace():
            unquoted.append(char)
            flush_token()
            index += 1
            continue
        if char == "#" and not in_token:
            while index < length and command[index] != "\n":
                index += 1
            continue
        if char == "'":
            in_token = True
            index += 1
            while index < length and command[index] != "'":
                token_chars.append(command[index])
                index += 1
            if index < length:
                index += 1
            continue
        if char == '"':
            in_token = True
            index += 1
            while index < length and command[index] != '"':
                if command[index] == "\\" and index + 1 < length and command[index + 1] in {'"', "\\", "$", "`", "\n"}:
                    if command[index + 1] != "\n":
                        token_chars.append(command[index + 1])
                    index += 2
                    continue
                token_chars.append(command[index])
                index += 1
            if index < length:
                index += 1
            continue
        if char == "\\" and index + 1 < length:
            next_char = command[index + 1]
            if next_char == "\n":
                index += 2
                continue
            in_token = True
            token_chars.append(next_char)
            unquoted.append(char)
            unquoted.append(next_char)
            index += 2
            continue
        if char == "<" and index + 1 < length and command[index + 1] == "(":
            flush_token()
            start = index
            depth = 1
            index += 2
            quote: str | None = None
            while index < length and depth > 0:
                inner = command[index]
                if quote is not None:
                    if inner == "\\" and quote == '"' and index + 1 < length:
                        index += 2
                        continue
                    if inner == quote:
                        quote = None
                elif inner in {"'", '"'}:
                    quote = inner
                elif inner == "\\" and index + 1 < length:
                    index += 2
                    continue
                elif inner == "(":
                    depth += 1
                elif inner == ")":
                    depth -= 1
                index += 1
            sub = command[start:index]
            current_stage.words.append(sub)
            unquoted.append(sub)
            continue
        if char == ";":
            unquoted.append(char)
            end_pipeline()
            index += 1
            continue
        if char == "|":
            unquoted.append(char)
            if index + 1 < length and command[index + 1] == "|":
                unquoted.append("|")
                end_pipeline()
                index += 2
            elif index + 1 < length and command[index + 1] == "&":
                unquoted.append("&")
                end_stage()
                index += 2
            else:
                end_stage()
                index += 1
            continue
        if char == "&":
            unquoted.append(char)
            if index + 1 < length and command[index + 1] == "&":
                unquoted.append("&")
                end_pipeline()
                index += 2
            elif index + 1 < length and command[index + 1] == ">":
                flush_token()
                unquoted.append(">")
                index += 2
                if index < length and command[index] == ">":
                    unquoted.append(">")
                    index += 1
                expect_output_redirect = True
            else:
                end_pipeline()
                index += 1
            continue
        if char == ">":
            # A preceding all-digit token (such as 1 or 2) is an fd prefix, not an argument.
            if in_token and all(c.isdigit() for c in token_chars):
                token_chars.clear()
                in_token = False
            else:
                flush_token()
            unquoted.append(char)
            index += 1
            if index < length and command[index] == ">":
                unquoted.append(">")
                index += 1
                expect_output_redirect = True
            elif index < length and command[index] == "&":
                unquoted.append("&")
                index += 1
                expect_fd_target = True
            else:
                expect_output_redirect = True
            continue
        if char in {"(", ")"}:
            unquoted.append(char)
            end_pipeline()
            index += 1
            continue

        in_token = True
        token_chars.append(char)
        unquoted.append(char)
        index += 1

    end_pipeline()
    return pipelines, "".join(unquoted)


def _strip_wrappers(words: list[str]) -> list[str]:
    """Peel leading env assignments and command wrappers (sudo, env, command)."""
    index = 0
    total = len(words)
    while index < total:
        word = words[index]
        if _ENV_ASSIGN_RE.fullmatch(word):
            index += 1
            continue
        base = word.rsplit("/", 1)[-1]
        if base == "sudo":
            index += 1
            while index < total and words[index].startswith("-"):
                flag = words[index]
                index += 1
                if flag == "--":
                    break
                if flag in _SUDO_VALUE_FLAGS and index < total:
                    index += 1
            continue
        if base == "env":
            index += 1
            while index < total:
                current = words[index]
                if current == "--":
                    index += 1
                    break
                if current.startswith("-"):
                    index += 1
                    if current in _ENV_VALUE_FLAGS and index < total:
                        index += 1
                    continue
                if _ENV_ASSIGN_RE.fullmatch(current):
                    index += 1
                    continue
                break
            continue
        if base == "command":
            index += 1
            while index < total and words[index].startswith("-"):
                flag = words[index]
                index += 1
                if flag == "--":
                    break
            continue
        break
    return words[index:]


def _split_flags_and_operands(args: list[str]) -> tuple[list[str], list[str]]:
    flags: list[str] = []
    operands: list[str] = []
    after_double_dash = False
    for arg in args:
        if not after_double_dash and arg == "--":
            after_double_dash = True
            continue
        if not after_double_dash and arg.startswith("-") and arg != "-":
            flags.append(arg)
        else:
            operands.append(arg)
    return flags, operands


def _check_stage(stage: _CommandStage) -> str | None:
    for target in stage.output_redirects:
        if _BLOCK_DEVICE_RE.fullmatch(target):
            return "Blocked direct redirection overwriting a block device under /dev/."

    effective = _strip_wrappers(stage.words)
    if not effective:
        return None
    cmd = effective[0].rsplit("/", 1)[-1]
    args = effective[1:]

    if cmd == "rm":
        flags, operands = _split_flags_and_operands(args)
        recursive = any(flag == "--recursive" or _SHORT_RECURSIVE_RM_RE.fullmatch(flag) for flag in flags)
        if recursive and any(_RM_TARGET_RE.fullmatch(target) for target in operands):
            return "Blocked catastrophic recursive deletion of root, home, or a system directory."
    elif cmd == "mkfs" or cmd.startswith("mkfs."):
        return "Blocked filesystem formatting command (mkfs)."
    elif cmd == "dd":
        if any(_DD_DEV_TARGET_RE.fullmatch(arg) for arg in args):
            return "Blocked raw disk write via dd to a /dev/ device."
    elif cmd == "fdisk":
        return "Blocked disk partitioning command (fdisk)."
    elif cmd == "diskutil":
        if args and args[0].lower() == "erasedisk":
            return "Blocked disk erasure command (diskutil eraseDisk)."
    elif cmd == "chmod":
        flags, operands = _split_flags_and_operands(args)
        recursive = any(flag == "--recursive" or _SHORT_RECURSIVE_UPPER_RE.fullmatch(flag) for flag in flags)
        if recursive and len(operands) >= 2 and _WORLD_WRITABLE_MODE_RE.fullmatch(operands[0]):
            if any(_SYS_TARGET_RE.fullmatch(target) for target in operands[1:]):
                return "Blocked recursive world-writable chmod on root or a system directory."
    elif cmd == "chown":
        flags, operands = _split_flags_and_operands(args)
        recursive = any(flag == "--recursive" or _SHORT_RECURSIVE_UPPER_RE.fullmatch(flag) for flag in flags)
        if recursive and len(operands) >= 2:
            if any(_SYS_TARGET_RE.fullmatch(target) for target in operands[1:]):
                return "Blocked recursive chown on root or a system directory."
    elif cmd in _POWER_COMMANDS:
        return "Blocked system power or reboot command."

    is_interpreter = _INTERPRETER_RE.fullmatch(cmd) is not None
    if is_interpreter or cmd in {"source", "."}:
        if any(_PROC_SUB_REMOTE_RE.search(arg) for arg in args):
            return "Blocked remote script execution via process substitution."
    if cmd == "eval":
        if any(_CMD_SUB_REMOTE_RE.search(arg) for arg in args):
            return "Blocked remote script execution via command substitution."
    elif is_interpreter:
        flags, _ = _split_flags_and_operands(args)
        if any(_SHORT_C_FLAG_RE.fullmatch(flag) for flag in flags):
            if any(_CMD_SUB_REMOTE_RE.search(arg) for arg in args):
                return "Blocked remote script execution via command substitution."
    return None


def _check_pipeline(stages: list[_CommandStage]) -> str | None:
    saw_remote_fetch = False
    for stage in stages:
        reason = _check_stage(stage)
        if reason is not None:
            return reason
        effective = _strip_wrappers(stage.words)
        if not effective:
            continue
        cmd = effective[0].rsplit("/", 1)[-1]
        if saw_remote_fetch and _INTERPRETER_RE.fullmatch(cmd) is not None:
            return "Blocked remote script download piped directly into an interpreter."
        if cmd in {"curl", "wget"}:
            saw_remote_fetch = True
    return None


class DangerousCommandDetector:
    """Built-in, non-configurable blacklist for irreversible destructive and remote-exec commands."""

    def check(self, command: str) -> str | None:
        """Return an English denial reason if command matches a dangerous pattern, else None."""
        pipelines, unquoted = _scan_shell(command)
        for pattern in _FORK_BOMB_PATTERNS:
            if pattern.search(unquoted) is not None:
                return "Blocked fork bomb pattern."
        for pipeline in pipelines:
            reason = _check_pipeline(pipeline)
            if reason is not None:
                return reason
        return None
