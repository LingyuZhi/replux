"""Capture the local environment once when a Conversation starts."""

from datetime import UTC, datetime
import os
from pathlib import Path
import platform
import subprocess
import time


_GIT_STATUS_CHARS = 4096


def session_environment(directory: Path) -> str:
    captured = datetime.now(UTC).isoformat()
    status = _git_status(directory)
    if len(status) > _GIT_STATUS_CHARS:
        preview = status[:_GIT_STATUS_CHARS].rsplit("\n", 1)[0]
        omitted = len(status[len(preview):].lstrip("\n").splitlines())
        status = f"{preview}\n[{omitted} more Git status lines omitted]"
    return (
        "Replux session environment at startup\n"
        f"Working directory: {directory}\n"
        f"Operating system: {platform.system()} {platform.release()}\n"
        f"Captured at: {captured}\n"
        f"Git status:\n{status}"
    )


def _git_status(directory: Path) -> str:
    env = {**os.environ, "LC_ALL": "C", "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
    # GIT_CONFIG selects a different file for git config, but not for git status.
    env.pop("GIT_CONFIG", None)
    deadline = time.monotonic() + 2

    def git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args],
            cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, check=check,
            text=True, errors="replace", timeout=max(0, deadline - time.monotonic()),
        )

    def worktree_status(root: Path, *flags: str) -> str:
        filters = git(
            root, "config", "--includes", "--null", "--get-regexp", r"^filter\..*\.(clean|process)$", check=False,
        )
        if filters.returncode != 1:
            filters.check_returncode()
        # The last setting for each key wins, including an empty value that disables a filter.
        settings = {}
        for record in filters.stdout.split("\0"):
            key, _, value = record.partition("\n")
            settings[key] = value
        options: list[str] = []
        for key, value in settings.items():
            if value:
                # Fail only if Git needs this external filter to compare a path.
                driver = key.rsplit(".", 1)[0]
                options.extend(["-c", f"{key}=", "-c", f"{driver}.required=true"])
        status = git(
            root, *options, "status", "--porcelain=v1", "--untracked-files=normal",
            "--ignore-submodules=dirty", *flags,
        )
        return status.stdout.rstrip("\n")

    try:
        root = Path(git(directory, "rev-parse", "--show-toplevel").stdout.rstrip("\n"))
        sections = [worktree_status(root, "--branch")]
        if (root / ".gitmodules").is_file():
            # Each populated submodule has its own filter configuration.
            paths = git(root, "submodule", "--quiet", "foreach", "--recursive", r'''printf '%s\0' "$displaypath"''')
            for path in paths.stdout.split("\0")[:-1]:
                changes = worktree_status(root / path)
                if changes:
                    sections.append(f"Submodule {path}:\n{changes}")
        return "\n".join(sections)
    except FileNotFoundError:
        return "Unavailable (git was not found)."
    except subprocess.TimeoutExpired:
        return "Unavailable (git timed out)."
    except subprocess.CalledProcessError as error:
        if "not a git repository" in error.stderr:
            return "Not a Git repository."
        return f"Unavailable: {error.stderr.strip()}"
