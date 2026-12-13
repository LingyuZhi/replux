"""Read AGENTS.md from the working directory through the worktree and user roots."""

from pathlib import Path
import re

from markdown_it import MarkdownIt


def _fenced_lines(text: str) -> set[int]:
    return {
        line for token in MarkdownIt().parse(text) if token.type == "fence" and token.map
        for line in range(*token.map)
    }


def load_instructions(directory: Path, project_root: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return each expanded entry in priority order and any startup warnings."""
    directory = directory.resolve()
    if not directory.is_relative_to(project_root):
        project_root = directory
    user_root = (Path.home() / ".replux").resolve()
    warnings: list[str] = []

    def expand(path: Path, root: Path, parents: tuple[Path, ...] = ()) -> str:
        def skip(reason: str) -> str:
            name = path.name
            if not parents:
                name = "~/.replux/AGENTS.md" if root == user_root else str(path.relative_to(root))
            warnings.append(f"Skipped {name} ({reason}).")
            return ""

        if len(parents) > 5:
            return skip("include depth exceeds 5")
        try:
            target = path.resolve()
            if not target.is_relative_to(root):
                return skip("outside user data root" if root == user_root else "outside project root")
            if target in parents:
                return skip("include cycle")
            text = target.read_text(encoding="utf-8")
        except FileNotFoundError:
            return skip("file not found") if parents else ""
        except IsADirectoryError:
            return skip("is a directory")
        except UnicodeDecodeError:
            return skip("invalid UTF-8")
        except PermissionError:
            return skip("permission denied")
        except (OSError, RuntimeError, ValueError):
            return skip("cannot read file")

        if "@include" not in text:
            return text
        fenced = _fenced_lines(text)
        lines = text.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if index in fenced:
                continue
            match = re.fullmatch(r"@include[ \t]+(\S+)", line.strip())
            if match:
                body = expand(target.parent / match[1], root, (*parents, target))
                if body and line.endswith("\n") and not body.endswith("\n"):
                    body += "\n"
                lines[index] = body
        return "".join(lines)

    parts = []
    for base in (directory, *directory.parents):
        if base != user_root:
            parts.append(expand(base / "AGENTS.md", project_root))
        if base == project_root:
            break
    parts.append(expand(user_root / "AGENTS.md", user_root))
    return tuple(part for part in parts if part.strip()), tuple(warnings)
