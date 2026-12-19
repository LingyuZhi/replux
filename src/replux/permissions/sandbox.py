"""Layer 2 path sandbox restricting file tool paths and command working directories."""

from collections.abc import Mapping, Sequence
import errno
from pathlib import Path
from typing import Any

from replux.tools.session import SessionDirectory


_READ_ONLY_PATH_TOOLS = frozenset({"read_file", "find_files", "search_content"})
_WRITE_PATH_TOOLS = frozenset({"write_file", "edit_file"})
_DEFAULT_DOT_PATH_TOOLS = frozenset({"find_files", "search_content"})


def _normalize_root(raw: Path | str, *, base: Path) -> Path:
    if isinstance(raw, str) and not raw:
        raise ValueError("Allowed path must not be empty.")
    expanded = Path(raw).expanduser()
    if not expanded.is_absolute():
        expanded = base / expanded
    return expanded.resolve(strict=False)


def _safe_resolve(path: Path, raw_path: str | Path) -> Path | str:
    try:
        return path.resolve(strict=False)
    except RuntimeError:
        return f"Path {str(raw_path)!r} could not be resolved because it contains a symlink loop."
    except OSError as error:
        if error.errno == errno.ELOOP:
            return f"Path {str(raw_path)!r} could not be resolved because it contains a symlink loop."
        return f"Path {str(raw_path)!r} could not be resolved safely: {error.strerror or error}."
    except ValueError as error:
        return f"Path {str(raw_path)!r} is not a valid filesystem path: {error}."


class PathSandbox:
    """Restrict file access and command working directories to normalized allowed roots."""

    def __init__(
        self,
        root: Path | str,
        *,
        allowed_paths: Sequence[Path | str] = (),
        session: SessionDirectory | None = None,
    ) -> None:
        if isinstance(allowed_paths, (str, bytes, Path)):
            raise TypeError("allowed_paths must be a sequence of paths, not a single string or Path.")
        self._root = _normalize_root(root, base=Path.cwd())
        self._writable_roots = tuple(
            dict.fromkeys((self._root, *(_normalize_root(item, base=self._root) for item in allowed_paths)))
        )
        self._session = session
        self._extra_read_only_roots: tuple[Path, ...] = ()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def writable_roots(self) -> tuple[Path, ...]:
        return self._writable_roots

    def fork(self, *, session: SessionDirectory | None = None) -> "PathSandbox":
        """Share configured roots while isolating temporary read-only roots and result indexes."""
        clone = PathSandbox.__new__(PathSandbox)
        clone._root = self._root
        clone._writable_roots = self._writable_roots
        clone._session = self._session if session is None else session
        clone._extra_read_only_roots = ()
        return clone

    def set_read_only_roots(self, roots: Sequence[Path | str]) -> None:
        """Replace temporary read-only directories such as active Skill packages."""
        if isinstance(roots, (str, bytes, Path)):
            raise TypeError("roots must be a sequence of paths, not a single string or Path.")
        self._extra_read_only_roots = tuple(dict.fromkeys(_normalize_root(item, base=self._root) for item in roots))

    @property
    def read_only_roots(self) -> tuple[Path, ...]:
        session_roots = (
            tuple(path.resolve(strict=False) for path in self._session.read_only_paths)
            if self._session is not None
            else ()
        )
        return tuple(dict.fromkeys((*session_roots, *self._extra_read_only_roots)))

    def _is_writable(self, resolved: Path) -> bool:
        if self._session is not None and self._session.protects(resolved):
            return False
        return any(resolved.is_relative_to(allowed) for allowed in self._writable_roots)

    def check_path(self, raw_path: str | Path, *, read_only: bool = False) -> str | None:
        """Return an English denial reason if raw_path falls outside allowed roots, else None."""
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self._root / candidate
        parts = candidate.parts
        if ".." in parts:
            prefix = Path(parts[0])
            for part in parts[1:]:
                if part == "..":
                    resolved_prefix = _safe_resolve(prefix, raw_path)
                    if isinstance(resolved_prefix, str):
                        return resolved_prefix
                    if not read_only and not prefix.exists() and not self._is_writable(resolved_prefix):
                        return (
                            f"Path {str(raw_path)!r} traverses non-existent parent {resolved_prefix}, "
                            "which is outside the writable directories."
                        )
                prefix = prefix / part
        resolved = _safe_resolve(candidate, raw_path)
        if isinstance(resolved, str):
            return resolved
        if read_only and any(resolved.is_relative_to(allowed) for allowed in self.read_only_roots):
            return None
        if not read_only and self._session is not None and self._session.protects(resolved):
            return f"Path {str(raw_path)!r} resolves to {resolved}, which is inside a read-only allowed directory."
        if any(resolved.is_relative_to(allowed) for allowed in self._writable_roots):
            return None
        if not read_only and any(resolved.is_relative_to(allowed) for allowed in self._extra_read_only_roots):
            return f"Path {str(raw_path)!r} resolves to {resolved}, which is inside a read-only allowed directory."
        return f"Path {str(raw_path)!r} resolves to {resolved}, which is outside the allowed directories."

    def check(self, tool_name: str, params: Mapping[str, Any]) -> str | None:
        """Check one validated Tool Call's path or cwd; return an English denial reason or None."""
        if tool_name in _READ_ONLY_PATH_TOOLS or tool_name in _WRITE_PATH_TOOLS:
            raw_path = params.get("path", ".") if tool_name in _DEFAULT_DOT_PATH_TOOLS else params["path"]
            if not isinstance(raw_path, str):
                raise TypeError(f"{tool_name} requires a string 'path' parameter.")
            return self.check_path(raw_path, read_only=tool_name in _READ_ONLY_PATH_TOOLS)
        if tool_name == "run_command":
            raw_cwd = params.get("cwd")
            if raw_cwd is None:
                return None
            if not isinstance(raw_cwd, str):
                raise TypeError("run_command requires a string or None 'cwd' parameter.")
            return self.check_path(raw_cwd, read_only=False)
        return None
