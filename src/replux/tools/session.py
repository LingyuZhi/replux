"""Files owned by one Replux session."""

import json
import os
from pathlib import Path
import shutil
import tempfile


_RESULT_INDEX = "results.jsonl"
_ARTIFACTS = "artifacts"


def projects_directory() -> Path:
    return Path.home() / ".replux" / "projects"


class SessionDirectory:
    """Share the active archive across tools. Standalone tools use temporary files."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self._archive: Path | None = None

    def bind(self, archive: Path) -> None:
        self.cleanup()
        self._archive = archive
        self._path = archive / _ARTIFACTS

    @property
    def path(self) -> Path:
        if self._path is None:
            self._path = Path(tempfile.mkdtemp(prefix="replux-"))
        elif self._archive is not None:
            self._path.mkdir(exist_ok=True)
        return self._path

    @property
    def existing_path(self) -> Path | None:
        """Return the directory path if already created, without creating one."""
        return self._path if self._path is not None and self._path.is_dir() else None

    @property
    def read_only_paths(self) -> tuple[Path, ...]:
        if self._path is None:
            return ()
        if self._archive is None:
            return (self._path,)
        return self._path, self._index_path

    def protects(self, resolved: Path) -> bool:
        """A writable parent must not grant write access to another session's results."""
        if self._archive is None:
            return self._path is not None and resolved.is_relative_to(self._path.resolve())
        if not resolved.is_relative_to(projects_directory().resolve()):
            return False
        return resolved.match(f"sessions/*/{_RESULT_INDEX}") or any(
            path.match(f"sessions/*/{_ARTIFACTS}") for path in (resolved, *resolved.parents)
        )

    def create_log(self) -> Path:
        descriptor, name = tempfile.mkstemp(prefix="command-", suffix=".log", dir=self.path)
        os.close(descriptor)
        return Path(name)

    def save_result(self, data: bytes, suffix: str) -> Path:
        with tempfile.NamedTemporaryFile(dir=self.path, prefix="result-", suffix=suffix, delete=False) as file:
            file.write(data)
            return Path(file.name)

    @property
    def _index_path(self) -> Path:
        return (self._archive or self.path) / _RESULT_INDEX

    @property
    def result_index(self) -> Path | None:
        if self._path is None:
            return None
        path = self._index_path
        return path if path.is_file() else None

    def append_results(self, entries: list[dict[str, object]]) -> None:
        """Keep one line per saved Tool Result so read_file can page through the index."""
        if entries:
            with self._index_path.open("a", encoding="utf-8") as file:
                for entry in entries:
                    file.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def recover_results(self, entries: list[dict[str, object]]) -> None:
        """An interrupted batch may have saved its files before indexing them."""
        if not entries:
            return
        missing = {(e["turn"], e["step"], e["call"], e["call_id"]): e for e in entries}
        index = self.result_index
        if index is not None:
            needs_newline = False
            with index.open("rb") as file:
                for line in file:
                    needs_newline = not line.endswith(b"\n")
                    try:
                        row = json.loads(line)
                        missing.pop((row["turn"], row["step"], row["call"], row["call_id"]), None)
                    except (KeyError, TypeError, ValueError):
                        continue
            if missing and needs_newline:
                with index.open("ab") as file:
                    file.write(b"\n")
        self.append_results(list(missing.values()))

    def cleanup(self) -> None:
        if self._archive is None and self._path is not None:
            shutil.rmtree(self._path)
        self._path = None
        self._archive = None
