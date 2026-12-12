"""Keep the end of a byte stream and its original line numbers."""


class LineTail:
    def __init__(self, byte_limit: int) -> None:
        self.byte_limit = byte_limit
        self._data = bytearray()
        self.start_line = 1
        self.skipped_line_bytes = 0
        self.cut_bytes = False
        self.cut_lines = False

    def add(self, chunk: bytes) -> None:
        self._data.extend(chunk)
        if len(self._data) > self.byte_limit:
            self._discard(len(self._data) - self.byte_limit)
            self.cut_bytes = True

    def finish(self, line_limit: int, *, prefer_whole_lines: bool) -> bytes:
        """Keep the last lines, counting a final unterminated line.

        When whole lines are preferred, drop a partial first line only if
        another line fits. A single oversized line still yields its suffix.
        """
        parts = self._data.removesuffix(b"\n").rsplit(b"\n", line_limit)
        self.cut_lines = len(parts) > line_limit
        if self.cut_lines or (prefer_whole_lines and self.skipped_line_bytes and len(parts) > 1):
            self._discard(len(parts[0]) + 1)
        return bytes(self._data)

    def _discard(self, count: int) -> None:
        self.start_line += self._data.count(b"\n", 0, count)
        # An oversized line can span several chunks. Keep its full size for read_file.
        newline = self._data.rfind(b"\n", 0, count)
        if newline == -1:
            self.skipped_line_bytes += count
        else:
            self.skipped_line_bytes = count - newline - 1
        del self._data[:count]
