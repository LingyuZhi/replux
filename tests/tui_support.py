"""Observe the terminal output through the application's rendered screen."""

from textual.content import Content

from replux.tui import RepluxApp


def screen_lines(app: RepluxApp) -> list[str]:
    return [strip.text for strip in app.screen._compositor.render_strips()]


def screen_text(app: RepluxApp) -> str:
    return "\n".join(screen_lines(app))


def widget_rows(app: RepluxApp, selector: str) -> list[str]:
    region = app.query_one(selector).region
    return screen_lines(app)[region.y:region.bottom]


def text_position(app: RepluxApp, text: str) -> tuple[int, int]:
    for y, line in enumerate(screen_lines(app)):
        if text in line:
            return Content(line[:line.index(text)]).cell_length, y
    raise AssertionError(f"Text is not visible: {text!r}\n{screen_text(app)}")


def text_color(app: RepluxApp, text: str, *, row: int = -1) -> tuple[int, int, int]:
    """Read the foreground RGB at a label, defaulting to the statusline."""
    lines = screen_lines(app)
    if row < 0:
        row += len(lines)
    line = lines[row]
    x = Content(line[:line.index(text)]).cell_length
    color = app.screen.get_style_at(x, row).color
    assert color is not None and color.triplet is not None
    return color.triplet
