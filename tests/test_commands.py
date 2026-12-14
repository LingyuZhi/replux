"""Public registration and discovery of user commands."""

from dataclasses import replace

import pytest

from replux.commands import Command, CommandRegistry, CommandResult


HELP = Command(
    name="help", aliases=("h",), description="List commands.", usage="/help",
    type="local", handler=lambda context: CommandResult("Commands"),
)


@pytest.mark.parametrize(("name", "aliases", "conflict"), [
    ("HELP", (), "HELP"),
    ("H", (), "H"),
    ("other", ("new", "Help"), "Help"),
    ("other", ("new", "H"), "H"),
    ("other", ("OTHER",), "OTHER"),
    ("other", ("new", "NEW"), "NEW"),
])
def test_conflicts_leave_the_command_and_aliases_intact(
    name: str, aliases: tuple[str, ...], conflict: str,
) -> None:
    registry = CommandRegistry()
    registry.register(HELP)
    with pytest.raises(ValueError, match=conflict):
        registry.register(replace(HELP, name=name, aliases=aliases))
    assert registry.get("Help") is registry.get("H") is HELP
    assert registry.get("other") is registry.get("new") is None


def test_discovery_lists_each_visible_command_once_in_registration_order() -> None:
    registry = CommandRegistry()
    history = replace(HELP, name="history", aliases=("hist",))
    clear = replace(HELP, name="clear", aliases=("home",))
    hidden = replace(HELP, name="hidden", aliases=(), hidden=True)
    for command in (clear, history, hidden, HELP):
        registry.register(command)

    assert registry.get("hidden") is hidden
    assert registry.complete("") == [clear, history, HELP]
    assert registry.complete("H") == [HELP, history, clear]
    assert registry.complete("hi") == [history]
