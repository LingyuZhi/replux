"""YAML metadata shared by Markdown Agent and Skill definitions."""

from pathlib import Path
import re

import yaml


def parse_fields(text: str) -> dict[str, object]:
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if not isinstance(node, yaml.MappingNode):
            raise ValueError("Expected a frontmatter mapping.")
        fields: dict[str, object] = {}
        for key, value in node.value:
            if not isinstance(key, yaml.ScalarNode):
                raise ValueError("Expected a field name.")
            if key.value in fields:
                raise ValueError(f"Duplicate field: {key.value}.")
            try:
                fields[key.value] = loader.construct_object(value, deep=True)
            except (KeyError, IndexError, ValueError) as error:
                raise ValueError(f"{key.value}: invalid YAML value.") from error
        return fields
    finally:
        loader.dispose()


def read_markdown(path: Path) -> tuple[dict[str, object], str]:
    text = path.read_text(encoding="utf-8")
    header = re.match(r"---[ \t]*\n(.*?)^---[ \t]*(?:\n|$)", text, re.MULTILINE | re.DOTALL)
    if header is None:
        raise ValueError("Expected YAML frontmatter between --- lines.")
    return parse_fields(header[1]), text[header.end():]
