"""Check MCP input schemas against their declared JSON Schema dialect."""

from typing import Any

from jsonschema import SchemaError  # type: ignore[import-untyped]
from jsonschema.validators import validator_for  # type: ignore[import-untyped]
from mcp import Tool
from pydantic import ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import specification_with


DEFAULT_DIALECT = "https://json-schema.org/draft/2020-12/schema"


def input_validator_class(schema: dict[str, Any]) -> Any:
    """Use the MCP default only for schemas that omit the dialect."""
    dialect = schema.get("$schema", DEFAULT_DIALECT)
    if not isinstance(dialect, str):
        return None
    return validator_for({"$schema": dialect}, default=None)


def filter_tool_page(tools: list[Any]) -> list[str]:
    """Remove unusable entries before SDK page validation and report them individually."""
    valid = []
    errors = []
    for entry in tools:
        try:
            tool = Tool.model_validate(entry, by_name=False)
        except ValidationError as error:
            issue = error.errors(include_input=False)[0]
            name = entry.get("name", "Unnamed tool") if isinstance(entry, dict) else "Unnamed tool"
            field = ".".join(map(str, issue["loc"])) or "tool"
            reason = "missing" if issue["type"] == "missing" else "invalid"
            errors.append(f"{name}: {reason} {field}.")
            continue
        if not tool.name:
            errors.append("Missing tool name.")
        elif problem := _input_schema_error(tool.input_schema):
            errors.append(f"{tool.name}: {problem}")
        else:
            valid.append(entry)
    tools[:] = valid
    return errors


def _input_schema_error(schema: dict[str, Any]) -> str | None:
    if schema.get("type") != "object":
        return "inputSchema must describe an object."
    validator = input_validator_class(schema)
    if validator is None:
        return "unsupported inputSchema dialect."
    try:
        validator.check_schema(schema)
    except SchemaError as error:
        return f"invalid inputSchema at {error.json_path} ({error.validator})."

    # Walk schema positions, not example/default data that happens to contain "$ref".
    root = specification_with(schema.get("$schema", DEFAULT_DIALECT)).create_resource(schema)
    registry: Registry[Any] = Registry()
    pending = [(root, registry.resolver_with_root(root))]
    while pending:
        resource, resolver = pending.pop()
        if isinstance(resource.contents, bool):
            continue
        for key in ("$ref", "$dynamicRef", "$recursiveRef"):
            if key in resource.contents:
                try:
                    target = resolver.lookup(resource.contents[key])
                except (Unresolvable, ValueError):
                    return f"unresolved inputSchema reference ({key})."
                if not isinstance(target.contents, (dict, bool)):
                    return f"inputSchema reference ({key}) must point to a schema."
        pending.extend((child, resolver.in_subresource(child)) for child in resource.subresources())
    return None
