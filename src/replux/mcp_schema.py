"""Check MCP input schemas against their declared JSON Schema dialect."""

from dataclasses import dataclass
import json
from typing import Any, TYPE_CHECKING

from anyio.abc import ObjectReceiveStream, ObjectSendStream
from jsonschema import SchemaError, ValidationError as JSONSchemaValidationError  # type: ignore[import-untyped]
from jsonschema.validators import validator_for  # type: ignore[import-untyped]
from mcp import JSONRPCError, JSONRPCRequest, JSONRPCResponse, Tool
from mcp.shared.message import SessionMessage
from mcp.types import RequestId
from pydantic import ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import specification_with

if TYPE_CHECKING:
    from mcp.client._transport import ReadStream, TransportStreams, WriteStream


DEFAULT_DIALECT = "https://json-schema.org/draft/2020-12/schema"


@dataclass
class _CatalogReader(ObjectReceiveStream[SessionMessage | Exception]):
    stream: "ReadStream[SessionMessage | Exception]"
    errors: list[str]
    request_id: RequestId | None = None
    method: str | None = None

    async def receive(self) -> SessionMessage | Exception:
        item = await self.stream.receive()
        if isinstance(item, Exception):
            return item
        message = item.message
        # Discovery and calls are serial per server. A server that could not parse
        # the request can reject it with a null ID, which the SDK would drop.
        if isinstance(message, JSONRPCError) and message.id is None:
            message.id = self.request_id
        if isinstance(message, JSONRPCResponse) and message.id == self.request_id and self.method == "tools/list":
            if isinstance(tools := message.result.get("tools"), list):
                self.errors.extend(filter_tool_page(tools))
        return item

    async def aclose(self) -> None:
        await self.stream.aclose()


@dataclass
class _CatalogWriter(ObjectSendStream[SessionMessage]):
    stream: "WriteStream[SessionMessage]"
    reader: _CatalogReader

    async def send(self, item: SessionMessage) -> None:
        if isinstance(item.message, JSONRPCRequest):
            self.reader.request_id = item.message.id
            self.reader.method = item.message.method
        await self.stream.send(item)

    async def aclose(self) -> None:
        await self.stream.aclose()


def validate_catalog(streams: "TransportStreams", errors: list[str]) -> "TransportStreams":
    # The SDK rejects a whole tools/list page if even one inputSchema is missing.
    incoming, outgoing = streams
    reader = _CatalogReader(incoming, errors)
    return reader, _CatalogWriter(outgoing, reader)


def input_validator_class(schema: dict[str, Any]) -> Any:
    """Use the MCP default only for schemas that omit the dialect."""
    dialect = schema.get("$schema", DEFAULT_DIALECT)
    if not isinstance(dialect, str):
        return None
    return validator_for({"$schema": dialect}, default=None)


def compile_input_validator(schema: dict[str, Any]) -> Any:
    validator = input_validator_class(schema)
    assert validator is not None
    return validator(schema, registry=Registry())


def parse_schema_arguments(
    tool_name: str, arguments: str, validator: Any, *, field: str = "inputSchema",
) -> dict[str, Any] | str:
    """Parse JSON arguments and validate them against a compiled JSON Schema validator."""
    try:
        params = json.loads(arguments)
        validator.validate(params)
    except json.JSONDecodeError as error:
        return f"Invalid JSON for {tool_name}: {error.msg}."
    except JSONSchemaValidationError as error:
        return f"Invalid arguments at {error.json_path}: {error.message}."
    except Unresolvable:
        return f"Unresolved {field} reference for {tool_name}."
    assert isinstance(params, dict)
    return params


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
        elif problem := input_schema_error(tool.input_schema):
            errors.append(f"{tool.name}: {problem}")
        else:
            valid.append(entry)
    tools[:] = valid
    return errors


def input_schema_error(schema: dict[str, Any], *, field: str = "inputSchema") -> str | None:
    if schema.get("type") != "object":
        return f"{field} must describe an object."
    validator = input_validator_class(schema)
    if validator is None:
        return f"unsupported {field} dialect."
    try:
        validator.check_schema(schema)
    except SchemaError as error:
        return f"invalid {field} at {error.json_path} ({error.validator})."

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
                    return f"unresolved {field} reference ({key})."
                if not isinstance(target.contents, (dict, bool)):
                    return f"{field} reference ({key}) must point to a schema."
        pending.extend((child, resolver.in_subresource(child)) for child in resource.subresources())
    return None
