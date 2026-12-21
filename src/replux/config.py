"""Read the user configuration and layered permissions at startup."""

from collections.abc import Hashable
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Literal, cast, get_args
from urllib.parse import urlsplit

from anthropic.types import ThinkingConfigParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

from replux.permissions.rules import parse_rule
from replux.permissions.types import (
    PERMISSION_MODES,
    PermissionEffect,
    PermissionLayerConfig,
    PermissionMode,
    PermissionsConfig,
    validate_permission_effect,
)
from replux.tools.commit import commit_file


DEFAULT_ANTHROPIC_MAX_OUTPUT_TOKENS = 128_000
DEFAULT_CONTEXT_WINDOW = 128_000
# Bailian's Anthropic endpoint serves Messages but has no model discovery API.
# https://help.aliyun.com/zh/model-studio/anthropic-api-messages
_BAILIAN_MODELS = (
    "qwen4-max", "qwen3.8-max", "qwen3.8-flash", "deepseek-v4.1-flash",
    "deepseek-v4-pro", "glm-5.3", "kimi-k3.1-pro",
)
ThinkingEffort = Literal["low", "medium", "high", "xhigh", "max"]
ReasoningEffort = Literal["auto", ThinkingEffort]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = get_args(ReasoningEffort)
_PERMISSIONS_FIELDS = frozenset({"mode", "allowed_paths", "allow", "ask", "deny"})


class ConfigError(ValueError):
    """A startup error whose message contains no configuration values."""


class MissingEnvironmentVariable(Exception):
    """A required parent variable was not set for this MCP server."""


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_scalar(self, node: yaml.ScalarNode | yaml.MappingNode) -> str:
        allowed = {"str", "int", "float", "bool", "null"}
        if node.tag.removeprefix("tag:yaml.org,2002:") not in allowed:
            raise ConfigError("Configuration contains an unsupported YAML scalar type.")
        return super().construct_scalar(node)

    def construct_mapping(self, node: yaml.Node, deep: bool = False) -> dict[Hashable, object]:
        if not isinstance(node, yaml.MappingNode):
            raise ConfigError("Configuration must be a YAML mapping.")
        result: dict[Hashable, object] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigError("Configuration field names must be strings.")
            if key in result:
                raise ConfigError("Configuration contains duplicate fields.")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


class MCPServerConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    enabled: bool = True
    command: str | None = Field(default=None, pattern=r"\S", repr=False)
    args: list[str] = Field(default_factory=list, repr=False)
    cwd: str = Field(default=".", pattern=r"\S")
    env: dict[str, str] = Field(default_factory=dict, repr=False)
    env_vars: list[str] = Field(default_factory=list)
    url: str | None = Field(default=None, pattern=r"\S", repr=False)
    bearer_token_env: str | None = Field(default=None, pattern=r"\S")
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    env_headers: dict[str, str] = Field(default_factory=dict)
    startup_timeout_seconds: float = Field(default=10, gt=0)
    tool_timeout_seconds: float = Field(default=60, gt=0)
    enabled_tools: list[str] | None = None
    plan_tools: list[str] = Field(default_factory=list)
    tool_aliases: dict[str, str] = Field(default_factory=dict)

    @property
    def transport(self) -> Literal["stdio", "http"]:
        return "http" if self.url else "stdio"


def _valid_http_url(value: str, *, allow_query: bool) -> bool:
    try:
        url = urlsplit(value)
        url.port
    except ValueError:
        return False
    return (
        url.scheme in {"http", "https"} and bool(url.hostname)
        and url.username is None and not url.fragment and (allow_query or not url.query)
        and all(char.isprintable() and not char.isspace() for char in value)
    )


def valid_header_value(value: str) -> bool:
    return value == value.strip() and value.isascii() and value.isprintable()


def _validate_mcp_transport(name: str, server: MCPServerConfig) -> None:
    fields = server.model_fields_set
    if server.url is not None:
        if fields & {"args", "cwd", "env", "env_vars"}:
            raise ConfigError(f"MCP server {name} cannot use stdio settings with url.")
        if not _valid_http_url(server.url, allow_query=True):
            raise ConfigError(f"MCP server {name} needs a valid HTTP(S) URL.")
        headers = [*server.headers, *server.env_headers]
        variables = list(server.env_headers.values())
        if server.bearer_token_env:
            headers.append("Authorization")
            variables.append(server.bearer_token_env)
        if len({key.lower() for key in headers}) != len(headers):
            raise ConfigError(f"MCP server {name} defines the same HTTP header twice.")
        if any(not re.fullmatch(r"[!#$%&'*+.^_~|0-9A-Za-z-]+", key) for key in headers):
            raise ConfigError(f"MCP server {name} has an invalid HTTP header name.")
        if not all(map(valid_header_value, server.headers.values())):
            raise ConfigError(f"MCP server {name} has an invalid HTTP header value.")
    else:
        if fields & {"headers", "env_headers", "bearer_token_env"}:
            raise ConfigError(f"MCP server {name} cannot use HTTP settings with command.")
        assert server.command is not None
        variables = [*server.env, *server.env_vars]
        if any("\x00" in item for item in (server.command, server.cwd, *server.args, *server.env.values())):
            raise ConfigError(f"MCP server {name} process settings must not contain NUL bytes.")
    if any(not key.strip() or "=" in key or "\x00" in key for key in variables):
        raise ConfigError(f"MCP server {name} has an invalid environment variable name.")


def _mcp_servers(value: object) -> dict[str, MCPServerConfig]:
    if not isinstance(value, dict):
        raise ConfigError("mcp_servers must be a mapping.")
    servers = {}
    for name, entry in value.items():
        if not name.strip() or not isinstance(entry, dict):
            raise ConfigError("Each MCP server needs a non-empty name and a configuration mapping.")
        if ("command" in entry) == ("url" in entry):
            raise ConfigError(f"MCP server {name} must specify exactly one of command or url.")
        if any(entry[key] is None for key in entry.keys() & {"command", "url", "bearer_token_env"}):
            raise ConfigError(f"MCP server {name} requires non-empty strings for transport settings.")
        if "enabled_tools" in entry and entry["enabled_tools"] is None:
            raise ConfigError(f"MCP server {name}, enabled_tools: expected a list of tool names.")
        try:
            server = MCPServerConfig.model_validate(entry)
        except ValidationError as error:
            issue = error.errors(include_input=False)[0]
            if issue["type"] == "extra_forbidden":
                raise ConfigError(f"MCP server {name} contains unknown fields.") from None
            raise ConfigError(f"MCP server {name}, {issue['loc'][0]}: {issue['msg']}.") from None
        _validate_mcp_transport(name, server)
        servers[name] = server
    return servers


@dataclass(frozen=True)
class ProviderConfig:
    protocol: str
    model: str
    base_url: str
    api_key: str = field(repr=False)
    max_output_tokens: int | None = None
    timeout_seconds: float | None = None
    thinking: ThinkingConfigParam | None = None
    thinking_effort: ThinkingEffort | None = None
    name: str | None = None
    classifier_model: str | None = None
    mcp_servers: dict[str, MCPServerConfig] = field(default_factory=dict, repr=False)
    image_input: bool = True
    context_window: int = DEFAULT_CONTEXT_WINDOW
    memory_model: str | None = None
    models: tuple[str, ...] = ()
    plugin_roots: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if type(self.context_window) is not int or self.context_window <= 0:
            raise ConfigError("context_window must be a positive integer.")

    @property
    def model_choices(self) -> tuple[str, ...]:
        url = urlsplit(self.base_url)
        host = url.hostname or ""
        bailian = (
            host in {"dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com"}
            or (host.endswith(".maas.aliyuncs.com") and not host.startswith("token-plan."))
        )
        choices = (self.model, *self.models)
        if self.protocol == "anthropic" and bailian and url.path.rstrip("/") == "/apps/anthropic":
            choices += _BAILIAN_MODELS
        return tuple(dict.fromkeys(choices))


def load_config(path: Path | None = None) -> ProviderConfig:
    selected = path if path is not None else Path.home() / ".replux" / "config.yaml"
    try:
        with selected.open(encoding="utf-8") as source:
            values = yaml.load(source, Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError):
        raise ConfigError("Cannot read the configuration file. Check the path, permissions, and UTF-8 encoding.") from None
    except ConfigError:
        raise
    except (yaml.YAMLError, ValueError, KeyError, IndexError):
        # PyYAML scalar constructors can raise built-in conversion errors.
        raise ConfigError("Configuration is not valid YAML.") from None

    if not isinstance(values, dict):
        raise ConfigError("Configuration must be a YAML mapping.")
    servers = _mcp_servers(values.pop("mcp_servers", {}))
    roots = values.pop("plugin_roots", [])
    if not isinstance(roots, list) or any(not isinstance(root, str) or not root.strip() for root in roots):
        raise ConfigError("plugin_roots must be a list of non-empty paths.")
    plugin_roots = tuple(selected.parent.absolute() / Path(root).expanduser() for root in roots)
    name = None
    if "providers" in values:
        if values.keys() != {"providers"}:
            raise ConfigError("Only providers, mcp_servers and plugin_roots are supported at the top level.")
        providers = values["providers"]
        if not isinstance(providers, list) or len(providers) != 1:
            raise ConfigError("Exactly one provider must be active. Comment out the unused providers.")
        values = providers[0]
        if not isinstance(values, dict):
            raise ConfigError("Each provider must be a YAML mapping.")
        name = _required_string(values, "name")
    allowed = {
        "protocol", "model", "models", "classifier_model", "memory_model", "base_url", "api_key", "thinking",
        "image_input", "context_window",
    }
    allowed.update({"name"} if name is not None else {"max_output_tokens", "timeout_seconds"})
    if values.keys() - allowed:
        raise ConfigError(f"Configuration contains unknown fields. Supported fields: {', '.join(sorted(allowed))}.")

    protocol = _required_string(values, "protocol")
    if protocol not in {"anthropic", "openai"}:
        raise ConfigError("protocol must be anthropic or openai.")
    model = _required_string(values, "model")
    models = values.get("models", [])
    if not isinstance(models, list) or any(
        not isinstance(item, str) or not re.fullmatch(r"\S+", item) for item in models
    ):
        raise ConfigError("models must be a list of model IDs without whitespace.")
    image_input = values.get("image_input", True)
    if not isinstance(image_input, bool):
        raise ConfigError("image_input must be a boolean.")
    classifier_model = _required_string(values, "classifier_model") if "classifier_model" in values else None
    memory_model = _required_string(values, "memory_model") if "memory_model" in values else None
    base_url = _required_string(values, "base_url")
    api_key = _required_string(values, "api_key")
    if not valid_header_value(api_key):
        raise ConfigError("api_key must be a valid ASCII header value, without control characters or leading or trailing whitespace.")
    if not _valid_http_url(base_url, allow_query=False):
        raise ConfigError("base_url must be a valid HTTP(S) base URL.")

    max_tokens = values.get("max_output_tokens")
    if "max_output_tokens" in values and (type(max_tokens) is not int or max_tokens <= 0):
        raise ConfigError("max_output_tokens must be a positive integer.")
    timeout = values.get("timeout_seconds")
    if "timeout_seconds" in values:
        if type(timeout) not in {int, float}:
            raise ConfigError("timeout_seconds must be a finite positive number.")
        try:
            timeout = float(cast(int | float, timeout))
        except OverflowError:
            raise ConfigError("timeout_seconds must be a finite positive number.") from None
        if not math.isfinite(timeout) or timeout <= 0:
            raise ConfigError("timeout_seconds must be a finite positive number.")

    thinking = None
    effort = None
    if "thinking" in values:
        value = values["thinking"]
        if isinstance(value, str):
            if value not in REASONING_EFFORTS:
                raise ConfigError("thinking must be auto, low, medium, high, xhigh, or max.")
            effort = value if value != "auto" else None
        else:
            if name is not None:
                raise ConfigError("thinking must be auto, low, medium, high, xhigh, or max.")
            if protocol == "openai":
                raise ConfigError("OpenAI thinking must be auto, low, medium, high, xhigh, or max; Anthropic configuration mappings are not supported.")
            thinking = _thinking_config(value, max_tokens or DEFAULT_ANTHROPIC_MAX_OUTPUT_TOKENS)
    return ProviderConfig(
        protocol, model, base_url, api_key, max_tokens, timeout, thinking, effort, name,
        classifier_model=classifier_model, mcp_servers=servers, image_input=image_input,
        context_window=values.get("context_window", DEFAULT_CONTEXT_WINDOW), memory_model=memory_model,
        models=tuple(models), plugin_roots=plugin_roots,
    )


def _thinking_config(value: object, max_tokens: int) -> ThinkingConfigParam:
    if not isinstance(value, dict):
        raise ConfigError("thinking must be a mapping containing type.")
    if value.keys() - {"type", "budget_tokens", "display"}:
        raise ConfigError("thinking contains unknown fields. Supported fields: type, budget_tokens, display.")
    mode = value.get("type")
    if not isinstance(mode, str) or mode not in {"enabled", "adaptive", "disabled"}:
        raise ConfigError("thinking.type must be enabled, adaptive, or disabled.")
    if mode == "enabled":
        budget = value.get("budget_tokens")
        if type(budget) is not int or not 1024 <= budget < max_tokens:
            raise ConfigError("thinking.budget_tokens must be an integer of at least 1024 and less than max_output_tokens.")
    elif "budget_tokens" in value:
        raise ConfigError("thinking.budget_tokens can only be set in enabled mode.")
    if "display" in value:
        if mode == "disabled":
            raise ConfigError("thinking.display cannot be set in disabled mode.")
        if value["display"] != "summarized":
            raise ConfigError("thinking.display must be summarized.")
    return cast(ThinkingConfigParam, value)


def _required_string(values: dict[str, object], name: str) -> str:
    value = values.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string.")
    return value


def load_permissions_config(
    root: Path | None = None,
    *,
    user_path: Path | None = None,
    project_path: Path | None = None,
    local_path: Path | None = None,
) -> PermissionsConfig:
    """Load and strictly validate user, project, and local YAML permission layers."""
    base = root if root is not None else Path.cwd()
    selected_user = user_path if user_path is not None else Path.home() / ".replux" / "permissions.yaml"
    selected_project = project_path if project_path is not None else base / ".replux" / "permissions.yaml"
    selected_local = local_path if local_path is not None else base / ".replux" / "permissions.local.yaml"
    return PermissionsConfig(
        user=_load_permission_layer(selected_user, scope="user"),
        project=_load_permission_layer(selected_project, scope="project"),
        local=_load_permission_layer(selected_local, scope="local"),
    )


def _load_permission_layer(path: Path, *, scope: Literal["user", "project", "local"]) -> PermissionLayerConfig:
    try:
        with path.open(encoding="utf-8") as source:
            loader = _UniqueKeyLoader(source)
            try:
                node = loader.get_single_node()
                if node is None:
                    return PermissionLayerConfig()
                values = loader.construct_document(node)
            finally:
                loader.dispose()
    except FileNotFoundError:
        if path.is_symlink():
            raise ConfigError(
                f"Cannot read the {scope} permissions configuration file. Check the path, permissions, and UTF-8 encoding."
            ) from None
        return PermissionLayerConfig()
    except (OSError, UnicodeError):
        raise ConfigError(
            f"Cannot read the {scope} permissions configuration file. Check the path, permissions, and UTF-8 encoding."
        ) from None
    except ConfigError as error:
        raise ConfigError(f"Invalid {scope} permissions configuration: {error}") from None
    except (yaml.YAMLError, ValueError, KeyError, IndexError):
        raise ConfigError(f"Invalid {scope} permissions configuration: not valid YAML.") from None

    if not isinstance(values, dict):
        raise ConfigError(f"Invalid {scope} permissions configuration: must be a YAML mapping.")
    if values.keys() - _PERMISSIONS_FIELDS:
        supported = ", ".join(sorted(_PERMISSIONS_FIELDS))
        raise ConfigError(
            f"Invalid {scope} permissions configuration: contains unknown fields. Supported fields: {supported}."
        )

    mode: PermissionMode | None = None
    if "mode" in values:
        raw_mode = values["mode"]
        if not isinstance(raw_mode, str) or raw_mode not in PERMISSION_MODES:
            expected = ", ".join(PERMISSION_MODES)
            raise ConfigError(f"Invalid {scope} permissions configuration: mode must be one of: {expected}.")
        mode = raw_mode

    allowed_paths = _allowed_paths_list(values, scope=scope)
    allow = _rule_list(values, "allow", scope=scope)
    ask = _rule_list(values, "ask", scope=scope)
    deny = _rule_list(values, "deny", scope=scope)
    return PermissionLayerConfig(
        mode=mode,
        allowed_paths=allowed_paths,
        allow=allow,
        ask=ask,
        deny=deny,
    )


def _raw_string_list(
    values: dict[str, object],
    field_name: str,
    *,
    scope: Literal["user", "project", "local"],
) -> list[str]:
    if field_name not in values:
        return []
    raw = values[field_name]
    if not isinstance(raw, list):
        raise ConfigError(f"Invalid {scope} permissions configuration: {field_name} must be a list of strings.")
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ConfigError(f"Invalid {scope} permissions configuration: {field_name} must be a list of strings.")
        items.append(item)
    return items


def _allowed_paths_list(
    values: dict[str, object],
    *,
    scope: Literal["user", "project", "local"],
) -> tuple[str, ...]:
    items = _raw_string_list(values, "allowed_paths", scope=scope)
    for item in items:
        if not item.strip():
            raise ConfigError(
                f"Invalid {scope} permissions configuration: allowed_paths entries must be non-empty strings."
            )
        if "\x00" in item:
            raise ConfigError(
                f"Invalid {scope} permissions configuration: allowed_paths entries must not contain NUL bytes."
            )
    return tuple(items)


def _rule_list(
    values: dict[str, object],
    field_name: str,
    *,
    scope: Literal["user", "project", "local"],
) -> tuple[str, ...]:
    items = _raw_string_list(values, field_name, scope=scope)
    for item in items:
        try:
            parse_rule(item)
        except ValueError:
            raise ConfigError(
                f"Invalid {scope} permissions configuration: {field_name} contains an invalid rule."
            ) from None
    return tuple(items)


def append_local_permission_rule(
    path: Path,
    rule: str,
    *,
    effect: PermissionEffect = "allow",
) -> None:
    """Append one validated rule to a local permissions YAML file atomically, preserving other fields."""
    validated_effect = validate_permission_effect(effect)
    parse_rule(rule)
    existing = _load_permission_layer(path, scope="local")
    buckets: dict[PermissionEffect, list[str]] = {
        "allow": list(existing.allow),
        "ask": list(existing.ask),
        "deny": list(existing.deny),
    }
    if rule in buckets[validated_effect] and path.exists():
        return
    if rule not in buckets[validated_effect]:
        buckets[validated_effect].append(rule)
    payload: dict[str, object] = {}
    if existing.mode is not None:
        payload["mode"] = existing.mode
    if existing.allowed_paths:
        payload["allowed_paths"] = list(existing.allowed_paths)
    if buckets["allow"]:
        payload["allow"] = buckets["allow"]
    if buckets["ask"]:
        payload["ask"] = buckets["ask"]
    if buckets["deny"]:
        payload["deny"] = buckets["deny"]
    rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    commit_file(path, rendered.encode("utf-8"), lambda: None)
