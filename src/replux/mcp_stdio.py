"""Connect SDK message streams to a child with an explicit environment."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import anyio
from anyio.abc import ByteSendStream, ObjectReceiveStream, ObjectSendStream
from anyio.streams.buffered import BufferedByteReceiveStream
from mcp.os.posix.utilities import terminate_posix_process_tree
from mcp.shared.message import SessionMessage
from mcp.types import PARSE_ERROR, ErrorData, JSONRPCError, JSONRPCRequest, RequestId, jsonrpc_message_adapter
from pydantic import ValidationError

from replux.config import MCPServerConfig, MissingEnvironmentVariable


@dataclass
class _ServerOutput(ObjectReceiveStream[SessionMessage]):
    pipe: BufferedByteReceiveStream
    last_call_id: RequestId | None = None

    async def receive(self) -> SessionMessage:
        try:
            line = await self.pipe.receive_until(b"\n", sys.maxsize)
        except anyio.IncompleteRead:
            raise anyio.EndOfStream from None
        try:
            return SessionMessage(jsonrpc_message_adapter.validate_json(line, by_name=False))
        except ValidationError:
            if self.last_call_id is None:
                raise
            # Keep a late response paired with its own request. Only fall back to
            # the serial call's ID when the malformed envelope has no usable ID.
            try:
                envelope = json.loads(line)
            except json.JSONDecodeError:
                envelope = None
            request_id = envelope.get("id") if isinstance(envelope, dict) else None
            if type(request_id) not in (str, int):
                request_id = self.last_call_id
            error = ErrorData(code=PARSE_ERROR, message="Invalid JSON-RPC response.")
            return SessionMessage(JSONRPCError(jsonrpc="2.0", id=request_id, error=error))

    async def aclose(self) -> None:
        await self.pipe.aclose()


@dataclass
class _ServerInput(ObjectSendStream[SessionMessage]):
    pipe: ByteSendStream
    output: _ServerOutput

    async def send(self, item: SessionMessage) -> None:
        if isinstance(item.message, JSONRPCRequest) and item.message.method == "tools/call":
            self.output.last_call_id = item.message.id
        message = item.message.model_dump_json(by_alias=True, exclude_unset=True)
        await self.pipe.send((message + "\n").encode())

    async def aclose(self) -> None:
        await self.pipe.aclose()


def server_environment(config: MCPServerConfig) -> dict[str, str]:
    env = {}
    for name in config.env_vars:
        if name not in os.environ:
            raise MissingEnvironmentVariable(name)
        env[name] = os.environ[name]
    env.update(config.env)
    return env


@asynccontextmanager
async def stdio_transport(
    config: MCPServerConfig, root: Path, env: dict[str, str],
) -> AsyncIterator[tuple[_ServerOutput, _ServerInput]]:
    # The SDK's default stdio launcher merges additional parent variables.
    assert config.command is not None
    process = await anyio.open_process(
        [config.command, *config.args], cwd=root / config.cwd, env={"PATH": os.environ.get("PATH", os.defpath), **env},
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    async with process:
        assert process.stdin is not None and process.stdout is not None
        try:
            output = _ServerOutput(BufferedByteReceiveStream(process.stdout))
            yield output, _ServerInput(process.stdin, output)
        finally:
            await process.stdin.aclose()
            with anyio.move_on_after(1):
                await process.wait()
            # A launcher can leave its stdio server running in the same group.
            await terminate_posix_process_tree(process, timeout_seconds=1)
