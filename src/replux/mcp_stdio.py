"""Connect SDK message streams to a child with an explicit environment."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
import sys

import anyio
from anyio.abc import ByteSendStream, ObjectReceiveStream, ObjectSendStream
from anyio.streams.buffered import BufferedByteReceiveStream
from mcp.os.posix.utilities import terminate_posix_process_tree
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCRequest, JSONRPCResponse, RequestId, jsonrpc_message_adapter

from replux.config import MCPServerConfig
from replux.mcp_schema import filter_tool_page


class MissingEnvironmentVariable(Exception):
    """A required parent variable was not set for this server."""


@dataclass
class _ServerOutput(ObjectReceiveStream[SessionMessage]):
    pipe: BufferedByteReceiveStream
    listing_id: RequestId | None = None
    tool_errors: list[str] = field(default_factory=list)

    async def receive(self) -> SessionMessage:
        try:
            line = await self.pipe.receive_until(b"\n", sys.maxsize)
        except anyio.IncompleteRead:
            raise anyio.EndOfStream from None
        message = jsonrpc_message_adapter.validate_json(line, by_name=False)
        # The SDK rejects a whole tools/list page if even one inputSchema is missing.
        if isinstance(message, JSONRPCResponse) and message.id == self.listing_id:
            self.listing_id = None
            if isinstance(tools := message.result.get("tools"), list):
                self.tool_errors.extend(filter_tool_page(tools))
        return SessionMessage(message)

    async def aclose(self) -> None:
        await self.pipe.aclose()


@dataclass
class _ServerInput(ObjectSendStream[SessionMessage]):
    pipe: ByteSendStream
    output: _ServerOutput

    async def send(self, item: SessionMessage) -> None:
        if isinstance(item.message, JSONRPCRequest) and item.message.method == "tools/list":
            self.output.listing_id = item.message.id
        message = item.message.model_dump_json(by_alias=True, exclude_unset=True)
        await self.pipe.send((message + "\n").encode())

    async def aclose(self) -> None:
        await self.pipe.aclose()


@asynccontextmanager
async def stdio_transport(
    config: MCPServerConfig, root: Path,
) -> AsyncIterator[tuple[_ServerOutput, _ServerInput]]:
    # The SDK's default stdio launcher merges additional parent variables.
    env = {"PATH": os.environ.get("PATH", os.defpath)}
    for name in config.env_vars:
        if name not in os.environ:
            raise MissingEnvironmentVariable(name)
        env[name] = os.environ[name]
    env.update(config.env)
    process = await anyio.open_process(
        [config.command, *config.args], cwd=root / config.cwd, env=env,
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
