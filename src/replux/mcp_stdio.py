"""Connect SDK message streams to a child with an explicit environment."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

import anyio
from anyio.abc import ByteSendStream, ObjectReceiveStream, ObjectSendStream
from anyio.streams.buffered import BufferedByteReceiveStream
from mcp.os.posix.utilities import terminate_posix_process_tree
from mcp.shared.message import SessionMessage
from mcp.types import jsonrpc_message_adapter

from replux.config import MCPServerConfig


class MissingEnvironmentVariable(Exception):
    """A required parent variable was not set for this server."""


@dataclass
class _ServerOutput(ObjectReceiveStream[SessionMessage]):
    pipe: BufferedByteReceiveStream

    async def receive(self) -> SessionMessage:
        try:
            line = await self.pipe.receive_until(b"\n", sys.maxsize)
        except anyio.IncompleteRead:
            raise anyio.EndOfStream from None
        return SessionMessage(jsonrpc_message_adapter.validate_json(line, by_name=False))

    async def aclose(self) -> None:
        await self.pipe.aclose()


@dataclass
class _ServerInput(ObjectSendStream[SessionMessage]):
    pipe: ByteSendStream

    async def send(self, item: SessionMessage) -> None:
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
            yield _ServerOutput(BufferedByteReceiveStream(process.stdout)), _ServerInput(process.stdin)
        finally:
            await process.stdin.aclose()
            with anyio.move_on_after(1):
                await process.wait()
            # A launcher can leave its stdio server running in the same group.
            await terminate_posix_process_tree(process, timeout_seconds=1)
