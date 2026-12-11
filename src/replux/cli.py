"""Validate startup configuration before creating the chat interface."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import httpx2 as httpx

from replux.config import ConfigError, load_config
from replux.agent import create_agent
from replux.permissions import PERMISSION_MODES, PermissionMode
from replux.tools.process import BashNotFound, RipgrepNotFound, require_bash, require_ripgrep
from replux.tui import RepluxApp


def create_app(
    argv: Sequence[str] | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    user_path: Path | None = None,
    project_path: Path | None = None,
    local_path: Path | None = None,
) -> RepluxApp:
    parser = argparse.ArgumentParser(prog="replux", description="Replux terminal AI assistant")
    parser.add_argument("--config", type=Path, help="Configuration file (default: ~/.replux/config.yaml)")
    parser.add_argument(
        "--permission-mode",
        choices=PERMISSION_MODES,
        default=None,
        help=f"Permission mode ({', '.join(PERMISSION_MODES)})",
    )
    args = parser.parse_args(argv)
    permission_mode: PermissionMode | None = args.permission_mode
    try:
        config = load_config(args.config)
        bash = require_bash()
        ripgrep = require_ripgrep()
        agent = create_agent(
            config,
            transport=transport,
            bash=bash,
            ripgrep=ripgrep,
            permission_mode=permission_mode,
            user_path=user_path,
            project_path=project_path,
            local_path=local_path,
        )
    except (ConfigError, BashNotFound, RipgrepNotFound) as error:
        parser.error(str(error))
    return RepluxApp(agent, model=config.model)


def main() -> None:
    app = create_app()
    app.run()
    raise SystemExit(app.return_code)
