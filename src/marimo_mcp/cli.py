"""Command line entry points for MCP clients and marimo Pair."""

import argparse
import getpass
import os
import sys
from pathlib import Path

from . import __version__
from .connections import default_state_dir, save_connection
from .server import build_server


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="marimo-mcp", description="Molab MCP over standard I/O"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    signin = commands.add_parser(
        "login", help="Sign in manually in a dedicated Chrome or Chromium window"
    )
    signin.add_argument("--state-dir", type=Path, default=default_state_dir())
    signin.add_argument("--executable", help="Path to the installed browser")
    owner = commands.add_parser(
        "owner", help="Operate the signed-in Molab browser and notebooks"
    )
    owner.add_argument(
        "--state-dir",
        type=Path,
        default=default_state_dir(),
        help="Private location for browser profile and Pair files",
    )
    owner.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Local directory for file transfers, cell artifacts and UI imports/exports",
    )
    owner.add_argument(
        "--headless",
        action="store_true",
        help="Reuse an already signed-in profile without a window",
    )
    agent = commands.add_parser(
        "agent", help="Expose notebook tools using one Pair connection"
    )
    agent.add_argument(
        "--connection",
        type=Path,
        required=True,
        help="Private JSON file issued by the owner",
    )
    agent.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Local directory for file transfers and cell artifacts",
    )
    imported = commands.add_parser(
        "import-pair",
        help="Read a copied Molab Pair prompt on stdin and save its credential",
    )
    imported.add_argument("--state-dir", type=Path, default=default_state_dir())
    imported.add_argument(
        "--ask-token",
        action="store_true",
        help="Prompt privately for the token if the editor shows a separate Copy token button",
    )
    args = parser.parse_args()
    try:
        if args.command == "login":
            from .login import login

            login(args.state_dir, args.executable)
            return
        if args.command == "import-pair":
            from .lifecycle import parse_pair_prompt

            if sys.stdin.isatty():
                print(
                    "Paste the Pair prompt, then send EOF (Ctrl-D on Linux/macOS).",
                    file=sys.stderr,
                )
            prompt = sys.stdin.read(65537)
            if len(prompt) > 65536:
                raise ValueError("The pasted Pair prompt is too large.")
            token = getpass.getpass("Molab Pair token: ") if args.ask_token else None
            print(
                save_connection(args.state_dir, parse_pair_prompt(prompt, token))[
                    "connection_file"
                ]
            )
            return
        if args.command == "owner":
            server = build_server(
                state_dir=args.state_dir,
                workspace=args.workspace,
                headless=args.headless,
                shared_browser=os.name == "posix",
            )
        else:
            server = build_server(
                state_dir=default_state_dir(),
                agent_file=args.connection,
                workspace=args.workspace,
            )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"marimo-mcp: {exc}\n")
    server.run(transport="stdio")
