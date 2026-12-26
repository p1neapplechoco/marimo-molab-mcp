"""One signed-in Chromium per state directory, one UI session per owner.

Only owner UI calls travel over the local socket. Pair calls (including large
transfers and running jobs) stay in the stdio process that received them.
"""

import asyncio
import base64
import fcntl
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
from contextlib import suppress
from functools import wraps
from pathlib import Path

from mcp.server.fastmcp import Image
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.tools import ToolManager
from pydantic_core import to_json

from .browser import Browser
from .connections import Connections

_LIMIT = 32 * 1024 * 1024  # includes base64-encoded UI screenshots
_SOCKET = "ui.sock"
_READY = b"molab-ui-1\n"


def _ipc_dir(state: Path) -> Path:
    directory = state / "ipc"
    # Unix socket paths can be limited to 104 bytes, e.g. on macOS.
    if len(os.fsencode(directory / _SOCKET)) >= 104:
        key = hashlib.sha256(os.fsencode(state.resolve())).hexdigest()[:24]
        directory = Path("/tmp") / f"marimo-mcp-{os.getuid()}-{key}"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("Use a private MCP IPC directory owned by you (chmod 700).")
    return directory


def _try_start(directory: Path, state: Path, headless: bool):
    # Pass the locked file description to the child. Only the current
    # lock holder can retire a stale socket or start Chromium.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None

        process = subprocess.Popen(
            [
                sys.executable,
                "-P",
                "-m",
                "marimo_mcp.broker",
                str(state),
                str(int(headless)),
                str(fd),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(fd,),
            start_new_session=True,
        )
        # The child can outlive its first client.
        threading.Thread(target=process.wait, daemon=True).start()
        return process
    finally:
        os.close(fd)


async def _connect(state: Path, headless: bool):
    directory = _ipc_dir(state)
    socket = directory / _SOCKET
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 15
    process = None
    while loop.time() < deadline:
        try:
            reader, writer = await asyncio.open_unix_connection(socket, limit=_LIMIT)
        except (FileNotFoundError, ConnectionRefusedError):
            pass
        else:
            # An idle worker may be shutting down. Retry only *before* sending
            # a command, when we can be certain no UI action has occurred.
            try:
                ready = await asyncio.wait_for(reader.readline(), timeout=5)
            except ConnectionError:
                ready = b""
            except BaseException:
                writer.close()
                raise
            if ready == _READY:
                return reader, writer
            writer.close()
            if ready:
                raise RuntimeError("Use the same Molab MCP version for all owners.")
        if process is not None and process.poll() not in (None, 0):
            raise RuntimeError("Could not start the shared Molab browser service.")
        if process is None or process.poll() is not None:
            process = await asyncio.to_thread(_try_start, directory, state, headless)
        await asyncio.sleep(0.05)
    raise RuntimeError(
        "Timed out waiting for the Molab browser. Finish any manual login and retry."
    )


class BrowserClient:
    """Lazy, ordered, non-replaying link between one MCP and its browser tabs."""

    def __init__(self, state: Path, workspace: Path, headless: bool):
        self.state = state
        self.workspace = workspace
        self.headless = headless
        self.lock = asyncio.Lock()
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.pending = False

    def forward(self, fn):
        @wraps(fn)
        async def invoke(**arguments):
            return await self.call(fn.__name__, arguments)

        return invoke

    async def call(self, name: str, arguments: dict):
        request = to_json({"name": name, "arguments": arguments}) + b"\n"
        if len(request) > _LIMIT:
            raise ValueError("Browser input is too large. Use upload_file for data.")
        async with self.lock:
            if self.reader is None or self.reader.at_eof():
                await self.close()
                self.reader, self.writer = await _connect(self.state, self.headless)
                self.writer.write(to_json({"workspace": str(self.workspace)}) + b"\n")
            try:
                # Cancellation stops waiting for a response. Keep the same
                # socket (and tabs) and discard that response on the next call.
                if self.pending and not await self.reader.readline():
                    raise ConnectionError
                self.writer.write(request)
                self.pending = True
                await self.writer.drain()
                response = json.loads(await self.reader.readline())
                self.pending = False
            except (OSError, ValueError):
                await self.close()
                raise RuntimeError(
                    "Lost the Molab browser session. Inspect the notebook before "
                    "retrying. The previous action may have completed."
                ) from None
        if "error" in response:
            raise RuntimeError(response["error"])
        if "png" in response:
            return Image(data=base64.b64decode(response["png"]), format="png")
        return response["result"]

    async def close(self):
        writer, self.writer, self.reader = self.writer, None, None
        self.pending = False
        if writer is not None:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()


async def _serve_client(root: Browser, state: Path, reader, writer):
    from .owner import register_owner

    hello = json.loads(await asyncio.wait_for(reader.readline(), timeout=10))
    workspace = Path(hello["workspace"])
    if not workspace.is_absolute():
        return
    browser = root.session(workspace)
    connections = Connections(state, None)
    try:
        tools = ToolManager()
        register_owner(tools, browser, connections, state)
        while line := await reader.readline():
            request = json.loads(line)
            try:
                result = await tools.call_tool(request["name"], request["arguments"])
                if isinstance(result, Image):
                    response = {"png": result.to_image_content().data}
                else:
                    response = {"result": result}
            except ToolError as exc:
                # FastMCP adds the tool name again at the stdio boundary.
                response = {"error": str(exc.__cause__ or exc)}
            data = to_json(response)
            if len(data) >= _LIMIT:
                data = to_json({"error": "The browser result is too large."})
            writer.write(data + b"\n")
            await writer.drain()
    finally:
        try:
            await connections.close()
        finally:
            await browser.close()


async def _serve(state: Path, headless: bool, fd: int):
    directory = _ipc_dir(state)
    if not os.path.samestat(os.fstat(fd), directory.stat()):
        raise ValueError("Invalid browser service lock.")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    address = directory / _SOCKET
    if address.is_socket():
        address.unlink()
    root = Browser(profile_dir=state / "browser", headless=headless)
    loop = asyncio.get_running_loop()
    idle = asyncio.Event()
    timer = loop.call_later(15, idle.set)
    clients = 0

    async def handle(reader, writer):
        nonlocal timer, clients
        if idle.is_set():
            writer.close()
            return
        timer.cancel()
        clients += 1
        try:
            writer.write(_READY)
            await _serve_client(root, state, reader, writer)
        except (TimeoutError, ConnectionError, json.JSONDecodeError):
            pass
        finally:
            writer.close()
            clients -= 1
            if not clients:
                timer = loop.call_later(1, idle.set)

    server = await asyncio.start_unix_server(handle, address, limit=_LIMIT)
    try:
        async with server:
            try:
                await idle.wait()
            finally:
                # Keep the lock and socket until Chromium finishes writing the profile.
                idle.set()
                timer.cancel()
                await root.close()
    finally:
        address.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(_serve(Path(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3])))
