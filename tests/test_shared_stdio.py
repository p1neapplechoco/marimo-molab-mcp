"""Independent MCP clients can use the same dedicated browser profile."""

import asyncio
import os
import shutil
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from playwright.async_api import async_playwright

from marimo_mcp.connections import save_connection

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Unix socket broker")


@asynccontextmanager
async def client(state, name, *, connection=None, env=None):
    workspace = state.parent / name
    workspace.mkdir()
    args = (
        ["agent", "--connection", connection]
        if connection
        else ["owner", "--state-dir", str(state), "--headless"]
    )
    command = StdioServerParameters(
        command=sys.executable,
        args=["-m", "marimo_mcp", *args, "--workspace", str(workspace)],
        env={"XDG_DATA_HOME": str(state.parent), **(env or {})},
    )
    async with (
        stdio_client(command) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        yield session


async def test_pair_only_clients_never_start_a_browser(tmp_path):
    state = tmp_path / "marimo-mcp"
    grant = save_connection(
        state, {"url": "https://testing.sb.molab.run", "token": "fixture-credential"}
    )
    async with client(state, "owner") as owner:
        saved = await owner.call_tool("list_connections")
        assert not saved.isError
        assert (
            saved.structuredContent["connections"][0]["connection_id"]
            == grant["connection_id"]
        )
        assert "fixture-credential" not in str(saved)
        async with client(state, "agent", connection=grant["connection_file"]) as agent:
            assert "molab_tabs" not in {
                t.name for t in (await agent.list_tools()).tools
            }
            assert not (state / "ipc").exists()
            assert not (state / "browser").exists()


@pytest.fixture
def short_state():
    # Keep even deeply nested test runs within the Unix socket path limit.
    with TemporaryDirectory(dir="/tmp") as home:
        yield Path(home) / "marimo-mcp"


async def test_two_stdio_owners_open_one_profile_concurrently(short_state):
    # Listing tabs opens the real browser without navigating to Molab.
    env = {}
    if shutil.which("google-chrome-stable") or shutil.which("google-chrome"):
        env["MARIMO_MCP_BROWSER_CHANNEL"] = "chrome"
    else:
        async with async_playwright() as driver:
            if not Path(driver.chromium.executable_path).exists():
                pytest.skip("Install Chromium to test the shared browser.")
        if "PLAYWRIGHT_BROWSERS_PATH" in os.environ:
            env["PLAYWRIGHT_BROWSERS_PATH"] = os.environ["PLAYWRIGHT_BROWSERS_PATH"]

    async def check_tabs(session):
        result = await session.call_tool("molab_tabs")
        assert not result.isError, result.content
        assert result.structuredContent == {"result": []}

    state = short_state
    ipc = state / "ipc"
    async with asyncio.timeout(45), client(state, "first", env=env) as first:
        async with client(state, "second", env=env) as second:
            await asyncio.gather(check_tabs(first), check_tabs(second))
            assert (state / "browser").is_dir()
            assert ipc.stat().st_mode & 0o777 == 0o700
            (socket,) = [path for path in ipc.iterdir() if path.is_socket()]
            inode = socket.stat().st_ino
            invalid = await second.call_tool("molab_close_tab", {"tab_id": "unknown"})
            assert invalid.isError
        await check_tabs(first)
        assert socket.stat().st_ino == inode
    async with asyncio.timeout(10):
        while socket.exists():
            await asyncio.sleep(0.05)
