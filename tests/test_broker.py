"""Access to the shared owner UI must stay local and private."""

import os

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from marimo_mcp.connections import Connections
from marimo_mcp.files import check_public_path
from marimo_mcp.server import build_server

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Local Unix socket")


@pytest.mark.parametrize("symlink", [True, False])
async def test_unsafe_ipc_directory_rejected_before_launch(tmp_path, symlink):
    ipc = tmp_path / "ipc"
    if symlink:
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        ipc.symlink_to(target)
    else:
        ipc.mkdir()
        ipc.chmod(0o755)
    owner = build_server(state_dir=tmp_path, shared_browser=True, headless=True)
    async with owner._mcp_server.lifespan(owner._mcp_server):
        with pytest.raises(ToolError, match="private"):
            await owner.call_tool("molab_tabs", {})
    assert not (tmp_path / "browser").exists()
    assert not list(ipc.iterdir())


def test_data_transfers_cannot_write_to_browser_ipc(tmp_path):
    with pytest.raises(ValueError, match="private"):
        check_public_path(Connections(tmp_path, None), tmp_path / "ipc" / "ui.sock")


async def test_shared_browser_uses_same_owner_schema(tmp_path):
    async def schema(shared):
        server = build_server(state_dir=tmp_path, shared_browser=shared)
        return {
            t.name: (t.inputSchema, t.outputSchema) for t in await server.list_tools()
        }

    assert await schema(True) == await schema(False)
    assert not (tmp_path / "ipc").exists()


async def test_cancelling_call_preserves_tab_session_and_drains_late_response(tmp_path):
    import asyncio
    import json
    from tempfile import TemporaryDirectory

    from marimo_mcp.broker import _READY, BrowserClient, _ipc_dir

    sessions = 0
    received = asyncio.Event()
    resume = asyncio.Event()
    finished = asyncio.Event()

    async def ui(reader, writer):
        nonlocal sessions
        sessions += 1
        try:
            writer.write(_READY)
            # Read one connection's handshake then simulate a slow UI action.
            await reader.readline()
            action = json.loads(await reader.readline())
            received.set()
            await resume.wait()
            writer.write(json.dumps({"result": action["name"]}).encode() + b"\n")
            await writer.drain()
            if request := await reader.readline():
                writer.write(
                    json.dumps({"result": json.loads(request)["name"]}).encode() + b"\n"
                )
                await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            finished.set()

    with TemporaryDirectory(dir="/tmp") as state:
        from pathlib import Path

        path = Path(state)
        server = await asyncio.start_unix_server(ui, _ipc_dir(path) / "ui.sock")
        client = BrowserClient(path, tmp_path, True)
        async with server, asyncio.timeout(5):
            try:
                task = asyncio.create_task(client.call("molab_action", {}))
                await received.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                resume.set()
                assert await client.call("molab_tabs", {}) == "molab_tabs"
                await finished.wait()
                assert sessions == 1
            finally:
                await client.close()
