"""A saved grant must never resume work in a replacement Python process."""

import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from marimo_mcp.connections import Connections, read_connection, save_connection
from marimo_mcp.pair import PairClient, PairSessionError

GRANT = {
    "url": "https://test.sb.molab.run/pod",
    "token": "private-fixture-token",
    "notebook": "nb-host",
}


@pytest.fixture
def kernel(monkeypatch):
    state = {"session": "stable", "notebook": "nb-host", "requests": []}
    monkeypatch.setattr(sys, "_marimo_mcp_kernel_id", "1" * 32, raising=False)

    async def sessions(self):
        return {
            state["session"]: {
                "session_id": state["session"],
                "notebook_id": state["notebook"],
            }
        }

    async def run(self, session_id, header, code):
        assert session_id == state["session"]
        assert header == "Marimo-Stable-Session-Id"
        output = io.StringIO()
        if "help(cm)" not in code:
            with redirect_stdout(output):
                exec(code, {})  # noqa: S102 - exercise the actual scratchpad probe
        state["requests"].append(code)
        return {"success": True, "stdout": output.getvalue(), "truncated": False}

    monkeypatch.setattr(PairClient, "sessions", sessions)
    monkeypatch.setattr(PairClient, "_run", run)
    return state


async def test_first_execute_persists_pin_and_owner_index(tmp_path, kernel):
    saved = save_connection(tmp_path, GRANT, molab_id="nb_dashboard")
    key = saved["connection_id"]
    assert read_connection(Path(saved["connection_file"])) == GRANT
    owner = Connections(tmp_path, None)
    assert not owner.list_saved()["connections"][0]["bound"]
    del sys._marimo_mcp_kernel_id
    await owner.client(key).execute("print('run')")
    await owner.close()
    restarted = Connections(tmp_path, None)
    [item] = restarted.list_saved()["connections"]
    assert item["connection_id"] == key and item["notebook"] == "nb_dashboard"
    assert item["bound"] and item["session_id"] == "stable"
    assert GRANT["url"] not in json.dumps(item) and GRANT["token"] not in json.dumps(
        item
    )
    result = await restarted.client(key).reconnect()
    assert (
        result["status"] == "reconnected" and result["runtime_id"] == item["runtime_id"]
    )
    assert result["session_id"] == "stable" and result["notebook_id"] == "nb-host"
    await restarted.close()


async def test_changed_kernel_blocks_reconnect_and_execution_until_fresh_pair(
    tmp_path, kernel
):
    key = save_connection(tmp_path, GRANT)["connection_id"]
    owner = Connections(tmp_path, None)
    original = await owner.client(key).reconnect()
    assert original["status"] == "bound"
    await owner.close()
    sys._marimo_mcp_kernel_id = "2" * 32
    restarted = Connections(tmp_path, None)
    with pytest.raises(PairSessionError, match="kernel"):
        await restarted.client(key).execute("print('never')")
    with pytest.raises(PairSessionError, match="kernel"):
        await restarted.client(key).reconnect()
    assert "print('never')" not in kernel["requests"]
    fresh = save_connection(tmp_path, GRANT)["connection_id"]
    assert (await restarted.client(fresh).reconnect())["runtime_id"] != original[
        "runtime_id"
    ]
    await restarted.close()


async def test_legacy_agent_keeps_pin_in_private_state_and_pins_session(
    tmp_path, kernel
):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"url": GRANT["url"], "token": GRANT["token"]}))
    path.chmod(0o400)
    data = path.read_bytes()
    state = tmp_path / "agent"
    agent = Connections(state, path)
    assert (await agent.client(None).reconnect("stable"))["status"] == "bound"
    await agent.close()
    agent = Connections(state, path)
    kernel["session"] = "another-session"
    kernel["notebook"] = "another-notebook"
    with pytest.raises(PairSessionError):
        await agent.client(None).execute("print('wrong')")
    assert "print('wrong')" not in kernel["requests"]
    assert path.read_bytes() == data
    assert GRANT["token"] not in "".join(
        item.read_text() for item in state.rglob("*.json")
    )
    await agent.close()


async def test_concurrent_clients_never_replace_first_binding(tmp_path, kernel):
    key = save_connection(tmp_path, GRANT)["connection_id"]
    first, second = Connections(tmp_path, None), Connections(tmp_path, None)
    a, b = first.client(key), second.client(key)
    await a.reconnect()
    sys._marimo_mcp_kernel_id = "3" * 32
    with pytest.raises(PairSessionError):
        await b.reconnect()
    await first.close()
    await second.close()


def test_index_ignores_invalid_files_and_accepts_legacy_grants(tmp_path):
    owner = Connections(tmp_path, None)
    assert owner.list_saved() == {"connections": []}
    directory = tmp_path / "connections"
    directory.mkdir(mode=0o700)
    path = directory / ("a" * 32 + ".json")
    path.write_text(json.dumps(GRANT))
    path.chmod(0o600)
    junk = directory / ("b" * 32 + ".json")
    junk.write_text("invalid JSON")
    junk.chmod(0o600)
    if os.name == "posix":
        (directory / ("c" * 32 + ".json")).symlink_to(path)
    [entry] = owner.list_saved()["connections"]
    assert entry["connection_id"] == "a" * 32 and entry["notebook"] is None
