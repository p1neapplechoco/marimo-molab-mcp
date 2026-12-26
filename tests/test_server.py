"""The owner-to-agent handoff and recovery paths through the MCP entry points."""

import asyncio
import base64
import json
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from marimo_mcp import lifecycle
from marimo_mcp.browser import Browser
from marimo_mcp.connections import Connections, read_connection, save_connection
from marimo_mcp.pair import PairClient, PairError
from marimo_mcp.server import build_server

GRANT = {
    "url": "https://testing.sb.molab.run",
    "token": "fixture-credential",
    "session": "session-one",
}


def test_package_cli_and_registry_versions_agree(capsys, monkeypatch):
    from marimo_mcp.cli import main

    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / "server.json").read_text())
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    (package,) = registry["packages"]
    assert package["identifier"] == project["name"]
    assert (
        package["version"]
        == registry["version"]
        == project["version"]
        == version(project["name"])
    )
    monkeypatch.setattr(sys, "argv", ["marimo-mcp", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"marimo-mcp {project['version']}"


async def test_parallel_execute_code_keeps_each_notebook_and_artifact_separate(
    tmp_path, monkeypatch
):
    from functools import partial

    from marimo_mcp import connections

    barrier = asyncio.Barrier(2)

    async def runtime(request):
        server = request.url.host.split(".")[0]
        assert request.headers["authorization"] == "Bearer token-" + server
        if request.method == "GET":
            return httpx.Response(
                200, json={server: {"filename": "test.py", "path": "/test.py"}}
            )
        assert request.headers["Marimo-Session-Id"] == server
        code = json.loads(request.content)["code"]
        output = None
        stdout = "a" * 32
        if code.startswith("run "):
            assert code == "run " + server
            await barrier.wait()
            stdout = "ok " + server
            data = base64.b64encode(server.encode() * 30000).decode()
            output = {"data": "data:image/png;base64," + data, "mimetype": "image/png"}
        events = [
            ("stdout", {"data": stdout}),
            ("stderr", {"data": "msg " + server}),
            ("done", {"success": True, "output": output}),
        ]
        return httpx.Response(
            200,
            text="".join(
                f"event: {event}\ndata: {json.dumps(payload)}\n\n"
                for event, payload in events
            ),
        )

    monkeypatch.setattr(
        connections,
        "PairClient",
        partial(PairClient, transport=httpx.MockTransport(runtime)),
    )
    server = build_server(state_dir=tmp_path / "state", workspace=tmp_path)

    async def execute(name):
        key = save_connection(
            tmp_path / "state",
            {"url": f"https://{name}.sb.molab.run", "token": "token-" + name},
        )["connection_id"]
        _, report = await server.call_tool(
            "execute_code",
            {"code": "run " + name, "connection_id": key, "local_dir": "results"},
        )
        assert report["stdout"] == "ok " + name and report["stderr"] == "msg " + name
        assert not report["truncated"] and "base64" not in str(report)
        artifact = Path(report["output"]["local_path"])
        assert artifact.parent == tmp_path / "results"
        assert artifact.read_bytes() == name.encode() * 30000

    async with server._mcp_server.lifespan(server._mcp_server), asyncio.timeout(5):
        await asyncio.gather(execute("first"), execute("second"))


def test_connection_handoff_is_private(tmp_path):
    receipt = save_connection(tmp_path, GRANT)
    path = Path(receipt["connection_file"])
    assert GRANT["token"] not in json.dumps(receipt)
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert read_connection(path) == GRANT
    path.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        read_connection(path)


def test_agent_is_bound_to_its_grant(tmp_path):
    receipt = save_connection(tmp_path, GRANT)
    agent = Connections(tmp_path, Path(receipt["connection_file"]))
    with pytest.raises(ValueError, match="already selected"):
        agent.client(receipt["connection_id"])
    with pytest.raises(ValueError):
        Connections(tmp_path, None).client("../../credential")


async def test_stdio_server_modes(tmp_path):
    receipt = save_connection(tmp_path, GRANT)
    for args, is_owner in (
        (["owner", "--state-dir", str(tmp_path)], True),
        (["agent", "--connection", receipt["connection_file"]], False),
    ):
        command = StdioServerParameters(
            command=sys.executable, args=["-m", "marimo_mcp", *args]
        )
        async with (
            stdio_client(command) as (reader, writer),
            ClientSession(reader, writer) as session,
        ):
            info = await session.initialize()
            assert info.serverInfo.version == version("marimo-molab-mcp")
            tools = {t.name for t in (await session.list_tools()).tools}
            assert "notebook_execute" in tools
            assert {
                "upload_file",
                "download_file",
                "execute_code",
                "run_async",
                "get_job_status",
                "create_cell",
                "update_cell",
                "run_cell",
                "get_cell_output",
                "read_file",
                "list_files",
                "get_gpu_stats",
                "interrupt_execution",
                "reconnect_kernel",
                "huggingface_sync",
            } <= tools
            for name in (
                "create_notebook",
                "list_notebooks",
                "configure_compute",
                "shutdown_runtime",
                "list_connections",
            ):
                assert (name in tools) == is_owner
            assert {
                "notebook_agents",
                "notebook_send_message",
                "notebook_inbox",
            } <= tools
            assert ("molab_init_notebook" in tools) == is_owner
            assert ("molab_action" in tools) == is_owner
            assert ("molab_terminate_notebook" in tools) == is_owner
            assert ("molab_list_notebooks" in tools) == is_owner
            assert ("molab_browse_notebooks" in tools) == is_owner
            assert ("molab_star_notebook" in tools) == is_owner
            assert ("molab_notebook_visibility" in tools) == is_owner
            invalid = await session.call_tool(
                "notebook_sessions", {"connection_id": "../invalid"}
            )
            assert invalid.isError
            assert GRANT["token"] not in str(invalid)


@pytest.fixture
def editor(monkeypatch):
    page = SimpleNamespace(url="https://molab.marimo.io/notebooks")
    calls = []

    async def get_page(browser, tab_id):
        assert tab_id == "tab"
        return page

    async def create(browser, working):
        calls.append("create")
        working.url = "https://molab.marimo.io/notebooks/nb_test"
        return working

    async def gpu(browser, working):
        calls.append("gpu")
        return {"gpu": "requested", "model": "fixture model"}

    async def pair(browser, working):
        calls.append("pair")
        return GRANT

    monkeypatch.setattr(Browser, "page", get_page)
    monkeypatch.setattr(Browser, "tab_id", lambda browser, working: "tab")
    monkeypatch.setattr(lifecycle, "create_notebook", create)
    monkeypatch.setattr(lifecycle, "ensure_gpu", gpu)
    monkeypatch.setattr(lifecycle, "issue_pair_token", pair)
    return calls


@pytest.mark.parametrize("probe_success", [True, False])
async def test_init_handoff_and_kernel_verification(
    tmp_path, editor, monkeypatch, probe_success
):
    async def probe(client, code, session_id=None):
        editor.append("verify")
        if not probe_success:
            raise PairError("Kernel is restarting.")
        return {
            "success": True,
            "stdout": 'MARIMO_MCP_GPU {"status":"available","devices":["test GPU"]}\n',
        }

    monkeypatch.setattr(PairClient, "execute", probe)
    server = build_server(state_dir=tmp_path)
    _, obj = await server.call_tool("molab_init_notebook", {"tab_id": "tab"})
    assert editor == ["create", "gpu", "pair", "verify"]
    assert obj["status"] == ("completed" if probe_success else "gpu_unverified")
    assert GRANT["token"] not in str(obj)
    assert read_connection(Path(obj["connection_file"])) == GRANT
    if not probe_success:
        assert obj["next_tool"] == "notebook_gpu_status"


async def test_gpu_failure_preserves_notebook(tmp_path, editor, monkeypatch):
    async def denied(browser, page):
        raise lifecycle.LifecycleError("gpu_unavailable", "No capacity.")

    monkeypatch.setattr(lifecycle, "ensure_gpu", denied)
    server = build_server(state_dir=tmp_path)
    _, obj = await server.call_tool("molab_init_notebook", {"tab_id": "tab"})
    assert obj["status"] == "incomplete" and obj["tab_id"] == "tab"
    assert obj["code"] == "gpu_unavailable"
    assert editor == ["create"]
    assert not (tmp_path / "connections").exists()


async def test_cpu_without_pairing(tmp_path, editor):
    server = build_server(state_dir=tmp_path)
    _, obj = await server.call_tool(
        "molab_init_notebook", {"tab_id": "tab", "gpu": False, "pair": False}
    )
    assert obj["notebook_url"].endswith("/nb_test")
    assert obj["status"] == "completed" and editor == ["create"]


async def test_experiment_tools_use_existing_init_and_compute(
    tmp_path, editor, monkeypatch
):
    async def compute(browser, page, gpu, cpu, ram_gb):
        assert (gpu, cpu, ram_gb) == (True, 4, 32)
        return {"status": "requested"}

    monkeypatch.setattr(lifecycle, "configure_compute", compute)
    server = build_server(state_dir=tmp_path)
    _, result = await server.call_tool(
        "create_notebook", {"tab_id": "tab", "gpu": False}
    )
    assert editor == ["create", "pair"]
    _, saved = await server.call_tool("list_connections", {})
    assert saved["connections"][0]["connection_id"] == result["connection_id"]
    assert saved["connections"][0]["notebook"] == "nb_test"
    assert GRANT["token"] not in str(saved)
    _, changed = await server.call_tool(
        "configure_compute", {"tab_id": "tab", "gpu": True, "cpu": 4, "ram_gb": 32}
    )
    assert changed["status"] == "requested"


async def test_expired_pair_after_restart_preserves_receipt(
    tmp_path, editor, monkeypatch
):
    from marimo_mcp.pair import PairCredentialError

    async def expired(*args, **kwargs):
        raise PairCredentialError("Molab rejected the Pair credential.")

    monkeypatch.setattr(PairClient, "execute", expired)
    _, result = await build_server(state_dir=tmp_path).call_tool(
        "molab_init_notebook", {"tab_id": "tab"}
    )
    assert result["status"] == "gpu_unverified"
    assert result["next_tool"] == "molab_pair_agent"
    assert result["tab_id"] == "tab" and Path(result["connection_file"]).is_file()


async def test_gpu_probe_ignores_unrelated_output(tmp_path, editor, monkeypatch):
    async def malformed(*args, **kwargs):
        return {
            "success": True,
            "stdout": "MARIMO_MCP_GPU {broken}\nMARIMO_MCP_GPU []\n",
        }

    monkeypatch.setattr(PairClient, "execute", malformed)
    _, result = await build_server(state_dir=tmp_path).call_tool(
        "molab_init_notebook", {"tab_id": "tab"}
    )
    assert result["status"] == "gpu_unverified"
    assert Path(result["connection_file"]).is_file()


async def test_issued_pair_without_local_storage_is_resumable(tmp_path, editor):
    (tmp_path / "connections").write_text("existing file")
    _, result = await build_server(state_dir=tmp_path).call_tool(
        "molab_init_notebook", {"tab_id": "tab"}
    )
    assert (
        result["code"] == "pair_save_failed"
        and result["next_tool"] == "molab_pair_agent"
    )
    assert result["notebook_url"].endswith("/nb_test")
    assert GRANT["token"] not in str(result)


@pytest.fixture
def existing_workspace(monkeypatch):
    from marimo_mcp import existing, terminate

    dashboard = "https://molab.marimo.io/notebooks"
    pages = {
        "home": SimpleNamespace(url=dashboard),
        "open": SimpleNamespace(url=dashboard + "/nb_open"),
    }
    calls = []

    async def tabs(browser):
        return [{"tab_id": key, "url": page.url} for key, page in pages.items()]

    async def get_page(browser, tab_id):
        return pages[tab_id]

    async def new_tab(browser, url=None):
        calls.append(("open", url))
        pages["new"] = SimpleNamespace(url=url or dashboard)
        return "new"

    async def resume(browser, page, expected_id):
        calls.append(("start", expected_id))
        return page

    async def shutdown(browser, page, expected_id):
        calls.append(("shutdown", page.url, expected_id))
        return {"status": "terminated"}

    monkeypatch.setattr(Browser, "tabs", tabs)
    monkeypatch.setattr(Browser, "new_tab", new_tab)
    monkeypatch.setattr(Browser, "page", get_page)
    monkeypatch.setattr(
        Browser, "tab_id", lambda b, p: next(k for k, v in pages.items() if v is p)
    )
    monkeypatch.setattr(existing, "start_existing", resume)
    monkeypatch.setattr(terminate, "terminate_notebook", shutdown)
    return calls


async def test_init_existing_by_id_or_open_tab(tmp_path, existing_workspace):
    server = build_server(state_dir=tmp_path)
    for target in (
        {"notebook": "nb_open"},
        {"tab_id": "open"},
        {"notebook": "https://molab.marimo.io/notebooks/nb_fresh"},
    ):
        _, result = await server.call_tool(
            "molab_init_notebook", {**target, "gpu": False, "pair": False}
        )
        assert result["status"] == "completed"
    assert existing_workspace == [
        ("start", "nb_open"),
        ("start", "nb_open"),
        ("open", "https://molab.marimo.io/notebooks/nb_fresh"),
        ("start", "nb_fresh"),
    ]


async def test_stop_by_id_uses_dashboard_without_launching_editor(
    tmp_path, existing_workspace
):
    server = build_server(state_dir=tmp_path)
    _, result = await server.call_tool(
        "molab_terminate_notebook", {"notebook": "nb_closed"}
    )
    assert result["status"] == "terminated"
    assert existing_workspace == [
        ("shutdown", "https://molab.marimo.io/notebooks", "nb_closed")
    ]


async def test_stop_explicit_tab_targets_exact_notebook(tmp_path, existing_workspace):
    server = build_server(state_dir=tmp_path)
    _, result = await server.call_tool("molab_terminate_notebook", {"tab_id": "open"})
    assert result["notebook_url"].endswith("/nb_open")
    assert existing_workspace == [("shutdown", result["notebook_url"], "nb_open")]


@pytest.mark.parametrize("tool", ["molab_init_notebook", "molab_terminate_notebook"])
async def test_conflicting_targets_do_not_act(tmp_path, existing_workspace, tool):
    from mcp.server.fastmcp.exceptions import ToolError

    server = build_server(state_dir=tmp_path)
    with pytest.raises(ToolError, match="requested notebook"):
        await server.call_tool(tool, {"notebook": "nb_other", "tab_id": "open"})
    assert existing_workspace == []


async def test_stop_without_target_never_opens_browser(tmp_path, existing_workspace):
    from mcp.server.fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match="Specify the notebook"):
        await build_server(state_dir=tmp_path).call_tool("molab_terminate_notebook", {})
    assert existing_workspace == []


async def test_discover_and_star_use_the_chosen_dashboard(
    tmp_path, existing_workspace, monkeypatch
):
    from marimo_mcp import discovery, stars, visibility

    async def browse(browser, page, section, query, collection, limit, offset):
        assert page.url.endswith("/notebooks")
        assert (section, query, collection, limit, offset) == (
            "courses",
            "wave",
            "Physics",
            10,
            2,
        )
        return {"notebooks": [{"notebook_url": page.url + "/nb_test"}]}

    async def star(page, notebook, starred):
        assert notebook == page.url + "/nb_test"
        return {"starred": starred}

    async def settings(page, notebook, visibility):
        assert notebook == "nb_test" and visibility is None
        return {"status": "current", "visibility": "unlisted"}

    monkeypatch.setattr(discovery, "browse_notebooks", browse)
    monkeypatch.setattr(stars, "set_star", star)
    monkeypatch.setattr(visibility, "notebook_visibility", settings)
    server = build_server(state_dir=tmp_path)
    _, result = await server.call_tool(
        "molab_browse_notebooks",
        {
            "section": "courses",
            "query": "wave",
            "collection": "Physics",
            "limit": 10,
            "offset": 2,
        },
    )
    _, saved = await server.call_tool(
        "molab_star_notebook",
        {
            "tab_id": result["tab_id"],
            "notebook": result["notebooks"][0]["notebook_url"],
            "starred": True,
        },
    )
    assert saved == {"tab_id": "home", "starred": True}
    _, current = await server.call_tool(
        "molab_notebook_visibility", {"notebook": "nb_test"}
    )
    assert current == {"tab_id": "home", "status": "current", "visibility": "unlisted"}
    assert existing_workspace == []


async def test_list_workspace_then_start_returned_notebook(
    tmp_path, existing_workspace, monkeypatch
):
    from marimo_mcp import catalog

    async def inventory(browser, page, query=None):
        assert page.url == "https://molab.marimo.io/notebooks"
        assert query == "experiment"
        return {
            "complete": True,
            "notebooks": [
                {
                    "id": "nb_open",
                    "title": "Experiment",
                    "notebook_url": "https://molab.marimo.io/notebooks/nb_open",
                }
            ],
        }

    monkeypatch.setattr(catalog, "list_notebooks", inventory)
    server = build_server(state_dir=tmp_path)
    _, result = await server.call_tool("molab_list_notebooks", {"query": "experiment"})
    assert result["tab_id"] == "home" and result["complete"] and not existing_workspace
    _, opened = await server.call_tool(
        "molab_init_notebook",
        {"notebook": result["notebooks"][0]["id"], "gpu": False, "pair": False},
    )
    assert opened["status"] == "completed" and existing_workspace == [
        ("start", "nb_open")
    ]
