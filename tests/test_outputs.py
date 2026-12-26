import ast
import base64
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from mcp.server.fastmcp import FastMCP

from marimo_mcp import outputs
from marimo_mcp.pair import PairClient, PairError


@pytest.mark.parametrize("payload", [b"abcd", b"ab"])
async def test_scratchpad_materializes_virtual_media_before_expiry(tmp_path, payload):
    def respond(request):
        assert request.url.path == "/pod/@file/4-figure.png"
        assert request.headers["Authorization"] == "Bearer secret"
        return httpx.Response(200, content=payload)

    client = PairClient(
        "https://demo.sb.molab.run/pod",
        "secret",
        transport=httpx.MockTransport(respond),
    )
    try:
        result = await outputs._save_rendered_output(
            client, tmp_path, "text/html", '<img src="./@file/4-figure.png" />'
        )
        if len(payload) == 4:
            assert result["mimetype"] == "image/png"
            assert Path(result["local_path"]).read_bytes() == payload
            assert result["sha256"] == hashlib.sha256(payload).hexdigest()
        else:
            assert "error" in result and not list(tmp_path.iterdir())
    finally:
        await client.aclose()


def output(mimetype, data, channel="output"):
    return SimpleNamespace(mimetype=mimetype, data=data, channel=channel)


@pytest.fixture
def kernel(monkeypatch, tmp_path):
    cell = SimpleNamespace(id="cell1", output=None, console_outputs=[], status="idle")
    state = SimpleNamespace(cell=cell, calls=[], downloads=[], files={})

    @contextlib.asynccontextmanager
    async def context():
        yield SimpleNamespace(cells={cell.id: cell})

    cm = SimpleNamespace(get_context=context)
    monkeypatch.setitem(sys.modules, "marimo", SimpleNamespace(_code_mode=cm))
    monkeypatch.setitem(sys.modules, "marimo._code_mode", cm)
    monkeypatch.setitem(
        sys.modules,
        "marimo._runtime.context",
        SimpleNamespace(
            get_context=lambda: SimpleNamespace(
                virtual_file_registry=SimpleNamespace(has=state.files.__contains__)
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "marimo._runtime.virtual_file.virtual_file",
        SimpleNamespace(
            read_virtual_file_chunked=lambda name, size: [state.files[name][:size]]
        ),
    )

    async def execute(code, session_id=None):
        state.calls.append(session_id)
        # Execute the actual staged scratchpad source, including top-level await.
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            task = eval(
                compile(code, "<pair>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT),
                {},
            )
            if task is not None:
                await task
        return {"stdout": stdout.getvalue(), "success": True, "session_id": "pinned"}

    async def download(client, workspace, remote_path, local_path, session_id=None):
        assert session_id == "pinned"
        assert workspace == tmp_path
        remote = Path(remote_path)
        state.downloads.append(remote)
        data = remote.read_bytes()
        local = (workspace / local_path).resolve()
        assert local.is_relative_to(workspace)
        local.write_bytes(data)
        return {
            "status": "completed",
            "remote_path": str(remote),
            "local_path": str(local),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    monkeypatch.setattr(outputs, "download", download)
    server = FastMCP("outputs")
    state.client = SimpleNamespace(execute=execute)
    connections = SimpleNamespace(
        client=lambda _: state.client, state_dir=tmp_path / "state", agent_file=None
    )
    outputs.register_outputs(server, connections, tmp_path)

    async def get(**args):
        _, result = await server.call_tool(
            "get_cell_output", {"cell_id": cell.id, **args}
        )
        return result

    state.get = get
    return state


async def test_mimebundle_and_console_media_are_downloaded_without_payload(kernel):
    png = b"\x89PNG" + b"x" * 100_000
    data = "data:image/png;base64," + base64.b64encode(png).decode()
    kernel.cell.output = output(
        "application/vnd.marimo+mimebundle",
        json.dumps({"image/png": data, "__metadata__": {}}),
    )
    kernel.cell.console_outputs = [
        output("text/html", '<video src="./@file/4-200-abc.mp4"></video>', "media")
    ]
    kernel.files["200-abc.mp4"] = b"film"
    result = await kernel.get()
    assert result["status"] == "completed"
    assert {
        Path(a["local_path"]).suffix: Path(a["local_path"]).read_bytes()
        for a in result["artifacts"]
    } == {".png": png, ".mp4": b"film"}
    assert "base64" not in json.dumps(result)
    assert all(not path.parent.exists() for path in kernel.downloads)
    assert kernel.calls == [None, "pinned"]


async def test_marimo_table_reports_only_rendered_rows_and_chart_spec(kernel):
    kernel.cell.output = output(
        "text/html",
        """
        <marimo-table data-data='&quot;[&#123;&#92;&quot;a&#92;&quot;:1&#125;]&quot;'
            data-total-rows='30'></marimo-table>
        <marimo-plotly data-figure='{&quot;data&quot;:[]}'></marimo-plotly>""",
    )
    result = await kernel.get(session_id="pinned")
    table, chart = result["artifacts"]
    assert table["kind"] == "table" and table["rows"] == 1 and table["total_rows"] == 30
    assert json.loads(Path(table["local_path"]).read_text()) == [{"a": 1}]
    assert chart["kind"] == "chart"
    assert json.loads(Path(chart["local_path"]).read_text()) == {"data": []}


@pytest.mark.parametrize(
    ("mime", "data", "suffix", "kind"),
    [
        ("application/vnd.vegalite.v6+json", {"mark": "line"}, ".json", "chart"),
        ("text/html", "<table><tr><td>1</td></tr></table>", ".html", "table"),
        ("text/csv", "a,b\n3,4", ".csv", "table"),
        ("image/svg+xml", "<svg/>", ".svg", "image"),
        ("text/html", '<img src="data:image/png;base64,eHl6">', ".png", "image"),
    ],
)
async def test_export_formats(kernel, mime, data, suffix, kind):
    kernel.cell.output = output(mime, data)
    result = await kernel.get()
    (artifact,) = result["artifacts"]
    assert artifact["kind"] == kind
    assert Path(artifact["local_path"]).suffix == suffix
    assert Path(artifact["local_path"]).stat().st_size


async def test_no_output_and_no_password_data(kernel):
    kernel.cell.console_outputs = [output("text/password", "secret", "stdin")]
    assert (await kernel.get())["status"] == "empty"
    assert not kernel.downloads


async def test_vega_chart_keeps_data_after_virtual_file_expires(kernel):
    kernel.files["200-abc.json"] = b'[{"x":1}]'
    kernel.cell.output = output(
        "application/vnd.vegalite.v6+json",
        {
            "mark": "line",
            "data": {"url": "./@file/9-200-abc.json", "format": {"type": "json"}},
        },
    )
    (artifact,) = (await kernel.get())["artifacts"]
    saved = json.loads(Path(artifact["local_path"]).read_text())
    assert saved["data"]["url"].startswith("data:application/json;base64,")
    assert base64.b64decode(saved["data"]["url"].split(",")[-1]) == b'[{"x":1}]'


async def test_cleanup_error_preserves_download_receipt(kernel):
    kernel.cell.output = output("text/plain", "hello")
    execute = kernel.client.execute

    async def interrupted(code, session_id=None):
        result = await execute(code, session_id)
        if session_id:
            raise PairError("Connection lost")
        return result

    kernel.client.execute = interrupted
    result = await kernel.get()
    assert result["status"] == "completed" and result["cleanup"] == "unverified"
    assert Path(result["artifacts"][0]["local_path"]).read_text() == "hello"


async def test_outside_workspace_fails_before_staging(kernel, tmp_path):
    with pytest.raises(PairError, match="workspace"):
        await outputs.get_cell_output(kernel.client, tmp_path, kernel.cell.id, "..")
    assert not kernel.calls


async def test_download_failure_still_removes_temp_files(kernel, tmp_path, monkeypatch):
    kernel.cell.output = output("text/plain", "hello")
    staged = []

    async def fail(client, workspace, remote_path, local_path, session_id=None):
        staged.append(Path(remote_path))
        raise PairError("interrupted")

    monkeypatch.setattr(outputs, "download", fail)
    with pytest.raises(PairError, match="interrupted"):
        await outputs.get_cell_output(kernel.client, tmp_path, kernel.cell.id)
    assert len(staged) == 1 and not staged[0].parent.exists()
