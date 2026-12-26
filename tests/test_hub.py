import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from marimo_mcp import hub


@pytest.fixture
def sync(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "test-runtime-secret")
    connection = object()
    calls = []

    def record(operation):
        def execute(**arguments):
            calls.append((operation, arguments))
            if operation.startswith("upload"):
                return SimpleNamespace(oid="commit-abc")
            relative = arguments.get("filename", "runs/example/logs.json")
            downloaded = Path(arguments["local_dir"]) / relative
            downloaded.parent.mkdir(parents=True, exist_ok=True)
            downloaded.write_text("downloaded")
            return str(downloaded)

        return execute

    api = SimpleNamespace(
        upload_file=record("upload_file"), upload_folder=record("upload_folder")
    )
    module = SimpleNamespace(
        HfApi=lambda: api,
        hf_hub_download=record("download_file"),
        snapshot_download=record("download_folder"),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)

    async def launch(client, code, session_id, job_id):
        assert client is connection
        assert "test-runtime-secret" not in code
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(code, {})  # noqa: S102 - exercise the generated job with a fake SDK
        return {
            "status": "succeeded",
            "session_id": session_id,
            "job_id": job_id,
            "stdout": output.getvalue(),
        }

    monkeypatch.setattr(hub, "start_job", launch)
    server = FastMCP("test")
    hub.register_hub(
        server,
        SimpleNamespace(client=lambda key: connection if key == "local" else None),
    )

    async def call(**overrides):
        params = {
            "direction": "upload",
            "repo_type": "model",
            "repo_id": "alice/experiment",
            "remote_path": "output",
            "path_in_repo": "runs/example",
            "revision": "exp-v1",
            "connection_id": "local",
            "session_id": "kernel",
            "job_id": "sync-1",
        }
        _, result = await server.call_tool("huggingface_sync", params | overrides)
        assert result["job_id"] == "sync-1" and result["session_id"] == "kernel"
        assert "test-runtime-secret" not in json.dumps(result)
        return result

    return call, calls


@pytest.mark.parametrize("kind", ["file", "folder"])
async def test_upload_sync_targets_explicit_repo_and_revision(sync, kind):
    call, calls = sync
    if kind == "file":
        Path("output").write_text("weights")
    else:
        Path("output").mkdir()
        Path("output/log").write_text("metrics")
    result = await call(kind=kind)
    assert "commit-abc" in result["stdout"]
    ((operation, options),) = calls
    assert operation == "upload_" + kind
    assert options["repo_type"] == "model" and options["repo_id"] == "alice/experiment"
    assert options["path_in_repo"] == "runs/example" and options["revision"] == "exp-v1"
    assert "token" not in options
    path_key = "path_or_fileobj" if kind == "file" else "folder_path"
    assert Path(options[path_key]).resolve() == Path("output").resolve()


@pytest.mark.parametrize("kind", ["file", "folder"])
async def test_download_dataset_scopes_to_requested_path(sync, kind):
    call, calls = sync
    await call(direction="download", repo_type="dataset", kind=kind)
    ((operation, options),) = calls
    assert operation == "download_" + kind
    assert options["repo_type"] == "dataset" and options["revision"] == "exp-v1"
    if kind == "file":
        assert options["filename"] == "runs/example"
    else:
        assert options["allow_patterns"] == ["runs/example/*"]
    assert Path("output/runs/example").exists()


@pytest.mark.parametrize(
    "extra",
    [
        {"repo_id": "https://example.org/untrusted"},
        {"repo_id": ""},
        {"repo_id": "foo/../abc"},
        {"path_in_repo": "."},
        {"path_in_repo": "a/../other"},
        {"path_in_repo": "/"},
        {"path_in_repo": "*", "kind": "folder"},
        {"remote_path": ""},
    ],
)
async def test_rejects_missing_or_ambiguous_sync_targets_before_running(sync, extra):
    call, calls = sync
    with pytest.raises(ToolError):
        await call(**extra)
    assert not calls
