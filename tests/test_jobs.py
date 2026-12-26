"""Exercise the actual job supervisor, substituting a local Pair scratchpad."""

import asyncio
import contextlib
import io
import sys
import tempfile

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from marimo_mcp import jobs
from marimo_mcp.pair import PairError


class Scratchpad:
    def client(self, connection_id):
        assert connection_id == "owner"
        return self

    async def execute(self, code, session_id=None):
        assert session_id == "kernel"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(code, {})  # noqa: S102 - execute generated scratchpad code locally
        return {"success": True, "stdout": output.getvalue(), "session_id": "kernel"}


@pytest.fixture(autouse=True)
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def make_tools():
    server = FastMCP("test")
    jobs.register_jobs(server, Scratchpad())

    async def call(tool, **arguments):
        _, result = await server.call_tool(
            tool, dict(arguments, connection_id="owner", session_id="kernel")
        )
        return result

    return call


async def poll(call, job_id, statuses, **options):
    async with asyncio.timeout(10):
        while True:
            result = await call("get_job_status", job_id=job_id, **options)
            if result["status"] in statuses:
                return result
            assert result["status"] in ("starting", "running", "interrupting"), result
            await asyncio.sleep(0.05)


async def test_reconnect_logs_and_idempotent_retry(tmp_path):
    code = """import sys
with open("runs", "a") as f:
    f.write("x")
print("ĥ" * 9000 + "finished")
print("progress 100%", file=sys.stderr)
"""
    started = await make_tools()("run_async", code=code, job_id="run-123")
    assert started["job_id"] == "run-123" and started["session_id"] == "kernel"
    assert started["status"] in ("starting", "running", "succeeded")
    retry = await make_tools()("run_async", code=code, job_id="run-123")
    assert retry["job_id"] == "run-123"
    call = make_tools()
    result = await poll(call, "run-123", {"succeeded"}, tail_bytes=64)
    assert result["exit_code"] == 0 and result["truncated"]
    assert result["stdout"].endswith("finished\n")
    assert result["stderr"] == "progress 100%\n"
    assert result["finished_at"] >= result["started_at"]
    assert result["stdout_path"] != result["stderr_path"]
    assert (tmp_path / "runs").read_text() == "x"
    assert (await call("run_async", code="print(2)", job_id="run-123"))[
        "status"
    ] == "conflict"
    assert (await call("interrupt_execution", job_id="run-123"))[
        "status"
    ] == "succeeded"


async def test_interrupt_is_scoped_to_the_exact_live_job():
    call = make_tools()
    result = await call(
        "run_async",
        code="import time\nprint('training')\ntime.sleep(8)",
    )
    job_id = result["job_id"]
    assert (await call("interrupt_execution", job_id="another"))[
        "status"
    ] == "not_found"
    async with asyncio.timeout(5):
        while True:
            live = await call("get_job_status", job_id=job_id)
            if "training" in live.get("stdout", ""):
                break
            await asyncio.sleep(0.05)
    assert live["status"] == "running"
    for _ in range(2):
        stopped = await call("interrupt_execution", job_id=job_id)
        assert stopped["status"] in ("interrupting", "interrupted")
    result = await poll(call, job_id, {"interrupted"})
    assert result["exit_code"] != 0


async def test_failed_jobs_return_logs_and_exit_code():
    call = make_tools()
    result = await call("run_async", code="raise RuntimeError('batch failed')")
    final = await poll(call, result["job_id"], {"failed"})
    assert "RuntimeError: batch failed" in final["stderr"] and final["exit_code"] == 1
    quiet = await call("get_job_status", job_id=result["job_id"], tail_bytes=0)
    assert quiet["stderr"] == "" and quiet["truncated"]


@pytest.mark.parametrize("job_id", ["../a", "a/b", "", "-1", "x" * 65])
async def test_bad_ids_rejected_before_remote_execution(job_id):
    with pytest.raises(ToolError, match="job_id"):
        await make_tools()("interrupt_execution", job_id=job_id)


@pytest.mark.parametrize("error", [PairError("Lost response"), TimeoutError()])
async def test_launch_timeout_leaves_recoverable_id(error, tmp_path):
    class LostResponse(Scratchpad):
        async def execute(self, code, session_id=None):
            await super().execute(code, session_id)
            raise error

    code = f"print({sys.executable!r})"
    result = await jobs.start_job(LostResponse(), code, "kernel")
    assert result["status"] == "unverified"
    final = await poll(make_tools(), result["job_id"], {"succeeded"})
    assert final["stdout"].strip() == sys.executable


async def test_foreground_interrupt_uses_selected_session_outside_kernel_lock():
    import httpx

    from marimo_mcp.jobs import interrupt_kernel
    from marimo_mcp.pair import PairClient

    requests = []

    def handle(request):
        if request.url.path.endswith("/api/sessions"):
            return httpx.Response(
                200,
                json={
                    "c": {
                        "path": None,
                        "filename": None,
                        "session_id": "s",
                        "notebook_id": "nb-target",
                    }
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                text='<marimo-server-token data-token="test-skew"></marimo-server-token>',
            )
        assert request.headers["Marimo-Server-Token"] == "test-skew"
        assert request.headers["Idempotency-Key"]
        requests.append(request.url.path)
        return httpx.Response(200, json={})

    client = PairClient(
        "https://demo.sb.molab.run/path",
        "fake",
        notebook="nb-target",
        transport=httpx.MockTransport(handle),
    )
    async with client._lock:
        with pytest.raises(ValueError):
            await interrupt_kernel(client, "other")
        result = await asyncio.wait_for(interrupt_kernel(client, "s"), timeout=2)
    assert result["status"] == "interrupt_requested"
    assert requests == ["/path/api/marimo/v1/notebooks/nb-target/runtime/interrupt"]
    await client.aclose()
