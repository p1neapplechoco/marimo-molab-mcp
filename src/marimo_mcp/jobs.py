"""Detached Python jobs, supervised and tracked on the paired Molab runtime."""

import base64
import inspect
import json
import re
from typing import Any
from urllib.parse import quote
from uuid import uuid4

import httpx
from mcp.server.fastmcp import FastMCP

from .connections import Connections
from .files import _editor_headers
from .pair import PairClient, PairError, _check_status


# These two self-contained functions run remotely using only Python's stdlib.
def _supervise():
    import json
    import os
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    directory = Path(sys.argv[1])
    info = {"started_at": time.time(), "status": "running", "exit_code": None}

    def publish():
        temp = directory / "status.tmp"
        temp.write_text(json.dumps(info))
        temp.replace(directory / "status.json")

    # -c preserves imports relative to the notebook working directory. Pop the
    # path so training scripts using argparse receive no extra arguments.
    runner = "import runpy, sys; runpy.run_path(sys.argv.pop(), run_name='__main__')"
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", runner, str(directory / "job.py")],
        start_new_session=True,
    )
    info["pid"] = child.pid
    publish()
    interrupted = False
    while child.poll() is None:
        if not interrupted and (directory / "interrupt").exists():
            # Only this supervisor signals its own unreaped process group.
            # A stale status file or reused PID can never select another job.
            try:
                os.killpg(child.pid, signal.SIGINT)
                interrupted = True
            except ProcessLookupError:
                pass
        try:
            child.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            continue
    outcome = "succeeded" if child.returncode == 0 else "failed"
    info.update(
        status="interrupted" if interrupted else outcome,
        exit_code=child.returncode,
        finished_at=time.time(),
    )
    publish()


def _runtime_job(job_id, action, code, tail_bytes, supervisor):
    import base64
    import fcntl
    import json
    import os
    import subprocess
    import sys
    import tempfile
    import threading
    from pathlib import Path

    # A fresh MCP process can find jobs on the same kernel. Different kernels
    # on a shared host have separate namespaces, even for identical job IDs.
    namespace = vars(sys).setdefault("_marimo_mcp_job_scope", os.urandom(12).hex())
    directory = Path(tempfile.gettempdir()) / f"marimo-mcp-{namespace}-{job_id}"
    script = directory / "job.py"
    lease = directory / "running"
    stop = directory / "interrupt"
    state = directory / "status.json"
    if action == "start":
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            with (
                lease.open("xb") as lock,
                (directory / "stdout").open("xb") as out,
                (directory / "stderr").open("xb") as err,
            ):
                # Inherit this lock for the supervisor's lifetime. Its release
                # exposes a crash even if no final status could be written.
                fcntl.flock(lock, fcntl.LOCK_EX)
                temp = directory / "source.tmp"
                temp.write_bytes(code.encode())
                temp.replace(script)
                process = subprocess.Popen(
                    [sys.executable, "-I", "-c", supervisor, str(directory)],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                    pass_fds=(lock.fileno(),),
                )
                threading.Thread(target=process.wait, daemon=True).start()
    if not directory.exists():
        return {"status": "not_found"}
    if directory.is_symlink() or directory.stat().st_uid != os.getuid():
        raise ValueError("Unexpected job directory.")
    if action == "start" and script.exists() and script.read_bytes() != code.encode():
        return {"status": "conflict", "detail": "job_id already belongs to other code."}
    if not lease.exists():
        return {"status": "starting"}
    with lease.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            active = False
        except BlockingIOError:
            active = True
        report = (
            json.loads(state.read_text()) if state.exists() else {"status": "starting"}
        )
        if report["status"] in ("starting", "running"):
            if not active:
                report["status"] = "lost"
            else:
                if action == "interrupt":
                    stop.touch()
                if stop.exists():
                    report["status"] = "interrupting"
    report["truncated"] = False
    for name in ("stdout", "stderr"):
        path = directory / name
        report[name + "_path"] = str(path)
        if path.exists():
            with path.open("rb") as stream:
                size = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, size - tail_bytes))
                report[name + "_bytes"] = size
                report["truncated"] |= size > tail_bytes
                report[name] = base64.b64encode(stream.read(tail_bytes)).decode()
    return report


async def _request(
    client: PairClient,
    action: str,
    job_id: str,
    session_id: str | None,
    *,
    code: str | None = None,
    tail_bytes: int = 8192,
) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", job_id):
        raise PairError(
            "Use a job_id of 1–64 letters, digits, hyphens or underscores, starting with a letter or digit."
        )
    if not 0 <= tail_bytes <= 16384:
        raise PairError("tail_bytes must be between 0 and 16384 per stream.")
    supervisor = inspect.getsource(_supervise) + "\n_supervise()" if code else None
    arguments = (job_id, action, code, tail_bytes, supervisor)
    source = (
        inspect.getsource(_runtime_job)
        + f"\nimport json\nprint(json.dumps(_runtime_job{arguments!r}))"
    )
    # Isolate imports and helpers from live notebook globals.
    detail = "The kernel did not confirm the job operation."
    try:
        # An early SSE disconnect can interrupt the active marimo command,
        # even when this request is still waiting for the scratchpad lock.
        result = await client.execute(f"exec({source!r}, {{}})", session_id=session_id)
        if result["success"] and not result.get("truncated"):
            report = json.loads(result["stdout"])
            if isinstance(report, dict) and isinstance(report.get("status"), str):
                for stream in ("stdout", "stderr"):
                    if stream in report:
                        report[stream] = base64.b64decode(
                            report[stream], validate=True
                        ).decode("utf-8", "replace")
                return {**report, "job_id": job_id, "session_id": result["session_id"]}
    except PairError as exc:
        detail = str(exc)
    except (TimeoutError, ValueError, KeyError, TypeError):
        pass
    return {
        "status": "unverified",
        "job_id": job_id,
        "session_id": session_id,
        "detail": f"{detail} Check get_job_status on the same kernel before retrying with the same job_id.",
    }


async def start_job(
    client: PairClient,
    code: str,
    session_id: str | None = None,
    job_id: str | None = None,
) -> dict:
    if not code.strip():
        raise PairError("Supply Python code for the job.")
    return await _request(
        client,
        "start",
        uuid4().hex if job_id is None else job_id,
        session_id,
        code=code,
    )


async def interrupt_kernel(client: PairClient, session_id: str) -> dict:
    """Use the editor control path, which stays available while Python is busy."""
    selected, metadata = await client.select_session(session_id)
    notebook = metadata.get("notebook_id")
    if not notebook or notebook in (".", ".."):
        raise PairError("The runtime does not expose a host notebook ID for interrupt.")
    path = f"/api/marimo/v1/notebooks/{quote(notebook, safe='')}/runtime/interrupt"
    try:
        headers = await _editor_headers(client)
        headers["Idempotency-Key"] = uuid4().hex
        response = await client._http.post(client.url + path, headers=headers)
        _check_status(response)
    except httpx.HTTPError:
        raise PairError(
            "Could not confirm the interrupt. Check the running notebook."
        ) from None
    return {"status": "interrupt_requested", "session_id": selected}


def register_jobs(server: FastMCP, connections: Connections) -> None:
    @server.tool()
    async def run_async(
        code: str,
        job_id: str | None = None,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Launch a Python script on this runtime, separate from notebook globals.

        Supply a unique job_id up front for safe retries after a timeout. Repeating
        the same code and ID on the same kernel returns the existing job.
        """
        return await start_job(
            connections.client(connection_id), code, session_id, job_id
        )

    @server.tool()
    async def get_job_status(
        job_id: str,
        tail_bytes: int = 8192,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Poll a run_async job on its kernel, with 0–16384 trailing bytes per log."""
        return await _request(
            connections.client(connection_id),
            "status",
            job_id,
            session_id,
            tail_bytes=tail_bytes,
        )

    @server.tool()
    async def interrupt_execution(
        job_id: str | None = None,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Request SIGINT for one run_async job. Poll get_job_status to confirm exit.

        To interrupt current foreground execution instead, omit job_id and specify the
        exact session_id from notebook_sessions. This affects the whole live kernel.
        """
        if job_id is None:
            if not session_id:
                raise PairError("Specify a job_id or the active foreground session_id.")
            return await interrupt_kernel(connections.client(connection_id), session_id)
        return await _request(
            connections.client(connection_id), "interrupt", job_id, session_id
        )
