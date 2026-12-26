import contextlib
import io
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from marimo_mcp import gpu
from marimo_mcp.pair import PairCredentialError


@pytest.fixture
def kernel(monkeypatch):
    async def execute(code, session_id):
        assert session_id == "active"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(code, {})  # noqa: S102 - exercise the server's own fixed kernel probe
        return {"success": True, "stdout": output.getvalue()}

    monkeypatch.setattr(shutil, "which", lambda name: "/bin/nvidia-smi")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    return SimpleNamespace(execute=execute)


async def test_stats_reports_vram_and_distinguishes_missing_utilization(
    kernel, monkeypatch
):
    def run(command, **kwargs):
        assert command == [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        assert kwargs["timeout"] == 10
        return SimpleNamespace(
            returncode=0,
            stdout="0, NVIDIA RTX PRO 6000 Blackwell, 97887, 255, 97632, 17\n"
            "1, Test GPU, 20480, 0, 20480, [N/A]\n",
        )

    monkeypatch.setattr(subprocess, "run", run)
    result = await gpu.gpu_stats(kernel, "active")
    assert result["status"] == "available"
    assert result["devices"][0] == {
        "index": 0,
        "name": "NVIDIA RTX PRO 6000 Blackwell",
        "memory_total_mib": 97887,
        "memory_used_mib": 255,
        "memory_free_mib": 97632,
        "utilization_percent": 17,
    }
    assert result["devices"][1]["utilization_percent"] is None
    assert result["pytorch"] is None
    assert "torch" not in sys.modules


@pytest.mark.parametrize("initialized", [True, False])
async def test_allocator_counters_independent_of_driver_index_and_probe(
    kernel, monkeypatch, initialized
):
    calls = []

    def memory_stats(device):
        calls.append(device)
        return {"num_ooms": 2, "num_alloc_retries": 5}

    cuda = SimpleNamespace(
        is_initialized=lambda: initialized,
        device_count=lambda: 1,
        memory_stats=memory_stats,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    result = await gpu.gpu_stats(kernel, "active")
    assert result["status"] == "unverified"
    if initialized:
        assert result["pytorch"] == [
            {"device": 0, "num_ooms": 2, "num_alloc_retries": 5}
        ]
        assert calls == [0]
    else:
        assert result["pytorch"] is None
        assert calls == []


async def test_gpu_status_keeps_original_output_and_stats_rejects_malformed_rows(
    kernel, monkeypatch
):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout="Test GPU, 4096 MiB\n"),
    )
    assert await gpu.gpu_status(kernel, "active") == {
        "status": "available",
        "devices": ["Test GPU, 4096 MiB"],
    }
    assert (await gpu.gpu_stats(kernel, "active"))["status"] == "unverified"


async def test_stats_reports_expired_pair():
    async def execute(code, session_id):
        raise PairCredentialError("Expired")

    result = await gpu.gpu_stats(SimpleNamespace(execute=execute))
    assert result["status"] == "unverified"
    assert result["next_tool"] == "molab_pair_agent"
