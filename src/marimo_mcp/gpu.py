"""Report what the live kernel can actually see after a GPU restart."""

import asyncio
import csv
import json

from .pair import PairClient, PairCredentialError, PairError, PairSessionError

_GPU_PROBE = """\
import json as _json
import shutil as _shutil
import subprocess as _subprocess

if _shutil.which("nvidia-smi") is None:
    _report = {"status": "unverified", "detail": "nvidia-smi is missing in this runtime."}
else:
    try:
        _probe = _subprocess.run(
            ["nvidia-smi", *_smi_args],
            capture_output=True, text=True, timeout=10, check=False,
        )
        _devices = [row for row in _probe.stdout.splitlines() if row.strip()]
        if _probe.returncode != 0:
            _report = {"status": "unverified", "detail": "nvidia-smi could not query the driver."}
        elif _devices and _devices != ["No devices were found"]:
            _report = {"status": "available", "devices": _devices}
        else:
            _report = {"status": "unavailable", "detail": "The driver reports zero GPUs."}
    except (OSError, _subprocess.TimeoutExpired):
        _report = {"status": "unverified", "detail": "The driver query did not complete."}
"""

_TORCH_PROBE = """\
import sys as _sys

_report["pytorch"] = None
_torch = _sys.modules.get("torch")
try:
    if _torch is not None and _torch.cuda.is_initialized():
        _counters = []
        for _device in range(_torch.cuda.device_count()):
            _stats = _torch.cuda.memory_stats(_device)
            _counters.append({
                "device": _device,
                "num_ooms": _stats.get("num_ooms"),
                "num_alloc_retries": _stats.get("num_alloc_retries"),
            })
        _report["pytorch"] = _counters
except (AttributeError, RuntimeError, ValueError):
    pass
"""

_STATS_FIELDS = "index,name,memory.total,memory.used,memory.free,utilization.gpu"


def _device_stats(line: str) -> dict:
    index, name, total, used, free, utilization = next(
        csv.reader([line], skipinitialspace=True)
    )

    def metric(value: str) -> int | None:
        return int(value) if value.isdecimal() else None

    return {
        "index": int(index),
        "name": name,
        "memory_total_mib": metric(total),
        "memory_used_mib": metric(used),
        "memory_free_mib": metric(free),
        "utilization_percent": metric(utilization),
    }


async def gpu_status(client: PairClient, session_id: str | None) -> dict:
    return await _probe(client, session_id, detailed=False)


async def gpu_stats(client: PairClient, session_id: str | None = None) -> dict:
    """Read NVML-backed counters and existing PyTorch allocator history without loading torch."""
    return await _probe(client, session_id, detailed=True)


async def _probe(client: PairClient, session_id: str | None, *, detailed: bool) -> dict:
    fields = _STATS_FIELDS if detailed else "name,memory.total"
    units = ",nounits" if detailed else ""
    args = [f"--query-gpu={fields}", f"--format=csv,noheader{units}"]
    code = f"_smi_args = {args!r}\n" + _GPU_PROBE
    if detailed:
        code += _TORCH_PROBE
    code += 'print("MARIMO_MCP_GPU " + _json.dumps(_report))\n'
    try:
        async with asyncio.timeout(30):
            result = await client.execute(code, session_id=session_id)
    except TimeoutError:
        return {
            "status": "unverified",
            "detail": "The kernel did not answer in 30 seconds. Retry after startup.",
        }
    except (PairCredentialError, PairSessionError) as exc:
        return {
            "status": "unverified",
            "detail": str(exc),
            "next_tool": "molab_pair_agent",
        }
    except PairError as exc:
        return {"status": "unverified", "detail": str(exc)}
    if result.get("success"):
        for line in reversed(result["stdout"].splitlines()):
            if not line.startswith("MARIMO_MCP_GPU "):
                continue
            try:
                report = json.loads(line.removeprefix("MARIMO_MCP_GPU "))
            except ValueError:
                continue
            if not isinstance(report, dict):
                continue
            counters = {"pytorch": report.get("pytorch")} if detailed else {}
            if report.get("status") in ("unverified", "unavailable") and isinstance(
                report.get("detail"), str
            ):
                return {
                    "status": report["status"],
                    "detail": report["detail"],
                    **counters,
                }
            devices = report.get("devices")
            if (
                report.get("status") == "available"
                and isinstance(devices, list)
                and devices
                and all(isinstance(item, str) and item.strip() for item in devices)
            ):
                if detailed:
                    try:
                        devices = [_device_stats(row) for row in devices]
                    except (ValueError, csv.Error):
                        return {
                            "status": "unverified",
                            "detail": "Unexpected GPU metrics from nvidia-smi.",
                            **counters,
                        }
                return {"status": "available", "devices": devices, **counters}
    return {
        "status": "unverified",
        "detail": "The active kernel did not return the driver query result.",
    }
