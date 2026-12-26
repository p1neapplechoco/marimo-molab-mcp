import asyncio
import hashlib
import io
import json
import re
from contextlib import redirect_stdout
from email.parser import BytesParser
from email.policy import default
from pathlib import Path

import httpx
import pytest

from marimo_mcp import files
from marimo_mcp.pair import PairClient, PairError


@pytest.fixture
async def transfer(tmp_path):
    local = tmp_path / "local"
    local.mkdir()
    remote = tmp_path / "pod"
    remote.mkdir()
    state = {"parts": [], "ranges": []}

    def handler(request):
        assert request.headers["Authorization"] == "Bearer fake"
        if request.url.path == "/pod/":
            return httpx.Response(
                200,
                text='<marimo-server-token data-token="skew" hidden></marimo-server-token>',
            )
        if request.url.path == "/pod/api/sessions":
            return httpx.Response(
                200,
                json={
                    "active": {
                        "path": "demo.py",
                        "filename": "demo.py",
                        "session_id": "s",
                    }
                },
            )
        if request.url.path == "/pod/api/kernel/execute":
            assert request.headers["Marimo-Stable-Session-Id"] == "s"
            code = json.loads(request.content)["code"]
            out = io.StringIO()
            if "help(cm)" not in code:
                with redirect_stdout(out):
                    exec(code, {})  # noqa: S102 - run generated snippets against a temporary fixture.
            payload = json.dumps({"data": out.getvalue()})
            return httpx.Response(
                200,
                text=f'event: stdout\ndata: {payload}\n\nevent: done\ndata: {{"success":true}}\n\n',
            )
        if request.url.path == "/pod/api/files/create":
            assert request.headers["Marimo-Server-Token"] == "skew"
            raw = (
                b"Content-Type: "
                + request.headers["content-type"].encode()
                + b"\r\n\r\n"
                + request.content
            )
            message = BytesParser(policy=default).parsebytes(raw)
            fields = {
                p.get_param("name", header="content-disposition"): p.get_payload(
                    decode=True
                )
                for p in message.iter_parts()
            }
            path = Path(fields["path"].decode()) / fields["name"].decode()
            assert path.is_relative_to(remote)
            state["parts"].append(len(fields["file"]))
            if state.get("stop") and len(state["parts"]) == 2:
                raise httpx.ReadTimeout("lost link")
            path.write_bytes(fields["file"])
            return httpx.Response(
                200, json={"success": True, "info": {"path": str(path)}}
            )
        assert request.url.path == "/pod/api/files/download"
        data = Path(request.url.params["path"]).read_bytes()
        if state.get("corrupt"):
            data = b"!" * len(data)
        offset = int(
            re.match(r"bytes=(\d+)-", request.headers.get("Range", "bytes=0-"))[1]
        )
        state["ranges"].append(offset)
        if offset:
            return httpx.Response(
                206,
                content=data[offset:],
                headers={
                    "Content-Range": f"bytes {offset}-{len(data) - 1}/{len(data)}"
                },
            )
        return httpx.Response(200, content=data)

    client = PairClient(
        "https://demo.sb.molab.run/pod",
        "fake",
        session="s",
        transport=httpx.MockTransport(handler),
    )
    try:
        yield client, local, remote, state
    finally:
        await client.aclose()


async def test_binary_transfer_resume_integrity_and_no_overwrite(transfer):
    client, local, remote, state = transfer
    data = bytes(range(256)) * 10000
    digest = hashlib.sha256(data).hexdigest()
    (local / "input.bin").write_bytes(data)
    destination = str(remote / "nested" / "a ' checkpoint.bin")
    state["stop"] = True
    with pytest.raises(PairError):
        await files.upload(client, local, "input.bin", destination, chunk_size=1024**2)
    assert not Path(destination).exists()
    state["stop"] = False
    saved = await files.upload(
        client, local, "input.bin", destination, chunk_size=1024**2
    )
    assert saved["resumed_from"] == 1024**2 and max(state["parts"]) <= 1024**2
    assert saved["sha256"] == digest and Path(destination).read_bytes() == data
    result = await files.download(client, local, destination, "out/model.bin")
    assert result["sha256"] == digest and result["size"] == len(data)
    assert Path(result["local_path"]).read_bytes() == data
    assert len(str(result)) < 1500
    with pytest.raises((ValueError, FileExistsError)):
        await files.download(client, local, destination, "out/model.bin")
    state["corrupt"] = True
    with pytest.raises(PairError, match="checksum"):
        await files.download(
            client, local, destination, "out/model.bin", overwrite=True
        )
    assert (local / "out/model.bin").read_bytes() == data


async def test_transfer_paths_empty_files_and_conflicts(transfer):
    client, local, remote, _state = transfer
    (local / "empty").touch()
    path = str(remote / "empty")
    assert (await files.upload(client, local, "empty", path))["size"] == 0
    assert (await files.download(client, local, path, "z"))["size"] == 0
    assert (local / "z").read_bytes() == b""
    (local / "empty").write_text("replacement")
    with pytest.raises(PairError, match="exist"):
        await files.upload(client, local, "empty", path)
    assert not Path(path).read_bytes()
    await files.upload(client, local, "empty", path, overwrite=True)
    assert Path(path).read_text() == "replacement"
    (local / "link").symlink_to(remote, target_is_directory=True)
    for name in ("../pod/empty", "link/empty", path):
        with pytest.raises(ValueError, match="workspace"):
            await files.upload(client, local, name, path)
        with pytest.raises(ValueError, match="workspace"):
            await files.download(client, local, path, name, overwrite=True)


async def test_concurrent_downloads_do_not_overwrite(transfer):
    client, local, remote, _state = transfer
    path = remote / "file"
    path.write_bytes(b"abc")
    results = await asyncio.gather(
        *(files.download(client, local, str(path), "dest") for _ in range(2)),
        return_exceptions=True,
    )
    assert sum(isinstance(result, dict) for result in results) == 1
    assert (local / "dest").read_bytes() == b"abc"


async def test_download_resume_and_read_logs(transfer):
    client, local, remote, state = transfer
    data = "checkpoint saved\n训练完成\n".encode()
    path = remote / "training.log"
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (local / f".logs.txt.{digest}.molab-part").write_bytes(data[:6])
    result = await files.download(client, local, str(path), "logs.txt")
    assert result["resumed_from"] == 6 and state["ranges"] == [6]
    assert (local / "logs.txt").read_bytes() == data
    report = await files._remote(client, None, "read", str(path), offset=-13, limit=13)
    assert report["text"] == "训练完成\n"
    listing = await files._remote(client, None, "list", str(remote), offset=0, limit=1)
    assert listing["entries"] == [
        {"name": path.name, "size": len(data), "directory": False}
    ]


async def test_wrong_checksum_never_sends_bytes(transfer):
    client, local, remote, state = transfer
    (local / "sample").write_bytes(b"input")
    with pytest.raises(PairError, match="checksum"):
        await files.upload(
            client, local, "sample", str(remote / "copy"), sha256="0" * 64
        )
    assert not state["parts"]
