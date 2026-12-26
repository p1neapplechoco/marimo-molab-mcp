"""Bounded binary transfers through marimo's authenticated File Explorer API."""

import asyncio
import hashlib
import inspect
import json
import os
import re
import stat
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from mcp.server.fastmcp import FastMCP

from .connections import Connections
from .pair import PairClient, PairError, _check_status

_CHUNK = 8 * 1024**2


def _kernel_file(action, path, options):
    """Runs inside the selected notebook. Only metadata crosses the scratchpad."""
    import hashlib
    import os
    import shutil
    from pathlib import Path

    def digest(source):
        with source.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    target = Path(path).expanduser().absolute()
    if action == "list":
        entries = sorted(target.iterdir(), key=lambda item: item.name)
        start, end = options["offset"], options["offset"] + options["limit"]
        return {
            "path": str(target),
            "entries": [
                {
                    "name": item.name,
                    "directory": item.is_dir(),
                    "size": item.lstat().st_size,
                }
                for item in entries[start:end]
            ],
            "next_offset": end if len(entries) > end else None,
        }
    if action in ("read", "stat"):
        if not target.is_file():
            return {"error": "Expected a regular file in the notebook."}
        size = target.stat().st_size
        if action == "stat":
            return {"remote_path": str(target), "size": size, "sha256": digest(target)}
        with target.open("rb") as stream:
            offset = options["offset"]
            stream.seek(max(0, size + offset) if offset < 0 else offset)
            data = stream.read(options["limit"])
            if b"\0" in data:
                return {"error": "Use download_file for binary data."}
            return {
                "path": str(target),
                "size": size,
                "text": data.decode("utf-8", "replace"),
                "next_offset": stream.tell() if stream.tell() < size else None,
            }

    expected = options["sha256"]
    if target.is_symlink() or (target.exists() and not target.is_file()):
        return {"error": "Upload destination must be a regular file."}
    if action == "begin" and target.exists() and not options["overwrite"]:
        if target.stat().st_size == options["size"] and digest(target) == expected:
            return {"remote_path": str(target), "complete": True}
        return {
            "error": "Remote file already exists. Pass overwrite=true to replace it."
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f".{target.name}.{expected}.molab-part")
    if part.is_symlink():
        return {"error": "Invalid temporary upload file."}
    if action == "begin":
        part.touch(exist_ok=True, mode=0o600)
        return {
            "remote_path": str(target),
            "offset": part.stat().st_size,
            "prefix": digest(part),
            "directory": str(target.parent),
        }
    if action == "append":
        import fcntl

        chunk = target.parent / options["block"]
        try:
            if (
                chunk.stat().st_size != options["length"]
                or digest(chunk) != options["checksum"]
            ):
                return {"error": "Uploaded chunk checksum mismatch."}
            with part.open("r+b") as dest, chunk.open("rb") as source:
                fcntl.flock(dest, fcntl.LOCK_EX)
                if dest.seek(0, 2) != options["offset"]:
                    return {"error": "Upload offset changed. Resume the same transfer."}
                shutil.copyfileobj(source, dest, length=1024**2)
                dest.flush()
                return {"offset": dest.tell()}
        finally:
            chunk.unlink(missing_ok=True)
    if action == "finish":
        if part.stat().st_size != options["size"] or digest(part) != expected:
            return {"error": "Upload checksum mismatch. Destination was not replaced."}
        if options["overwrite"]:
            os.replace(part, target)
        else:
            os.link(part, target)
            part.unlink()
        return {"complete": True}
    raise ValueError("Unknown file operation")


async def _remote(client, session_id, action, path, **options):
    code = (
        inspect.getsource(_kernel_file)
        + f"\nimport json as _json\nprint(_json.dumps(_kernel_file({action!r}, {path!r}, {options!r}), ensure_ascii=False))"
    )
    reply = await client.execute(code, session_id)
    if not reply["success"] or reply.get("truncated"):
        raise PairError(
            f"File operation {action} failed or returned too much data. Check the path, access and limits."
        )
    try:
        result = json.loads(reply["stdout"])
    except ValueError:
        raise PairError("The notebook did not confirm the file operation.") from None
    if not isinstance(result, dict):
        raise PairError("Unexpected file metadata from the notebook.")
    if "error" in result:
        raise PairError(result["error"])
    return result


def local_file(workspace: Path, path: str) -> Path:
    root = workspace.expanduser().resolve()
    candidate = root / Path(path).expanduser()
    resolved = candidate.resolve()
    if candidate.is_symlink() or not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("Choose a file inside the local workspace.")
    return resolved


def check_public_path(connections: Connections, target: Path) -> None:
    """Keep data transfers and artifacts separate from owner and agent credentials."""
    if any(
        target.is_relative_to((connections.state_dir / directory).resolve())
        for directory in ("browser", "connections", "bindings", "ipc")
    ) or (connections.agent_file and target == connections.agent_file.resolve()):
        raise ValueError("Use a workspace path outside the private MCP state.")


def _digest(path: Path, length: int | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while length is None or length > 0:
            data = source.read(min(_CHUNK, length) if length is not None else _CHUNK)
            if not data:
                break
            digest.update(data)
            if length is not None:
                length -= len(data)
    return digest.hexdigest()


async def _editor_headers(client: PairClient) -> dict[str, str]:
    response = await client._http.get(client.url + "/")
    _check_status(response)
    match = re.search(
        r'<marimo-server-token\b[^>]*\bdata-token="([^"]+)"', response.text
    )
    if not match:
        raise PairError("The running editor did not return its server token.")
    return {"Marimo-Server-Token": match[1]}


async def upload(
    client: PairClient,
    workspace: Path,
    local_path: str,
    remote_path: str,
    session_id: str | None = None,
    *,
    overwrite: bool = False,
    chunk_size: int = _CHUNK,
    sha256: str | None = None,
) -> dict:
    local = local_file(workspace, local_path)
    if not local.is_file() or not remote_path or not 1 <= chunk_size <= 64 * 1024**2:
        raise ValueError(
            "Choose a local file, remote destination and chunk size up to 64 MiB."
        )
    size = local.stat().st_size
    digest = await asyncio.to_thread(_digest, local)
    if sha256 is not None and sha256.lower() != digest:
        raise PairError("Local checksum does not match expected SHA-256.")
    async with client.transfer_lock:
        session_id, _ = await client.select_session(session_id)
        meta = {"sha256": digest, "size": size, "overwrite": overwrite}
        begin = await _remote(client, session_id, "begin", remote_path, **meta)
        target = begin["remote_path"]
        result = {
            "status": "completed",
            "session_id": session_id,
            "local_path": str(local),
            "remote_path": target,
            "size": size,
            "sha256": digest,
        }
        if begin.get("complete"):
            return {**result, "resumed_from": size}
        offset = begin["offset"]
        if (
            offset > size
            or await asyncio.to_thread(_digest, local, offset) != begin["prefix"]
        ):
            raise PairError(
                "Partial upload checksum mismatch. Check the remote staging file."
            )
        result["resumed_from"] = offset
        try:
            headers = await _editor_headers(client) if offset < size else {}
            with local.open("rb") as source:
                source.seek(offset)
                while offset < size:
                    block = await asyncio.to_thread(
                        source.read, min(chunk_size, size - offset)
                    )
                    if not block:
                        raise PairError("Local file changed during upload.")
                    name = f".molab-{uuid4().hex}.chunk"
                    response = await client._http.post(
                        client.url + "/api/files/create",
                        headers=headers,
                        data={"path": begin["directory"], "name": name, "type": "file"},
                        files={"file": (name, block, "application/octet-stream")},
                        timeout=120,
                    )
                    _check_status(response)
                    if response.json().get("success") is not True:
                        raise PairError("The editor could not save the upload chunk.")
                    receipt = await _remote(
                        client,
                        session_id,
                        "append",
                        target,
                        sha256=digest,
                        block=name,
                        offset=offset,
                        length=len(block),
                        checksum=hashlib.sha256(block).hexdigest(),
                    )
                    offset += len(block)
                    if receipt.get("offset") != offset:
                        raise PairError(
                            "The notebook did not confirm the upload offset."
                        )
        except (httpx.HTTPError, json.JSONDecodeError):
            raise PairError(
                "Upload interrupted. Repeat with the same arguments to resume."
            ) from None
        confirmed = await _remote(client, session_id, "finish", target, **meta)
        if not confirmed.get("complete"):
            raise PairError("The notebook did not confirm the final upload.")
        return result


async def download(
    client: PairClient,
    workspace: Path,
    remote_path: str,
    local_path: str,
    session_id: str | None = None,
    *,
    overwrite: bool = False,
    sha256: str | None = None,
    chunk_size: int = _CHUNK,
) -> dict:
    local = local_file(workspace, local_path)
    if not 1 <= chunk_size <= 64 * 1024**2:
        raise ValueError("Choose a chunk size up to 64 MiB.")
    async with client.transfer_lock:
        if local.exists() and not overwrite:
            raise FileExistsError(
                "Local file exists. Pass overwrite=true to replace it."
            )
        session_id, _ = await client.select_session(session_id)
        meta = await _remote(client, session_id, "stat", remote_path)
        size, digest = meta["size"], meta["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest) or (
            sha256 is not None and digest != sha256.lower()
        ):
            raise PairError("Remote checksum does not match expected SHA-256.")
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(f".{local.name}.{digest}.molab-part")
        flags = (
            os.O_CREAT
            | os.O_RDWR
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(os.open(part, flags, 0o600), "r+b") as dest:
            info = os.fstat(dest.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PairError("Invalid partial download file.")
            if os.name == "posix":
                import fcntl

                fcntl.flock(dest, fcntl.LOCK_EX | fcntl.LOCK_NB)
            offset = dest.seek(0, 2)
            if offset > size:
                raise PairError("Invalid partial download size.")
            if offset < size:
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                try:
                    async with client._http.stream(
                        "GET",
                        client.url + "/api/files/download",
                        params={"path": meta["remote_path"]},
                        headers=headers,
                        timeout=120,
                    ) as response:
                        if response.status_code == 403:
                            raise PairError(
                                "File download denied. Check the editor's download settings and Pair access."
                            )
                        _check_status(response)
                        if response.status_code == 200:
                            offset = 0
                            dest.seek(0)
                            dest.truncate()
                        elif (
                            response.status_code != 206
                            or response.headers.get("Content-Range")
                            != f"bytes {offset}-{size - 1}/{size}"
                        ):
                            raise PairError(
                                "The editor returned an unexpected download range."
                            )
                        async for block in response.aiter_bytes(chunk_size):
                            if dest.tell() + len(block) > size:
                                raise PairError(
                                    "The remote file size changed during download."
                                )
                            await asyncio.to_thread(dest.write, block)
                except httpx.HTTPError:
                    raise PairError(
                        "Download interrupted. Repeat with the same arguments to resume."
                    ) from None
            if dest.tell() != size:
                raise PairError(
                    "Incomplete download. Repeat with the same arguments to resume."
                )
            dest.flush()
            if await asyncio.to_thread(_digest, part) != digest:
                part.unlink(missing_ok=True)
                raise PairError(
                    "Download checksum mismatch. The destination was not replaced."
                )
        if overwrite:
            os.replace(part, local)
        else:
            os.link(part, local)
            part.unlink()
        return {
            **meta,
            "status": "completed",
            "session_id": session_id,
            "local_path": str(local),
            "resumed_from": offset,
        }


def register_files(server: FastMCP, connections: Connections, workspace: Path):
    def check_local(path: str) -> None:
        check_public_path(connections, local_file(workspace, path))

    @server.tool()
    async def upload_file(
        local_path: str,
        remote_path: str,
        overwrite: bool = False,
        chunk_size: int = _CHUNK,
        sha256: str | None = None,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Upload a local workspace file directly to the kernel's filesystem. Repeat to resume.
        chunk_size is in bytes. Both endpoints verify SHA-256. Existing files require overwrite.
        """
        check_local(local_path)
        return await upload(
            connections.client(connection_id),
            workspace,
            local_path,
            remote_path,
            session_id,
            overwrite=overwrite,
            chunk_size=chunk_size,
            sha256=sha256,
        )

    @server.tool()
    async def download_file(
        remote_path: str,
        local_path: str,
        overwrite: bool = False,
        chunk_size: int = _CHUNK,
        sha256: str | None = None,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Stream a notebook file into the local workspace. Returns its path and verified SHA-256.
        Repeat with the same paths to resume. chunk_size is measured in bytes.
        """
        check_local(local_path)
        return await download(
            connections.client(connection_id),
            workspace,
            remote_path,
            local_path,
            session_id,
            overwrite=overwrite,
            chunk_size=chunk_size,
            sha256=sha256,
        )

    @server.tool()
    async def list_files(
        path: str = ".",
        offset: int = 0,
        limit: int = 100,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """List files and sizes in a remote directory. Use next_offset for pagination."""
        if offset < 0 or not 1 <= limit <= 200:
            raise ValueError("Use a nonnegative offset and limit of 1 to 200.")
        return await _remote(
            connections.client(connection_id),
            session_id,
            "list",
            path,
            offset=offset,
            limit=limit,
        )

    @server.tool()
    async def read_file(
        path: str,
        offset: int = 0,
        limit: int = 8192,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Read a slice of remote text or logs. Negative byte offsets count from the end."""
        if not 1 <= limit <= 32768:
            raise ValueError("Read 1 to 32768 bytes at a time.")
        return await _remote(
            connections.client(connection_id),
            session_id,
            "read",
            path,
            offset=offset,
            limit=limit,
        )
