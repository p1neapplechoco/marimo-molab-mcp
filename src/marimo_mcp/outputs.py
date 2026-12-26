"""Export the rendered snapshot of a paired cell without re-running it."""

import base64
import hashlib
import inspect
import json
import mimetypes
import re
import tempfile
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from mcp.server.fastmcp import FastMCP

from .connections import Connections
from .files import check_public_path, download
from .pair import _OUTPUT_LIMIT, PairClient, PairError


def _destination(workspace: Path, local_dir: str) -> Path:
    workspace = workspace.expanduser().resolve()
    destination = (workspace / Path(local_dir).expanduser()).resolve()
    if not destination.is_relative_to(workspace) or (
        destination.exists() and not destination.is_dir()
    ):
        raise PairError("Select an output directory inside the workspace.")
    return destination


_VIRTUAL_MEDIA = re.compile(
    r"""(?:\./|/)?@file/((\d{1,18})-[\w.-]+\.(?:png|jpg|jpeg|webp|gif|svg|avif|mp4|mov|webm|ogg))(?=['"\s>]|$)""",
    re.IGNORECASE,
)


async def _copy_media(client: PairClient, destination: Path, match: re.Match) -> dict:
    # Only request a marimo virtual filename on the authenticated Pair host.
    name, size = match.groups()
    digest = hashlib.sha256()
    async with client._http.stream(
        "GET", client.url + "/@file/" + name, timeout=120
    ) as response:
        response.raise_for_status()
        with tempfile.NamedTemporaryFile(
            dir=destination, prefix="media-", suffix=Path(name).suffix, delete=False
        ) as stream:
            try:
                async for block in response.aiter_bytes(1024**2):
                    if stream.tell() + len(block) > int(size):
                        raise PairError("Unexpected media length.")
                    stream.write(block)
                    digest.update(block)
                if stream.tell() != int(size):
                    raise PairError("Incomplete media download.")
                stream.flush()
            except BaseException:
                Path(stream.name).unlink(missing_ok=True)
                raise
    return {
        "mimetype": mimetypes.guess_type(name)[0] or "application/octet-stream",
        "local_path": stream.name,
        "size": int(size),
        "sha256": digest.hexdigest(),
    }


async def _save_rendered_output(
    client: PairClient, destination: Path, mime: str, text: str
) -> dict | None:
    """Keep small expressions inline and write binary or large results before truncation."""
    if mime == "text/password":
        return {"mimetype": mime, "redacted": True}
    if not text or (
        len(text) <= _OUTPUT_LIMIT
        and not mime.startswith(("image/", "video/", "application/vnd."))
        and not re.search(
            r";base64,|<(?:img|video|svg|table|marimo-)", text, re.IGNORECASE
        )
    ):
        return None
    extension = {
        "text/html": ".html",
        "application/json": ".json",
        "text/csv": ".csv",
    }.get(mime, ".txt")
    resources = {}
    if mime == "text/html" or mime.startswith(("image/", "video/")):
        try:
            for match in _VIRTUAL_MEDIA.finditer(text):
                if match[0] not in resources:
                    destination.mkdir(parents=True, exist_ok=True)
                    resources[match[0]] = await _copy_media(client, destination, match)
        except (OSError, httpx.HTTPError, PairError):
            return {
                "mimetype": mime,
                "error": "Execution finished but the displayed media could not be saved.",
                "artifacts": list(resources.values()),
            }
        if resources:
            if len(resources) == 1 and (
                mime != "text/html"
                or re.fullmatch(r"\s*<img\b[^>]+>\s*", text, re.IGNORECASE)
            ):
                return next(iter(resources.values()))
            text = _VIRTUAL_MEDIA.sub(
                lambda m: Path(resources[m[0]]["local_path"]).name, text
            )
    payload = text.encode()
    if mime.startswith(("image/", "video/")):
        extension = mimetypes.guess_extension(mime) or ".bin"
        if not (mime == "image/svg+xml" and text.lstrip().startswith("<")):
            try:
                payload = base64.b64decode(
                    text.partition(",")[2] if text.startswith("data:") else text,
                    validate=True,
                )
            except ValueError:
                extension = ".txt"
    try:
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination, prefix="output-", suffix=extension, delete=False
        ) as stream:
            stream.write(payload)
    except OSError:
        return {
            "mimetype": mime,
            "error": "Execution finished, but saving the rendered output failed. Check workspace access and free space.",
        }
    return {
        "mimetype": mime,
        "local_path": stream.name,
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        **({"artifacts": list(resources.values())} if resources else {}),
    }


def _stage_cell_output(cell, directory):
    """Runs entirely inside the paired kernel, where marimo's virtual files live."""
    import base64
    import json
    import mimetypes
    import re
    import shutil
    from html.parser import HTMLParser
    from pathlib import Path
    from urllib.parse import unquote_to_bytes

    root = Path(directory)
    artifacts = []

    def write(kind, mime, extension, chunks, **metadata):
        path = root / str(len(artifacts))
        with path.open("xb") as file:
            for chunk in chunks:
                file.write(chunk)
        artifacts.append(
            {"kind": kind, "mimetype": mime, "extension": extension, **metadata}
        )

    def virtual_chunks(match):
        from marimo._runtime.context import get_context
        from marimo._runtime.virtual_file.virtual_file import read_virtual_file_chunked

        size, filename = match.groups()
        if not get_context().virtual_file_registry.has(filename):
            raise ValueError("The displayed virtual file has expired.")
        return read_virtual_file_chunked(filename, int(size))

    def virtual_file(value):
        return re.fullmatch(r"(?:\./|/)?@file/(\d+)-([\w.-]+)", value)

    def chart_resources(value):
        # Altair's transformer can point at a session-scoped CSV/JSON/Arrow asset.
        # Preserve the resource inside the downloaded chart, never in the receipt.
        if isinstance(value, list):
            for child in value:
                chart_resources(child)
        elif isinstance(value, dict):
            url = value.get("url")
            if isinstance(url, str) and (match := virtual_file(url)):
                mime = mimetypes.guess_type(match[2])[0] or "application/octet-stream"
                data = base64.b64encode(b"".join(virtual_chunks(match))).decode()
                value["url"] = f"data:{mime};base64,{data}"
            for child in value.values():
                chart_resources(child)

    def media(data, mime=""):
        virtual = virtual_file(data)
        if virtual:
            mime = mimetypes.guess_type(virtual[2])[0] or mime
            chunks = virtual_chunks(virtual)
        elif data.startswith("data:"):
            header, _, payload = data.partition(",")
            mime = header[5:].split(";")[0] or mime
            chunks = [
                base64.b64decode(payload, validate=True)
                if header.endswith(";base64")
                else unquote_to_bytes(payload)
            ]
        elif mime == "image/svg+xml" and data.lstrip().startswith("<"):
            chunks = [data.encode()]
        elif mime and not re.match(r"^\w+:", data):
            chunks = [base64.b64decode(data, validate=True)]
        else:
            return False
        if not mime.startswith(("image/", "video/")):
            return False
        extension = mimetypes.guess_extension(mime) or ".bin"
        write(mime.split("/")[0], mime, extension, chunks)
        return True

    def write_json(kind, value, mime="application/json", **metadata):
        if isinstance(value, str):
            value = json.loads(value)
        if kind == "chart":
            chart_resources(value)
        if kind == "table" and isinstance(value, list):
            metadata["rows"] = len(value)
        payload = json.dumps(value, ensure_ascii=False).encode()
        write(kind, mime, ".json", [payload], **metadata)

    class Display(HTMLParser):
        table = False

        def handle_starttag(self, tag, attrs):
            fields = dict(attrs)
            if tag in ("img", "video", "source") and fields.get("src"):
                media(fields["src"])
            elif tag == "table":
                self.table = True
            elif tag == "marimo-table":
                data = fields.get("data-raw-data") or fields.get("data-data")
                if data:
                    # marimo embeds the rendered page as a JSON-encoded JSON string.
                    total = json.loads(fields.get("data-total-rows", "null"))
                    write_json("table", json.loads(data), total_rows=total)
            elif tag in ("marimo-vega", "marimo-plotly"):
                data = fields.get("data-spec") or fields.get("data-figure")
                if data:
                    write_json("chart", json.loads(data))

    def export(mime, data):
        if mime == "application/vnd.marimo+mimebundle":
            bundle = json.loads(data) if isinstance(data, str) else data
            for name, value in bundle.items():
                if name not in ("__metadata__", "text/plain"):
                    export(name, value)
            if set(bundle) <= {"__metadata__", "text/plain"} and "text/plain" in bundle:
                export("text/plain", bundle["text/plain"])
        elif mime.startswith(("image/", "video/")):
            if not media(data, mime):
                write("link", "text/plain", ".txt", [data.encode()])
        elif mime == "text/html":
            before = len(artifacts)
            display = Display()
            display.feed(data)
            display.close()
            if display.table or len(artifacts) == before:
                write(
                    "table" if display.table else "html", mime, ".html", [data.encode()]
                )
        elif mime.startswith(("application/vnd.vega", "application/vnd.plotly")):
            write_json("chart", data, mime)
        elif mime == "application/json":
            write_json("json", data)
        elif mime == "text/csv":
            write("table", mime, ".csv", [data.encode()])
        elif mime != "text/password" and data:
            write("text", mime, ".txt", [str(data).encode()])

    root.mkdir(mode=0o700)
    try:
        if cell.output is not None:
            export(cell.output.mimetype, cell.output.data)
        for item in cell.console_outputs:
            if item.channel == "media":
                export(item.mimetype, item.data)
        for stream in ("stdout", "stderr"):
            parts = [
                str(item.data).encode()
                for item in cell.console_outputs
                if item.channel == stream and item.mimetype != "text/password"
            ]
            if parts:
                write(stream, "text/plain", ".txt", parts)
        return {"cell_status": cell.status, "artifacts": artifacts}
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise


async def get_cell_output(
    client: PairClient,
    workspace: Path,
    cell_id: str,
    local_dir: str = ".",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Stage one snapshot and transfer each artifact within the selected workspace."""
    destination = _destination(workspace, local_dir)
    nonce = uuid4().hex
    remote = f"/tmp/marimo-mcp-output-{nonce}"
    code = (
        inspect.getsource(_stage_cell_output)
        + f"""
import json as _json
import marimo._code_mode as _cm
async with _cm.get_context() as _ctx:
    _manifest = _stage_cell_output(_ctx.cells[{cell_id!r}], {remote!r})
print(_json.dumps(_manifest))"""
    )
    result = await client.execute(code, session_id)
    if not result["success"]:
        raise PairError("Could not export this cell. Check its ID and current output.")
    pinned = result["session_id"]
    artifacts = []
    report = {"session_id": pinned, "cell_id": cell_id, "artifacts": artifacts}
    try:
        if result.get("truncated"):
            raise PairError("The cell produced too many artifacts to enumerate.")
        manifest = json.loads(result["stdout"])
        report["cell_status"] = manifest["cell_status"]
        for index, item in enumerate(manifest["artifacts"]):
            extension = item.pop("extension")
            if not re.fullmatch(r"\.[a-z0-9]{1,10}", extension):
                raise PairError("Unexpected artifact file type.")
            name = f"cell-{nonce}-{index}{extension}"
            try:
                receipt = await download(
                    client,
                    workspace,
                    f"{remote}/{index}",
                    str(destination / name),
                    pinned,
                )
            except (PairError, OSError):
                if not artifacts:
                    raise
                report.update(
                    status="partial", detail="Some artifacts could not be downloaded."
                )
                return report
            artifacts.append(
                {
                    **item,
                    "local_path": receipt["local_path"],
                    "size": receipt["size"],
                    "sha256": receipt["sha256"],
                }
            )
        report["status"] = "completed" if artifacts else "empty"
        return report
    except (KeyError, TypeError, json.JSONDecodeError):
        raise PairError("Invalid cell output metadata from the notebook.") from None
    finally:
        try:
            cleanup = await client.execute(
                f"import shutil as _shutil\n_shutil.rmtree({remote!r})", pinned
            )
        except PairError:
            report["cleanup"] = "unverified"
        else:
            if not cleanup["success"]:
                report["cleanup"] = "unverified"


def register_outputs(server: FastMCP, connections: Connections, workspace: Path):
    @server.tool()
    async def execute_code(
        code: str,
        local_dir: str = ".",
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Run Python in the live kernel scratchpad, returning stdout, stderr and success.

        Large or rich results return output.local_path in the workspace. For long runs
        use run_async. To save source in the notebook use create_cell or update_cell.
        """
        destination = _destination(workspace, local_dir)
        check_public_path(connections, destination)
        client = connections.client(connection_id)
        return await client.execute(
            code,
            session_id,
            output_handler=partial(_save_rendered_output, client, destination),
        )

    @server.tool(name="get_cell_output")
    async def export_cell(
        cell_id: str,
        local_dir: str = ".",
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Save a cell's last output and console artifacts to a workspace directory.

        Returns local paths without executing the cell again. Table widgets include
        their rendered rows. Interactive charts are saved as JSON specifications.
        """
        check_public_path(connections, _destination(workspace, local_dir))
        return await get_cell_output(
            connections.client(connection_id), workspace, cell_id, local_dir, session_id
        )
