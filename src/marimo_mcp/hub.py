"""Move logs and checkpoints directly between a paired runtime and Hugging Face."""

import inspect
import re
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from .connections import Connections
from .jobs import start_job


def _sync(direction, repo_id, repo_type, remote_path, path_in_repo, kind, revision):
    """Run as a detached Python job with the runtime's existing Hub credentials."""
    import json
    from pathlib import Path

    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    except ImportError:
        raise SystemExit(
            "Install huggingface_hub in the notebook runtime first."
        ) from None

    path = Path(remote_path).expanduser()
    repo = {"repo_id": repo_id, "repo_type": repo_type, "revision": revision}
    try:
        if direction == "upload":
            if kind == "file":
                result = HfApi().upload_file(
                    path_or_fileobj=path, path_in_repo=path_in_repo, **repo
                )
            else:
                result = HfApi().upload_folder(
                    folder_path=path,
                    path_in_repo=None if path_in_repo == "." else path_in_repo,
                    **repo,
                )
            receipt = {"commit": result.oid}
        else:
            if kind == "file":
                hf_hub_download(filename=path_in_repo, local_dir=path, **repo)
            else:
                patterns = None if path_in_repo == "." else [path_in_repo + "/*"]
                snapshot_download(local_dir=path, allow_patterns=patterns, **repo)
            target = path / path_in_repo
            if not target.exists():
                raise FileNotFoundError
            receipt = {"remote_path": str(target.resolve())}
    except Exception as error:  # noqa: BLE001 - sanitize all SDK and HTTP errors
        # HTTP exceptions can include request details, including signed URLs.
        raise SystemExit(
            f"Hub {direction} failed ({type(error).__name__}). "
            "Check the repo, revision, paths and the runtime's Hugging Face access."
        ) from None
    print(json.dumps({"repo_id": repo_id, "path_in_repo": path_in_repo, **receipt}))


def register_hub(server: FastMCP, connections: Connections) -> None:
    @server.tool()
    async def huggingface_sync(
        direction: Literal["upload", "download"],
        repo_id: str,
        repo_type: Literal["model", "dataset"],
        remote_path: str,
        path_in_repo: str,
        kind: Literal["file", "folder"] = "file",
        revision: str | None = None,
        job_id: str | None = None,
        session_id: str | None = None,
        connection_id: str | None = None,
    ) -> dict[str, Any]:
        """Sync one file or folder between Molab and an existing Hugging Face repo.

        Upload commits the runtime's remote_path to path_in_repo. Only upload when
        explicitly requested. Download writes under remote_path preserving repo paths.
        Use '.' for the repository root with kind='folder'. Requires huggingface_hub
        and Hub access on Molab. Poll get_job_status with the returned job_id.
        """
        if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo_id) or ".." in repo_id:
            raise ValueError("Provide a Hugging Face repo_id such as owner/project.")
        if not remote_path.strip() or "\x00" in remote_path:
            raise ValueError("Provide the file or directory path on Molab.")
        root = kind == "folder" and path_in_repo == "."
        if not root and (
            not path_in_repo.strip()
            or any(part in {"", ".", ".."} for part in path_in_repo.split("/"))
            or any(char in path_in_repo for char in "\\*?[]\x00")
        ):
            raise ValueError(
                "Choose an explicit relative Hub path, or '.' for a folder."
            )
        args = (
            direction,
            repo_id,
            repo_type,
            remote_path,
            path_in_repo,
            kind,
            revision,
        )
        code = inspect.getsource(_sync) + f"\n_sync{args!r}"
        return await start_job(
            connections.client(connection_id), code, session_id, job_id
        )
