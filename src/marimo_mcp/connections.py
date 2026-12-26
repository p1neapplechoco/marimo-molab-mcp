"""Private, portable connection files for credentials issued by Molab."""

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from .pair import PairClient, PairSessionError, validate_pair_url


def default_state_dir() -> Path:
    home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return home / "marimo-mcp"


def _credentials(data: object) -> dict[str, str]:
    if not isinstance(data, Mapping):
        raise TypeError("Expected a JSON object with the Molab Pair URL and token.")
    fields = {}
    for key in ("url", "token", "session", "notebook"):
        value = data.get(key)
        if value is None and key in ("session", "notebook"):
            continue
        if (
            not isinstance(value, str)
            or not value.strip()
            or any(ord(c) < 32 for c in value)
        ):
            raise ValueError(f"Invalid {key} field in the Pair connection.")
        fields[key] = value
    fields["url"] = validate_pair_url(fields["url"])
    if not re.fullmatch(r"[!-~]+", fields["token"]):
        raise ValueError("The Pair token must be a printable bearer credential.")
    if "session" in fields and "notebook" in fields:
        raise ValueError(
            "Supply either a notebook selector or a session selector in the Pair file."
        )
    return fields


def _write_new(destination: Path, fields: Mapping) -> None:
    """Publish a complete private record, never replacing a concurrent writer."""
    directory = destination.parent
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or (
        os.name == "posix"
        and (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077)
    ):
        raise ValueError(
            "The Pair state directory must be private to the current user (0700)."
        )
    with tempfile.NamedTemporaryFile(
        dir=directory, mode="w", encoding="utf-8", delete=False
    ) as tmp:
        try:
            json.dump(fields, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(tmp.name)
            raise
    try:
        os.link(tmp.name, destination)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save_connection(
    state_dir: Path, data: Mapping[str, str], *, molab_id: str | None = None
) -> dict[str, str]:
    fields = _credentials(data)
    if molab_id is not None:
        if not re.fullmatch(r"nb_[A-Za-z0-9_-]+", molab_id):
            raise ValueError("Invalid Molab notebook ID.")
        fields["molab_id"] = molab_id
    connection_id = uuid4().hex
    # Distinguish a fresh Pair action even if the editor reused its token.
    fields["grant_id"] = connection_id
    destination = (
        state_dir.expanduser().absolute() / "connections" / f"{connection_id}.json"
    )
    _write_new(destination, fields)
    return {"connection_id": connection_id, "connection_file": str(destination)}


def _read_private(path: Path) -> dict:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path.expanduser(), flags), encoding="utf-8") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
            raise ValueError("The connection must be a small, regular JSON file.")
        if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError(
                "The connection file must be owned by you and private (chmod 600)."
            )
        try:
            data = json.load(file)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError(
                "The connection file does not contain valid JSON."
            ) from None
        if not isinstance(data, dict):
            raise TypeError("Invalid Pair state record.")
        return data


def read_connection(path: Path) -> dict[str, str]:
    return _credentials(_read_private(path))


class KernelBinding:
    """The first successful kernel probe wins, even across MCP processes."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self.record = self._read()
        except FileNotFoundError:
            self.record = None

    def _read(self) -> dict:
        record = _read_private(self.path)
        if (
            not isinstance(record.get("runtime_id"), str)
            or not re.fullmatch("[a-f0-9]{32}", record["runtime_id"])
            or not isinstance(record.get("session_id"), str)
            or not re.fullmatch(r"[!-~]+", record["session_id"])
            or not isinstance(record.get("notebook_id"), (str, type(None)))
        ):
            raise ValueError("Invalid kernel binding. Pair again in the editor.")
        return record

    def verify(self, record: dict) -> str:
        if self.record is None:
            try:
                _write_new(self.path, record)
            except FileExistsError:
                self.record = self._read()
            else:
                self.record = record
                return "bound"
        if self.record != record:
            raise PairSessionError(
                "This connection belongs to a different or restarted kernel. Pair again in the editor."
            )
        return "reconnected"


class Connections:
    """An owner may select a saved grant. An agent is bound to its startup file."""

    def __init__(self, state_dir: Path, agent_file: Path | None):
        self.state_dir = state_dir
        self.agent_file = agent_file
        self.clients: dict[str, PairClient] = {}

    def _load(self, path: Path) -> tuple[dict, KernelBinding, str | None]:
        data = _read_private(path)
        fields = _credentials(data)
        molab_id = data.get("molab_id")
        if molab_id is not None and not re.fullmatch(r"nb_[A-Za-z0-9_-]+", molab_id):
            raise ValueError("Invalid Molab notebook ID.")
        # A portable agent file can be read-only or renamed. Legacy grants lack
        # a grant_id, so use the same stable key for copies of their contents.
        key = json.dumps([data.get("grant_id"), fields], sort_keys=True).encode()
        digest = hashlib.sha256(key).hexdigest()
        binding = KernelBinding(self.state_dir / "bindings" / f"{digest}.json")
        return fields, binding, molab_id

    def list_saved(self) -> dict:
        if self.agent_file is not None:
            raise ValueError("Only an owner can list saved grants.")
        entries = []
        for path in (self.state_dir / "connections").glob("*.json"):
            if not re.fullmatch("[a-f0-9]{32}", path.stem):
                continue
            try:
                _, binding, molab_id = self._load(path)
                stamp = path.lstat().st_mtime_ns
            except (OSError, TypeError, ValueError):
                continue
            record = binding.record or {}
            entries.append(
                {
                    "connection_id": path.stem,
                    "notebook": molab_id,
                    "saved_at": stamp / 1e9,
                    "bound": bool(record),
                    "runtime_id": record.get("runtime_id"),
                    "session_id": record.get("session_id"),
                }
            )
        entries.sort(key=lambda entry: entry["saved_at"], reverse=True)
        return {"connections": entries}

    def client(self, connection_id: str | None) -> PairClient:
        if self.agent_file is not None:
            if connection_id is not None:
                raise ValueError(
                    "Omit connection_id in agent mode. The connection is already selected."
                )
            path = self.agent_file
            key = "agent"
        else:
            if not connection_id or not re.fullmatch("[a-f0-9]{32}", connection_id):
                raise ValueError(
                    "Pass the connection_id returned by molab_pair_agent or molab_init_notebook."
                )
            path = self.state_dir / "connections" / f"{connection_id}.json"
            key = connection_id
        if key not in self.clients:
            fields, binding, _ = self._load(path)
            self.clients[key] = PairClient(**fields, binding=binding)
        return self.clients[key]

    async def close(self):
        for client in self.clients.values():
            await client.aclose()
