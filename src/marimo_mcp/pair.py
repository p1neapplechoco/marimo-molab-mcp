"""Authenticated scratchpad access to a running Molab kernel via marimo Pair."""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from textwrap import indent
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx

if TYPE_CHECKING:
    from .connections import KernelBinding


class PairError(ValueError):
    """An error that can be shown to an agent without disclosing credentials."""


class PairCredentialError(PairError):
    """The runtime rejected the presented Pair credential."""


class PairSessionError(PairError):
    """The targeted runtime or notebook session is unavailable."""


def validate_pair_url(url: str) -> str:
    """Validate and normalize the HTTPS runtime base from the pairing dialog."""
    invalid = "Use the HTTPS Molab runtime URL from Pair an agent."
    if not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f\x7f?#]", url):
        raise PairError(invalid)
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        raise PairError(invalid) from None
    if (
        parts.scheme != "https"
        or parts.username is not None
        or port not in (None, 443)
        or not (
            host == "molab.marimo.io"
            or host.endswith((".molab.marimo.io", ".molab.run"))
        )
        or not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]+", host)
        or any(s in (".", "..") for s in parts.path.split("/"))
    ):
        raise PairError(invalid)
    return f"https://{host}{parts.path.rstrip('/')}"


def _check_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    if response.status_code in (401, 403):
        raise PairCredentialError(
            "Molab rejected the Pair credential. Obtain a current token from this notebook."
        )
    if response.is_redirect:
        raise PairError(
            "The runtime redirected the request. Copy the current Pair URL from the editor."
        )
    if response.status_code in (404, 409):
        raise PairSessionError(
            f"Runtime or session unavailable (HTTP {response.status_code}). Check the running editor."
        )
    raise PairError(f"The runtime returned HTTP {response.status_code}.")


async def _events(response: httpx.Response) -> AsyncIterator[tuple[str, str]]:
    name = ""
    data: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield name, "\n".join(data)
            name, data = "", []
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
    if data:
        yield name, "\n".join(data)


_OUTPUT_LIMIT = 64 * 1024
OutputHandler = Callable[[str, str], Awaitable[dict | None]]
_UNKNOWN_OUTCOME = (
    "Execution completion was not confirmed. Inspect the notebook before retrying."
)
_HELP = "import marimo._code_mode as cm; help(cm)"
_KERNEL_PROBE = """import os as _os, sys as _sys
print(vars(_sys).setdefault("_marimo_mcp_kernel_id", _os.urandom(16).hex()))
"""
_CONTEXT = "import marimo._code_mode as cm\nasync with cm.get_context() as ctx:\n"
_AGENT_QUERY = """\
import json as _json
import marimo as _mo
if not hasattr(_mo, "_agents"):
    _report = {"status": "unsupported", "detail": "Agent messaging requires marimo 0.26.1 or newer."}
else:
    try:
        _connected = _mo._agents.list()
    except RuntimeError as _error:
        _report = {"status": "unavailable", "detail": str(_error)}
    else:
"""


class PairClient:
    """One fixed runtime and bearer credential, optionally pinned to a notebook."""

    def __init__(
        self,
        url: str,
        token: str,
        *,
        session: str | None = None,
        notebook: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        binding: "KernelBinding | None" = None,
    ):
        self.url = validate_pair_url(url)
        if not isinstance(token, str) or not re.fullmatch(r"[!-~]+", token):
            raise PairError("A valid Pair bearer token is required.")
        if session is not None and notebook is not None:
            raise PairError("Provide a notebook selector or a session selector.")
        self._session = session
        self._notebook = notebook
        self._binding = binding
        self._runtime = binding.record if binding else None
        self._http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {token}"},
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(20, connect=10),
        )
        self._initialized: set[tuple[str, str]] = set()
        self._lock = asyncio.Lock()
        self.transfer_lock = asyncio.Lock()
        from .inbox import Inbox

        self._inbox = Inbox(self)

    async def aclose(self) -> None:
        try:
            await self._inbox.close()
        finally:
            await self._http.aclose()

    async def inbox(
        self, action: str, name: str | None = None, session_id: str | None = None
    ) -> dict:
        return await self._inbox.request(action, name, session_id)

    async def sessions(self) -> dict[str, dict]:
        """Discover current session IDs, filtered to the selector from Pair."""
        try:
            response = await self._http.get(self.url + "/api/sessions")
            _check_status(response)
            listing = response.json()
        except httpx.HTTPError:
            raise PairError(
                "Could not reach the Molab runtime. Check the editor and pairing URL."
            ) from None
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise PairError(
                "The Pair URL did not return a marimo sessions document."
            ) from None
        if not isinstance(listing, dict):
            raise PairError("Unexpected marimo sessions document.")
        sessions = {}
        notebook_matches = {}
        for legacy_id, item in listing.items():
            if not isinstance(item, dict) or not {"path", "filename"} <= item.keys():
                raise PairError("Unexpected marimo session entry.")
            if any(
                not isinstance(item[k], str)
                for k in ("path", "filename", "session_id", "notebook_id")
                if item.get(k) is not None
            ):
                raise PairError("Unexpected marimo session metadata.")
            stable_id = item.get("session_id")
            session_id = stable_id or legacy_id
            if not re.fullmatch(r"[!-~]+", session_id):
                raise PairError("The runtime returned an invalid session identifier.")
            if self._notebook is not None and self._notebook != item.get("notebook_id"):
                continue
            metadata = {
                k: item.get(k)
                for k in ("session_id", "notebook_id", "path", "filename")
            }
            if self._session is None or self._session in (legacy_id, stable_id):
                sessions[session_id] = metadata
            elif self._session == item.get("notebook_id"):
                # marimo 0.26 also accepts a host notebook ID in --session.
                # An existing session grant takes precedence over a name collision.
                notebook_matches[session_id] = metadata
        return sessions or notebook_matches

    async def _run(self, session_id: str, header: str, code: str) -> dict:
        buffers = {"stdout": "", "stderr": ""}
        truncated = False
        try:
            async with self._http.stream(
                "POST",
                self.url + "/api/kernel/execute",
                json={"code": code},
                headers={header: session_id, "Marimo-Client": "marimo-pair-execute"},
                timeout=httpx.Timeout(None, connect=10, write=30, pool=10),
            ) as response:
                _check_status(response)
                async for event, data in _events(response):
                    if event not in ("stdout", "stderr", "done"):
                        continue
                    payload = json.loads(data)
                    if event in buffers:
                        piece = payload["data"]
                        if not isinstance(piece, str):
                            raise TypeError
                        remaining = _OUTPUT_LIMIT - len(buffers[event])
                        buffers[event] += piece[:remaining]
                        truncated |= len(piece) > remaining
                        continue
                    if type(payload["success"]) is not bool:
                        raise TypeError
                    output = payload.get("output")
                    if output is not None:
                        text = output["data"]
                        mime = output.get("mimetype", "text/plain")
                        if not isinstance(text, str) or not isinstance(mime, str):
                            raise TypeError
                        output = {"mimetype": mime, "data": text}
                    return {
                        "session_id": session_id,
                        "success": payload["success"],
                        **buffers,
                        "output": output,
                        "truncated": truncated,
                    }
        except (httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError):
            raise PairError(_UNKNOWN_OUTCOME) from None
        raise PairError(_UNKNOWN_OUTCOME)

    async def select_session(self, session_id: str | None = None) -> tuple[str, dict]:
        """Resolve the current grant before pinning a multi-step operation."""
        sessions = await self.sessions()
        if self._runtime is not None:
            expected = self._runtime["session_id"]
            if (
                session_id not in (None, expected)
                or expected not in sessions
                or sessions[expected].get("notebook_id") != self._runtime["notebook_id"]
            ):
                raise PairSessionError(
                    "The saved kernel session is no longer selected. Pair again in the editor."
                )
            return expected, sessions[expected]
        if session_id is None:
            if not sessions:
                raise PairSessionError(
                    "No matching active session. Open the paired notebook in the editor."
                )
            if len(sessions) != 1:
                raise PairError(
                    "Multiple active sessions. List them and supply a session_id."
                )
            session_id = next(iter(sessions))
        if session_id not in sessions:
            raise PairSessionError(
                "The selected session is not active for this connection."
            )
        return session_id, sessions[session_id]

    async def _verify_kernel(
        self, session_id: str, metadata: dict, header: str
    ) -> dict:
        result = await self._run(session_id, header, _KERNEL_PROBE)
        nonce = result["stdout"].strip()
        if (
            not result["success"]
            or result.get("truncated")
            or not re.fullmatch("[a-f0-9]{32}", nonce)
        ):
            raise PairSessionError(
                "Could not verify the identity of the running kernel."
            )
        record = {
            "session_id": session_id,
            "notebook_id": metadata.get("notebook_id"),
            "runtime_id": nonce,
        }
        if self._binding:
            status = self._binding.verify(record)
        elif self._runtime is not None and self._runtime != record:
            raise PairSessionError(
                "The selected kernel has restarted. Pair again in the editor."
            )
        else:
            status = "bound" if self._runtime is None else "reconnected"
        self._runtime = record
        return {"status": status, **record}

    async def reconnect(self, session_id: str | None = None) -> dict:
        """Probe the selected Python process without starting a new runtime."""
        async with self._lock:
            session_id, metadata = await self.select_session(session_id)
            header = (
                "Marimo-Stable-Session-Id"
                if metadata["session_id"]
                else "Marimo-Session-Id"
            )
            self._initialized.discard((header, session_id))
            return await self._verify_kernel(session_id, metadata, header)

    async def execute(
        self,
        code: str,
        session_id: str | None = None,
        *,
        output_handler: OutputHandler | None = None,
    ) -> dict:
        """Run once in the selected scratchpad and collect its terminal SSE event."""
        async with self._lock:
            session_id, metadata = await self.select_session(session_id)
            header = (
                "Marimo-Stable-Session-Id"
                if metadata["session_id"]
                else "Marimo-Session-Id"
            )
            key = (header, session_id)
            if key not in self._initialized:
                if self._binding or self._runtime:
                    await self._verify_kernel(session_id, metadata, header)
                result = await self._run(session_id, header, _HELP)
                if not result["success"]:
                    raise PairError(
                        "The kernel could not initialize marimo._code_mode. Check the running marimo version."
                    )
                self._initialized.add(key)
            result = await self._run(session_id, header, code)
            # Handle session-scoped resources before the next scratchpad command.
            if output := result.get("output"):
                mime, text = output["mimetype"], output["data"]
                saved = await output_handler(mime, text) if output_handler else None
                if saved is not None:
                    result["output"] = saved
                elif len(text) > _OUTPUT_LIMIT:
                    output["data"] = text[:_OUTPUT_LIMIT]
                    result["truncated"] = True
            return result

    async def cells(self, session_id: str | None = None) -> dict:
        """Read current cell IDs, code, name, status and errors as JSON in stdout."""
        code = """import json
print(json.dumps([{"id": c.id, "name": c.name, "code": c.code, "status": c.status,
                   "errors": [e.msg for e in c.errors]} for c in ctx.cells]))"""
        return await self.execute(_CONTEXT + indent(code, "    "), session_id)

    async def _agent_request(self, operation: str, session_id: str | None) -> dict:
        code = (
            _AGENT_QUERY
            + indent(operation, "        ")
            + "\nprint(_json.dumps(_report))"
        )
        result = await self.execute(code, session_id)
        if result["success"] and not result.get("truncated"):
            try:
                report = json.loads(result["stdout"])
            except ValueError:
                report = None
            if isinstance(report, dict) and isinstance(report.get("status"), str):
                return report
        raise PairError(
            "Could not confirm the agent operation. Check the notebook before retrying."
        )

    async def agents(self, session_id: str | None = None) -> dict:
        """List the marimo inboxes attached to this editor kernel."""
        return await self._agent_request(
            '_report = {"status": "available", "agents": [{"id": a.id, "name": a.name} for a in _connected]}',
            session_id,
        )

    async def send_message(
        self, agent_id: str, message: str, session_id: str | None = None
    ) -> dict:
        """Publish one text event addressed to a currently attached agent."""
        if not agent_id.strip() or not message.strip():
            raise PairError("Provide a connected agent ID and a nonempty message.")
        if len(json.dumps(message, ensure_ascii=False).encode("utf-8")) > 65536:
            raise PairError("The encoded message exceeds marimo's 65,536-byte limit.")
        operation = f"""\
if any(a.id == {agent_id!r} for a in _connected):
    _event = _mo._agents.send({message!r}, to={agent_id!r})
    _report = {{"status": "published", "message_id": _event}}
else:
    _report = {{"status": "not_connected"}}"""
        return await self._agent_request(operation, session_id)

    async def cell(
        self,
        action: str,
        cell_id: str | None = None,
        code: str | None = None,
        run: bool = False,
        session_id: str | None = None,
        expected_code: str | None = None,
    ) -> dict:
        """Create, edit, run, or delete a live cell, preserving edits in the editor."""
        if action not in ("create", "edit", "run", "delete"):
            raise PairError("Unknown cell action.")
        if action in ("create", "edit") and code is None:
            raise PairError("Supply the cell body as code.")
        if action != "create" and not cell_id:
            raise PairError("An existing cell ID is required.")
        if action == "create":
            lines = [f"cid = ctx.create_cell({code!r}, hide_code=False)"]
        else:
            lines = [
                f"cell = ctx.cells[{cell_id!r}]",
                "cid = cell.id",
                "current_code = cell.code",
            ]
            if expected_code is not None:
                lines += [
                    f"if current_code != {expected_code!r}:",
                    "    raise ValueError('Cell changed since it was read.')",
                ]
            if action == "edit":
                lines.append(f"ctx.edit_cell(cid, code={code!r})")
            elif action == "delete":
                lines.append("ctx.delete_cell(cid)")
        if action == "run" or (action in ("create", "edit") and run):
            lines.append("ctx.run_cell(cid)")
        result = await self.execute(
            _CONTEXT + indent("\n".join(lines), "    ") + "\nprint(cid)", session_id
        )
        if result["success"] and not result.get("truncated"):
            last_line = result["stdout"].rstrip().rpartition("\n")[2]
            if re.fullmatch(r"[\w-]+", last_line):
                result["cell_id"] = last_line
        return result

    async def widget(
        self, name: str, value: Any, session_id: str | None = None
    ) -> dict:
        """Change a named marimo UI element using the event path of the live editor."""
        try:
            encoded = json.dumps(value, allow_nan=False)
        except (ValueError, TypeError):
            raise PairError("Widget value must be JSON.") from None
        code = f"import json\nctx.set_ui_value(ctx.globals[{name!r}], json.loads({encoded!r}))"
        return await self.execute(_CONTEXT + indent(code, "    "), session_id)

    async def package(
        self, action: str, requirement: str | None = None, session_id: str | None = None
    ) -> dict:
        """Use marimo's package manager to list, add, or remove dependencies."""
        if action == "list":
            code = 'import json\nprint(json.dumps([{"name": p.name, "version": p.version} for p in ctx.packages.list()]))'
        elif action in ("add", "remove") and requirement:
            code = f"ctx.packages.{action}({requirement!r})"
        else:
            raise PairError("Use list, or provide a requirement for add/remove.")
        result = await self.execute(_CONTEXT + indent(code, "    "), session_id)
        if action != "list":
            # Code Mode reports package-manager outcomes to stdout even when
            # the scratchpad exits normally (e.g. the manager is unavailable).
            verb = "install" if action == "add" else "uninstall"
            lines = result["stdout"].splitlines()
            if not result["success"] or f"failed to {verb} {requirement}" in lines:
                result.update(success=False, package_status="failed")
            elif f"{verb}ed {requirement}" in lines:
                result["package_status"] = "applied"
            elif (
                f"changes saved for {requirement}; restart the kernel to use them"
                in lines
            ):
                result["package_status"] = "restart_required"
            else:
                result["package_status"] = "unconfirmed"
        return result
