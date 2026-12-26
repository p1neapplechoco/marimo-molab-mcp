"""Receive marimo editor events over a Pair-authenticated WebSocket."""

import asyncio
import json
import re
from collections import deque
from contextlib import suppress
from typing import TYPE_CHECKING
from urllib.parse import quote
from uuid import uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .pair import PairError

if TYPE_CHECKING:
    from .pair import PairClient


class _Connect(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        # The bearer grant belongs only to the HTTPS origin from Pair.
        return exc


class _Subscription:
    def __init__(self, notebook: str):
        self.notebook = notebook
        self.identity = f"mcp_{uuid4().hex}"
        self.messages: deque[dict] = deque(maxlen=32)
        self.dropped = 0
        self.socket = None
        self.reader: asyncio.Task | None = None

    async def _event(self) -> tuple[str, dict]:
        frame = json.loads(await self.socket.recv())
        if not isinstance(frame, dict) or not isinstance(frame.get("data"), dict):
            raise TypeError("Invalid marimo event")
        return frame["event"], frame["data"]

    async def open(self, client: "PairClient", name: str):
        endpoint = client.url.replace("https://", "wss://", 1)
        endpoint += "/api/marimo/v1/notebooks/" + quote(self.notebook, safe="")
        headers = {
            "Authorization": client._http.headers["Authorization"],
            "Marimo-Attachment-Kind": "agent",
            "Marimo-Attachment-Identity": self.identity,
            "Marimo-Attachment-Name": name,
        }
        attachment_id = None
        try:
            async with asyncio.timeout(15):
                self.socket = await _Connect(
                    endpoint + "/events/ws?kinds=custom,attachment",
                    additional_headers=headers,
                    proxy=None,
                    close_timeout=2,
                )
                while True:
                    event, data = await self._event()
                    if event == "ready":
                        break
                    if event == "attachment":
                        item = data["attachment"]
                        if (
                            isinstance(item, dict)
                            and item.get("identity") == self.identity
                            and item.get("notebook_id") == self.notebook
                            and item.get("kind") == "agent"
                        ):
                            attachment_id = item.get("id")
                    elif event == "reset" or (
                        event == "attachment.removed"
                        and data.get("id") == attachment_id
                    ):
                        attachment_id = None
                if not isinstance(attachment_id, str) or not attachment_id:
                    raise ValueError("Missing attachment")
            self.reader = asyncio.create_task(self._receive(attachment_id))
        except (OSError, WebSocketException, KeyError, ValueError, TypeError):
            raise PairError(
                "Could not verify the inbox attachment. Check the Pair token and "
                "that the live editor supports marimo agent messaging."
            ) from None
        finally:
            if self.reader is None:
                await self._close_socket()

    async def _receive(self, attachment_id: str):
        try:
            while True:
                event, data = await self._event()
                if event == "reset" or (
                    event == "attachment.removed" and data.get("id") == attachment_id
                ):
                    return
                if event == "custom":
                    self._enqueue(data.get("custom"))
        except (OSError, WebSocketException, KeyError, ValueError, TypeError):
            # Preserve pending messages so the next poll can drain them.
            pass
        finally:
            await self._close_socket()

    def _enqueue(self, custom):
        if (
            not isinstance(custom, dict)
            or custom.get("type") != "marimo.agents.message.v1"
        ):
            return
        item = custom.get("data")
        if (
            not isinstance(item, dict)
            or "message" not in item
            or "to" not in item
            or item["to"] not in (None, self.identity)
        ):
            return
        sender = item.get("sender")
        if sender is not None and (
            not isinstance(sender, str)
            or len(sender) > 64
            or (sender and sender.splitlines() != [sender])
        ):
            return
        if len(self.messages) == self.messages.maxlen:
            self.dropped += 1
        self.messages.append(
            {"message": item["message"], "to": item["to"], "sender": sender}
        )

    async def _close_socket(self):
        if self.socket is not None:
            socket, self.socket = self.socket, None
            with suppress(OSError, WebSocketException):
                await socket.close()

    async def close(self):
        if self.reader is not None:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        await self._close_socket()


class Inbox:
    """One independently attached inbox per selected editor session."""

    def __init__(self, client: "PairClient"):
        self.client = client
        self._lock = asyncio.Lock()
        self._subscriptions: dict[str, _Subscription] = {}

    async def request(
        self, action: str, name: str | None, session_id: str | None
    ) -> dict:
        if action not in ("connect", "read", "disconnect"):
            raise PairError("Use connect, read or disconnect for the notebook inbox.")
        if name is None:
            name = "Molab MCP"
        if not re.fullmatch(r"[ -~]{1,256}", name) or not name.strip():
            raise PairError("Use a printable ASCII agent name of up to 256 characters.")
        async with self._lock:
            # Draining or closing an established subscription still works after
            # the notebook goes offline.
            if (
                action != "connect"
                and session_id is None
                and len(self._subscriptions) == 1
            ):
                session_id = next(iter(self._subscriptions))
            if action == "connect" or session_id not in self._subscriptions:
                session_id, metadata = await self.client.select_session(session_id)
            sub = self._subscriptions.get(session_id)
            if action == "connect":
                notebook = metadata.get("notebook_id")
                if not notebook or notebook in (".", ".."):
                    raise PairError("This editor does not provide a host notebook ID.")
                if sub is None or sub.notebook != notebook:
                    if sub is not None:
                        await sub.close()
                    sub = _Subscription(notebook)
                if sub.socket is None:
                    sub.reader = None
                    await sub.open(self.client, name)
                    self._subscriptions[session_id] = sub
            if sub is None:
                return {"status": "disconnected", "messages": [], "dropped": 0}
            if action == "disconnect":
                await sub.close()
                self._subscriptions.pop(session_id)
            result = {
                "session_id": session_id,
                "agent_id": sub.identity,
                "status": "connected" if sub.socket is not None else "disconnected",
            }
            if action != "connect":
                result.update(messages=list(sub.messages), dropped=sub.dropped)
                sub.messages.clear()
                sub.dropped = 0
            return result

    async def close(self):
        async with self._lock:
            await asyncio.gather(*(sub.close() for sub in self._subscriptions.values()))
            self._subscriptions.clear()
