import asyncio
import json

import httpx
import pytest

from marimo_mcp.pair import PairClient, PairError


class Socket:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.closed = False
        self.ready = True

    async def __call__(self, url, **options):
        assert (
            url
            == "wss://pod.sb.molab.run/base/api/marimo/v1/notebooks/nb-test/events/ws?kinds=custom,attachment"
        )
        assert options["proxy"] is None
        headers = options["additional_headers"]
        assert headers["Authorization"] == "Bearer test-token"
        assert headers["Marimo-Attachment-Kind"] == "agent"
        self.identity = headers["Marimo-Attachment-Identity"]
        if self.ready:
            self.emit(
                "attachment",
                attachment={
                    "id": "att-test",
                    "kind": "agent",
                    "identity": self.identity,
                    "notebook_id": "nb-test",
                },
            )
        self.emit("ready")
        return self

    def emit(self, event, **data):
        self.queue.put_nowait(json.dumps({"event": event, "data": data}))

    def message(self, to, text):
        self.emit(
            "custom",
            custom={
                "type": "marimo.agents.message.v1",
                "data": {"to": to, "message": text},
            },
        )

    async def recv(self):
        return await self.queue.get()

    async def close(self):
        self.closed = True


@pytest.fixture
async def paired(monkeypatch):
    from marimo_mcp import inbox

    socket = Socket()
    monkeypatch.setattr(inbox, "_Connect", socket)
    sessions = {
        "one": {
            "path": None,
            "filename": None,
            "notebook_id": "nb-test",
            "session_id": "stable",
        }
    }
    client = PairClient(
        "https://pod.sb.molab.run/base",
        "test-token",
        notebook="nb-test",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=sessions)),
    )
    try:
        yield client, socket
    finally:
        await client.aclose()


async def test_subscription_pin_delivery_and_shutdown(paired):
    client, socket = paired
    with pytest.raises(PairError):
        await client.inbox("connect", session_id="other")
    result = await client.inbox("connect", name="Claude Code")
    assert result["status"] == "connected" and result["agent_id"] == socket.identity
    assert (await client.inbox("connect"))["agent_id"] == socket.identity
    socket.message("someone-else", "private")
    socket.message(None, {"x": "all"})
    socket.message(socket.identity, "selected")
    await asyncio.sleep(0)
    with pytest.raises(PairError):
        await client.inbox("read", session_id="other")
    read = await client.inbox("read")
    assert [item["message"] for item in read["messages"]] == [{"x": "all"}, "selected"]
    assert not (await client.inbox("read"))["messages"]
    assert (await client.inbox("disconnect"))["status"] == "disconnected"
    assert socket.closed


async def test_inbox_only_reports_verified_attachment(paired):
    client, socket = paired
    socket.ready = False
    with pytest.raises(PairError, match="attachment"):
        await client.inbox("connect")
    assert socket.closed


async def test_inbox_is_bounded_and_reports_disconnection(paired):
    client, socket = paired
    await client.inbox("connect")
    for i in range(40):
        socket.message(None, i)
    socket.emit("attachment.removed", id="att-test")
    await asyncio.sleep(0)
    read = await client.inbox("read")
    assert read["status"] == "disconnected"
    assert len(read["messages"]) == 32 and read["dropped"] == 8
    assert read["messages"][-1]["message"] == 39
    assert socket.closed


async def test_close_releases_inbox_and_rejects_header_injection(paired):
    client, socket = paired
    with pytest.raises(PairError):
        await client.inbox("connect", name="tool\r\nX-Test: header")
    await client.inbox("connect")
    await client.aclose()
    assert socket.closed
