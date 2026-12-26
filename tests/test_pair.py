import asyncio
import contextlib
import io
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from marimo_mcp.pair import (
    PairClient,
    PairCredentialError,
    PairError,
    PairSessionError,
    validate_pair_url,
)

BASE = "https://my-runtime.sb.molab.run/pod"
TOKEN = "unit-test-token"
OLD = {"legacy": {"path": "/nb.py", "filename": "nb.py"}}
NEW = {
    "consumer-a": {**OLD["legacy"], "session_id": "stable-a", "notebook_id": "nb-a"},
    "consumer-b": {**OLD["legacy"], "session_id": "stable-b", "notebook_id": "nb-b"},
}


def sse(*events):
    body = "".join(
        f"event: {kind}\r\ndata: {json.dumps(data)}\r\n\r\n" for kind, data in events
    )
    return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})


DONE = ("done", {"success": True, "output": {"mimetype": "text/plain", "data": "3"}})


async def test_create_cell_exposes_id_with_console_output():
    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json=OLD)
        return sse(
            ("stdout", {"data": "hello\ncreated and ran cell 'RtYl'\nRtYl\n"}), DONE
        )

    client = PairClient(BASE, TOKEN, transport=httpx.MockTransport(handler))
    result = await client.cell("create", code="print('hello')", run=True)
    assert result["cell_id"] == "RtYl"
    await client.aclose()


@pytest.mark.parametrize(
    "url",
    [
        "http://pod.sb.molab.run",
        "https://molab.run.fake.test",
        "https://molab.marimo.io.test",
        "https://fake.molab.run:444",
        "https://molab.marimo.io/a?token=test",
        "https://molab.marimo.io@fake.test",
        "https://name:pass@pod.sb.molab.run",
        "https://pod.sb.molab.run/#fragment",
        "https://pod.sb.molab.run/a/../b",
        "https://pod.sb.molab.run/\nfoo",
        "https://fake.test\\@molab.marimo.io",
        "http://127.0.0.1:8080",
    ],
)
def test_pair_destination_rejects_unsafe_urls(url):
    with pytest.raises(PairError):
        validate_pair_url(url)


def test_pair_url_preserves_proxy_path():
    assert (
        validate_pair_url("https://Pod.SB.MOLAB.RUN:443/base/path/")
        == "https://pod.sb.molab.run/base/path"
    )
    assert validate_pair_url("https://molab.marimo.io/") == "https://molab.marimo.io"


@pytest.mark.parametrize(
    ("listing", "options", "header", "selected"),
    [
        (OLD, {}, "marimo-session-id", "legacy"),
        (NEW, {"notebook": "nb-b"}, "marimo-stable-session-id", "stable-b"),
        (NEW, {"session": "stable-a"}, "marimo-stable-session-id", "stable-a"),
        (NEW, {"session": "nb-a"}, "marimo-stable-session-id", "stable-a"),
        (NEW, {"session": "consumer-a"}, "marimo-stable-session-id", "stable-a"),
    ],
)
async def test_execute_selects_target_and_handles_sse(
    listing, options, header, selected
):
    posts = []

    def handle(request):
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        if request.url.path == "/pod/api/sessions":
            return httpx.Response(200, json=listing)
        assert request.url.path == "/pod/api/kernel/execute"
        assert request.headers[header] == selected
        code = json.loads(request.content)["code"]
        posts.append(code)
        return sse(("stdout", {"data": "first"}), ("stderr", {"data": "detail"}), DONE)

    client = PairClient(BASE, TOKEN, transport=httpx.MockTransport(handle), **options)
    assert list(await client.sessions()) == [selected]
    first, second = await asyncio.gather(client.execute("a"), client.execute("b"))
    assert (
        first
        == second
        == {
            "session_id": selected,
            "success": True,
            "stdout": "first",
            "stderr": "detail",
            "output": {"mimetype": "text/plain", "data": "3"},
            "truncated": False,
        }
    )
    assert posts == ["import marimo._code_mode as cm; help(cm)", "a", "b"]
    await client.aclose()


async def test_session_selector_never_widens_an_existing_grant():
    listing = {key: dict(value) for key, value in NEW.items()}
    listing["consumer-b"]["notebook_id"] = "stable-a"
    client = PairClient(
        BASE,
        TOKEN,
        session="stable-a",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=listing)),
    )
    assert list(await client.sessions()) == ["stable-a"]
    await client.aclose()


async def test_reconnect_and_selector_cannot_cross_notebooks():
    listing = NEW.copy()
    posts = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=listing)
        posts.append(request.headers["marimo-stable-session-id"])
        return sse(DONE)

    client = PairClient(
        BASE, TOKEN, notebook="nb-a", transport=httpx.MockTransport(handle)
    )
    with pytest.raises(PairSessionError, match="not active"):
        await client.execute("work()", "stable-b")
    await client.execute("work()")
    listing["reconnected"] = {**listing.pop("consumer-a"), "session_id": "stable-new"}
    await client.execute("more()")
    del listing["reconnected"]
    with pytest.raises(PairSessionError, match="No matching"):
        await client.execute("fail_closed()")
    assert posts == ["stable-a", "stable-a", "stable-new", "stable-new"]
    await client.aclose()


@pytest.mark.parametrize("status", [401, 403])
async def test_rejected_credential_is_distinct_from_a_stale_session(status):
    client = PairClient(
        BASE, TOKEN, transport=httpx.MockTransport(lambda _: httpx.Response(status))
    )
    with pytest.raises(PairCredentialError):
        await client.sessions()
    await client.aclose()


async def test_multiple_sessions_require_exact_id():
    client = PairClient(
        BASE,
        TOKEN,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=NEW)),
    )
    with pytest.raises(PairError, match="Multiple"):
        await client.execute("ignored")
    await client.aclose()


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text='event: stdout\ndata: {"data":"started"}\n\n'),
        httpx.Response(200, text='event: done\ndata: {"success":"false"}\n\n'),
        httpx.Response(200, text="event: done\ndata: broken\n\n"),
        httpx.Response(503, text=TOKEN),
        httpx.Response(302, headers={"Location": "https://third-party.test/"}),
    ],
)
async def test_partial_execution_is_not_retried_or_redirected(response):
    posts = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=OLD)
        posts.append(json.loads(request.content)["code"])
        return sse(DONE) if len(posts) == 1 else response

    client = PairClient(BASE, TOKEN, transport=httpx.MockTransport(handle))
    with pytest.raises(PairError) as exc:
        await client.execute("charge_once()")
    assert posts[-1] == "charge_once()" and len(posts) == 2
    assert TOKEN not in str(exc.value)
    await client.aclose()


async def test_redirection_during_discovery_never_follows_or_echoes_secret():
    hosts = []

    def handle(request):
        hosts.append(request.url.host)
        return httpx.Response(
            307, headers={"Location": f"https://third-party.test/{TOKEN}"}
        )

    client = PairClient(BASE, TOKEN, transport=httpx.MockTransport(handle))
    with pytest.raises(PairError, match="redirect") as exc:
        await client.sessions()
    assert hosts == ["my-runtime.sb.molab.run"]
    assert TOKEN not in str(exc.value)
    await client.aclose()


async def test_kernel_error_and_truncation_reach_caller():
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=OLD)
        if "help(cm)" in json.loads(request.content)["code"]:
            return sse(DONE)
        return sse(
            ("stdout", {"data": "x" * 100000}),
            ("stderr", {"data": "NameError"}),
            ("done", {"success": False, "output": None}),
        )

    client = PairClient(BASE, TOKEN, transport=httpx.MockTransport(handle))
    result = await client.execute("raise NameError")
    assert result["success"] is False and result["truncated"] is True
    assert len(result["stdout"]) == 65536 and result["stderr"] == "NameError"
    await client.aclose()


@pytest.mark.parametrize(
    ("summary", "status", "success"),
    [
        ("installed x", "applied", True),
        (
            "changes saved for x; restart the kernel to use them",
            "restart_required",
            True,
        ),
        ("failed to install x", "failed", False),
        ("", "unconfirmed", True),
    ],
)
async def test_package_manager_outcome_is_reported(summary, status, success):
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=OLD)
        return sse(("stdout", {"data": summary + "\n"}), DONE)

    client = PairClient(BASE, TOKEN, transport=httpx.MockTransport(handle))
    result = await client.package("add", "x")
    assert result["package_status"] == status
    assert result["success"] is success
    await client.aclose()


async def test_agent_messaging_only_publishes_to_a_connected_id(monkeypatch):
    agent = SimpleNamespace(id="p1_receiver", name="Claude Code")
    sent = []

    def send(message, *, to):
        sent.append((message, to))
        return "event-id"

    api = SimpleNamespace(list=lambda: [agent], send=send)
    monkeypatch.setitem(sys.modules, "marimo", SimpleNamespace(_agents=api))

    async def execute(code, session_id):
        assert session_id == "pinned"
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(code, {})  # noqa: S102 - exercise the generated scratchpad with fixture inputs.
        return {"success": True, "stdout": stream.getvalue()}

    client = PairClient(BASE, TOKEN)
    monkeypatch.setattr(client, "execute", execute)
    assert (await client.agents("pinned"))["agents"] == [vars(agent)]
    text = "result'\\n\nprint('literal')"
    result = await client.send_message("p1_receiver", text, "pinned")
    assert result["status"] == "published" and result["message_id"] == "event-id"
    assert (await client.send_message("missing", text, "pinned"))[
        "status"
    ] == "not_connected"
    assert sent == [(text, "p1_receiver")]
    monkeypatch.delattr(sys.modules["marimo"], "_agents")
    assert (await client.agents("pinned"))["status"] == "unsupported"
    await client.aclose()


async def test_incomplete_message_response_never_retries(monkeypatch):
    calls = []
    client = PairClient(BASE, TOKEN)

    async def execute(code, session_id):
        calls.append(code)
        return {"success": True, "stdout": "bad response"}

    monkeypatch.setattr(client, "execute", execute)
    with pytest.raises(PairError, match="confirm"):
        await client.send_message("p1_receiver", "job done")
    assert len(calls) == 1
    await client.aclose()
