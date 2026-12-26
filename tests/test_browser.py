import asyncio
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from playwright.async_api import Error, async_playwright
from pydantic import ValidationError

from marimo_mcp import existing, lifecycle
from marimo_mcp.browser import Browser, UIAction, UITarget

HOME = "https://molab.marimo.io/notebooks"
POD = "https://example.sb.molab.run/"
SSO = "https://example.org/sso?code=private-oauth-code"
HOME_HTML = f"""
<body>
    <label>Title <input id="title"></label>
    <button onclick="document.querySelector('output').textContent = document.querySelector('input').value">Save</button>
    <output></output>
    <button onclick="navigator.clipboard.writeText('pair-example')">Copy command</button>
    <button onclick="navigator.clipboard.writeText('https://molab.marimo.io/notebooks/example')">Copy link</button>
    <button onclick="window.confirm('Proceed?') && (this.textContent='Done')">Confirm</button>
    <input type="file" id="import">
    <a download="test.csv" href="data:text/csv;base64,YSxiCg==">Export</a>
    <iframe src="{POD}"></iframe>
    <iframe src="{SSO}"></iframe>
    <pre>marimo pair connect temporary-code</pre>
    <pre>MARIMO_TOKEN='bare-secret-value'</pre>
    <input name="apiToken" value="credential-in-plain-field">
    <a href="{SSO}" id="login">Sign in</a>
</body>
"""


@pytest.fixture
async def browser(tmp_path, monkeypatch):
    # Use a locally installed browser if available. The default setup installs
    # Playwright Chromium, which is also used in CI and distribution smoke tests.
    if shutil.which("google-chrome-stable") or shutil.which("google-chrome"):
        monkeypatch.setenv("MARIMO_MCP_BROWSER_CHANNEL", "chrome")
    else:
        async with async_playwright() as driver:
            if not Path(driver.chromium.executable_path).exists():
                pytest.skip(
                    "Browser integration requires 'playwright install chromium'."
                )
    b = Browser(tmp_path / "profile", workspace=tmp_path, headless=True)
    context = await b._start()

    async def fulfill(route):
        fixtures = {
            HOME: HOME_HTML,
            POD: "<button>Run cell</button>",
            SSO: "<p>private-identity</p>",
        }
        await route.fulfill(
            content_type="text/html", body=fixtures.get(route.request.url, "")
        )

    await context.route("**/*", fulfill)
    try:
        yield b
    finally:
        await b.close()


@pytest.mark.parametrize(
    "url",
    [
        "http://molab.marimo.io",
        "https://molab.marimo.io.attacker.example",
        "https://molab.marimo.io:8080/",
        "https://evil.example\\@molab.marimo.io",
        "https://u:p@molab.marimo.io",
        "https://some-other-molab.run",
        "file:///etc/hosts",
    ],
)
def test_rejects_untrusted_origins(url):
    assert not Browser.is_trusted(url)


def test_locator_validation():
    with pytest.raises(ValidationError):
        UITarget(role="button", label="other")
    with pytest.raises(ValidationError):
        UITarget(css="iframe >> internal:control=enter-frame")
    with pytest.raises(ValidationError):
        UIAction(kind="fill", target={"label": "Title"})


async def test_interact_snapshot_and_copy(browser):
    tid = await browser.new_tab(HOME)
    page = await browser.page(tid)
    await page.wait_for_load_state("load")
    snap = await browser.snapshot(tid)
    serialized = json.dumps(snap)
    assert "private-identity" not in serialized
    assert "private-oauth-code" not in serialized
    assert "temporary-code" not in serialized
    assert "bare-secret-value" not in serialized
    assert "credential-in-plain-field" not in serialized
    assert len(snap["frames"]) == 2
    assert "Run cell" in snap["frames"][1]["tree"]
    with pytest.raises(ValueError, match="trusted frame"):
        await browser.action(
            tid,
            UIAction(kind="press", value="Enter", target={"css": "iframe", "index": 1}),
        )
    await browser.action(
        tid, UIAction(kind="fill", target={"label": "Title"}, value="My notebook")
    )
    await browser.action(
        tid, UIAction(kind="click", target={"role": "button", "name": "Save"})
    )
    assert await page.locator("output").inner_text() == "My notebook"
    await browser.action(
        tid,
        UIAction(
            kind="click", target={"role": "button", "name": "Confirm"}, dialog="accept"
        ),
    )
    assert await page.get_by_text("Done").count() == 1
    assert (
        await browser.copy_from(page, page.get_by_role("button", name="Copy command"))
        == "pair-example"
    )
    assert (await browser.screenshot(tid)).startswith(b"\x89PNG")
    assert await browser.action(
        tid, UIAction(kind="copy", target={"text": "Copy link"})
    ) == {
        "text": "https://molab.marimo.io/notebooks/example",
    }
    await browser.action(tid, UIAction(kind="click", target={"text": "Sign in"}))
    with pytest.raises(ValueError, match="external"):
        await browser.snapshot(tid)
    assert await browser.tabs() == [{"tab_id": tid, "url": None, "state": "manual"}]
    await browser.close_tab(tid)
    assert await browser.tabs() == []


async def test_import_export_never_overwrites(browser):
    tid = await browser.new_tab()
    local = browser.workspace / "input.csv"
    local.write_text("one,two")
    await browser.action(
        tid, UIAction(kind="upload", target={"css": "#import"}, path=local.name)
    )
    page = await browser.page(tid)
    assert await page.locator("#import").evaluate("i => i.files[0].name") == local.name
    export = UIAction(
        kind="download", target={"role": "link", "name": "Export"}, path="output.csv"
    )
    await browser.action(tid, export)
    assert (browser.workspace / "output.csv").read_bytes() == b"a,b\n"
    with pytest.raises(ValueError, match="new filename"):
        await browser.action(tid, export)
    for name in (
        "../private.json",
        "profile/Cookies",
        "connections/credential.json",
        "bindings/kernel.json",
        "ipc/browser.sock",
    ):
        with pytest.raises(ValueError):
            await browser.action(
                tid, UIAction(kind="upload", target={"css": "#import"}, path=name)
            )


async def test_sessions_launch_only_one_context(tmp_path, monkeypatch):
    root = Browser(tmp_path / "profile", headless=True)
    a, b = root.session(tmp_path / "a"), root.session(tmp_path / "b")
    context = object()

    async def delayed_launch():
        await asyncio.sleep(0)
        return context

    launch = AsyncMock(side_effect=delayed_launch)
    monkeypatch.setattr(root, "_launch", launch)
    assert await asyncio.gather(a._start(), b._start()) == [context, context]
    launch.assert_awaited_once()


async def test_locked_profile_points_to_pair_and_keeps_diagnostics_private(tmp_path):
    root = Browser(tmp_path / "profile", headless=True)
    driver = AsyncMock()
    driver.chromium.launch_persistent_context.side_effect = Error(
        "Failed to create ProcessSingleton for private-info/SingletonLock"
    )
    root._driver = driver
    with pytest.raises(RuntimeError, match="list_connections.*reconnect_kernel") as exc:
        await root.session(tmp_path).tabs()
    assert "private-info" not in str(exc.value)
    driver.stop.assert_awaited_once()


async def test_sessions_share_login_but_keep_tabs_and_workspaces_private(browser):
    a = browser.session(browser.workspace / "a")
    b = browser.session(browser.workspace / "b")
    a_id, b_id = await asyncio.gather(a.new_tab(), b.new_tab())
    first, second = await a.page(a_id), await b.page(b_id)
    assert first != second
    assert first.context is second.context
    await first.evaluate("localStorage.setItem('test-user', 'signed-in')")
    assert await second.evaluate("localStorage.getItem('test-user')") == "signed-in"
    assert a._path("one") == browser.workspace / "a/one"
    assert b._path("one") == browser.workspace / "b/one"
    assert [t["tab_id"] for t in await a.tabs()] == [a_id]
    assert [t["tab_id"] for t in await b.tabs()] == [b_id]
    with pytest.raises(ValueError):
        await b.page(a_id)
    with pytest.raises(ValueError):
        b.tab_id(first)
    with pytest.raises(ValueError):
        await a.close_tab(b_id)
    await a.close()
    assert first.is_closed()
    assert not second.is_closed()
    assert await b.snapshot(b_id)
    await b.close()


async def test_session_does_not_adopt_another_sessions_blank_tab_or_popup(browser):
    a = browser.session(browser.workspace)
    b = browser.session(browser.workspace)
    first = await a.page(await a.new_tab())
    async with first.expect_popup() as pending:
        await first.evaluate("() => { window.open('about:blank') }")
    blank = await pending.value
    second = await b.page(await b.new_tab())
    assert blank != second and blank.url == "about:blank"
    await blank.goto(HOME + "/nb_other")
    assert len(await a.tabs()) == 2
    assert len(await b.tabs()) == 1
    assert await browser.tabs() == []
    with pytest.raises(ValueError):
        b.tab_id(blank)
    await b.close()
    assert not blank.is_closed()
    await a.close()
    assert blank.is_closed()


async def test_sessions_follow_only_their_own_editor_popups(browser, monkeypatch):
    monkeypatch.setattr(existing, "_TIMEOUT", 4)
    monkeypatch.setattr(lifecycle, "_TIMEOUT", 4000)
    a = browser.session(browser.workspace)
    b = browser.session(browser.workspace)
    dashboard = await a.page(await a.new_tab())
    editor = await b.page(await b.new_tab(HOME + "/nb_B"))
    await dashboard.set_content(
        f"""<button onclick="window.open('{HOME}/nb_A')">Create a notebook</button>"""
    )
    await editor.set_content(
        "<button>Configure compute</button>"
        f"""<button onclick="window.open('{HOME}/nb_B/edit')">Open editor</button>"""
    )
    await editor.context.route(
        "**/nb_B/edit",
        lambda r: r.fulfill(
            content_type="text/html",
            body="<button>Configure compute</button>"
            '<button data-testid="notebook-menu-dropdown">Actions</button>',
        ),
    )
    created, resumed = await asyncio.gather(
        lifecycle.create_notebook(a, dashboard),
        existing.start_existing(b, editor, "nb_B"),
    )
    assert created.url == HOME + "/nb_A"
    assert resumed.url == HOME + "/nb_B/edit"
    assert {t["url"] for t in await a.tabs()} == {dashboard.url, created.url}
    assert {t["url"] for t in await b.tabs()} == {editor.url, resumed.url}
    await a.close()
    assert not resumed.is_closed()
    await b.close()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux display detection"
)
def test_stdio_keeps_profile_available_without_a_display(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert Browser().headless
    monkeypatch.setenv("DISPLAY", ":0")
    assert not Browser().headless
