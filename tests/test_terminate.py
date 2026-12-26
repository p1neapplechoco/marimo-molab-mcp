import shutil
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.async_api import async_playwright

from marimo_mcp import terminate
from marimo_mcp.browser import Browser
from marimo_mcp.lifecycle import LifecycleError

DASHBOARD = "https://molab.marimo.io/notebooks"
# The fixture mirrors the public dashboard's article, trigger, Runtime group
# and running-count pill. Two notebooks share a title to stress ID selection.
DASH = """
<h1>Your notebooks</h1>
<label><input type="checkbox" id="include-untitled-notebooks" checked>Show untitled</label>
<button title="Notebooks currently running in a sandbox" id="count"></button>
<main><section aria-label="Notebooks grid"></section></main><div id="menu"></div>
<script>
const ids = ['nb_A', 'nb_B'];
const mode = localStorage.mode;
let openId = '';
function running(id) { return localStorage[id] !== 'stopped'; }
function render() {
 const search = new URL(location.href).searchParams.get('search');
 if(search==='nb_B') localStorage.targetSearchSeen='1';
 const visible = search ? ids.filter(id=>id===search) : (mode==='capped'?['nb_A']:ids);
 document.querySelector('section').innerHTML = visible.map(id => {
    const href = id==='nb_B' && mode==='mirror' ? '/github/user/example' : '/notebooks/'+id;
    const badge = running(id) && mode!=='loading' ? '<span title="Notebook is currently running">Running</span>' : '';
    return '<article><a href="'+href+'">same title</a>'+badge+'<button aria-label="More actions for same title" onclick="openMenu(this.dataset.id)" data-id="'+id+'">…</button></article>';
 }).join('');
 count.textContent = 'Running '+(mode==='loading'?'·':ids.filter(running).length);
}
function openMenu(id) {
 openId = id;
 const link = mode==='wrongMenu'?'nb_Other':id;
 const stop = running(id) && mode!=='loading' ? '<button role="menuitem" onclick="submit()">Shutdown notebook</button>' : '';
 menu.innerHTML='<div role="group" aria-label="Runtime"><a role="menuitem" href="/notebooks/'+link+'/app">Run as app</a>'+stop+'</div><button onclick="localStorage.deleted=1">Delete</button>';
}
function commit() {
 localStorage['requests_'+openId]=1+Number(localStorage['requests_'+openId]||0);
 if(mode!=='ignore') localStorage[openId]='stopped';
 menu.innerHTML=''; render();
}
function submit() {
 if(mode==='confirm') menu.innerHTML='<div role="alertdialog" aria-label="Shutdown notebook?"><p>Stop this notebook instance?</p><button onclick="commit()">Shutdown notebook</button></div>';
 else commit();
}
document.addEventListener('keydown', e=>{if(e.key==='Escape') menu.innerHTML=''});
render();
</script>
"""


@pytest.fixture
async def dashboard(tmp_path, monkeypatch):
    chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
    if chrome:
        monkeypatch.setenv("MARIMO_MCP_BROWSER_CHANNEL", "chrome")
    else:
        async with async_playwright() as driver:
            if not Path(driver.chromium.executable_path).exists():
                pytest.skip("Install Chromium with playwright install chromium.")
    monkeypatch.setattr(terminate, "_WAIT_MS", 700)
    browser = Browser(tmp_path / "browser", headless=True)
    context = await browser._start()

    async def route(request):
        body = (
            DASH
            if urlsplit(request.request.url).path == "/notebooks"
            else "<h1>Editor</h1>"
        )
        await request.fulfill(content_type="text/html; charset=utf-8", body=body)

    await context.route("**/*", route)
    try:
        yield browser, await browser.page(await browser.new_tab(DASHBOARD))
    finally:
        await browser.close()


@pytest.mark.parametrize("mode", ["plain", "confirm", "mirror"])
async def test_only_matched_notebook_stops_and_repeated_stop_is_inert(dashboard, mode):
    browser, page = dashboard
    await page.evaluate("mode=>localStorage.mode=mode", mode)
    result = await terminate.terminate_notebook(browser, page, "nb_B")
    assert result["status"] == "stopped"
    assert result["notebook_id"] == "nb_B"
    assert (await terminate.terminate_notebook(browser, page, "nb_B"))[
        "status"
    ] == "already_stopped"
    assert await page.evaluate("localStorage.requests_nb_B") == "1"
    assert await page.evaluate("localStorage.requests_nb_A") is None
    assert await page.evaluate("localStorage.deleted") is None
    assert await page.locator("a", has_text="same title").count() == 2


async def test_editor_tab_kept_open_and_id_mismatch_rejected(dashboard):
    browser, _ = dashboard
    editor = await browser.page(await browser.new_tab(DASHBOARD + "/nb_A"))
    with pytest.raises(LifecycleError) as err:
        await terminate.terminate_notebook(browser, editor, "nb_B")
    assert err.value.code == "wrong_notebook"
    result = await terminate.terminate_notebook(browser, editor, "nb_A")
    assert result["status"] == "stopped"
    assert result["dashboard_tab_id"] != browser.tab_id(editor)
    assert editor.url == DASHBOARD + "/nb_A"


async def test_unacknowledged_stop_does_not_resubmit(dashboard):
    browser, page = dashboard
    await page.evaluate("localStorage.mode='ignore'")
    for _ in range(2):
        assert (await terminate.terminate_notebook(browser, page, "nb_A"))[
            "status"
        ] == "termination_unverified"
    assert await page.evaluate("localStorage.requests_nb_A") == "1"
    await page.evaluate("localStorage.mode='plain'")
    terminate.clear_pending_after_start(browser, "nb_A")
    assert (await terminate.terminate_notebook(browser, page, "nb_A"))[
        "status"
    ] == "stopped"
    assert await page.evaluate("localStorage.requests_nb_A") == "2"


@pytest.mark.parametrize(
    "mode,code", [("wrongMenu", "notebook_unconfirmed"), ("loading", "runtime_unknown")]
)
async def test_unverified_state_or_id_cannot_stop_compute(dashboard, mode, code):
    browser, page = dashboard
    await page.evaluate("mode=>localStorage.mode=mode", mode)
    with pytest.raises(LifecycleError) as err:
        await terminate.terminate_notebook(browser, page, "nb_B")
    assert err.value.code == code
    assert await page.evaluate("localStorage.requests_nb_B") is None


async def test_id_query_finds_target_beyond_unfiltered_view(dashboard):
    browser, page = dashboard
    await page.evaluate("localStorage.mode='capped'")
    result = await terminate.terminate_notebook(browser, page, "nb_B")
    assert result["status"] == "stopped"
    assert await page.evaluate("localStorage.targetSearchSeen") == "1"
    assert await page.evaluate("localStorage.requests_nb_A") is None


async def test_target_stopped_when_another_workspace_notebook_is_running(dashboard):
    browser, page = dashboard
    await page.evaluate("localStorage.nb_B='stopped'")
    await page.goto(DASHBOARD + "?tab=yours&includeUntitled=true&search=nb_B")
    result = await terminate.terminate_notebook(browser, page, "nb_B")
    assert result["status"] == "already_stopped"
    assert await page.evaluate("localStorage.requests_nb_B") is None
    assert await page.evaluate("localStorage.requests_nb_A") is None
