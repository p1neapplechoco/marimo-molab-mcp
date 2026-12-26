import shutil
from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from marimo_mcp import existing
from marimo_mcp.browser import Browser
from marimo_mcp.lifecycle import LifecycleError

ID = "nb_MyTest"
NOTEBOOK = f"https://molab.marimo.io/notebooks/{ID}"
POD = "https://mytest.sb.molab.run/"
COMPUTE = '<header><button aria-label="Configure compute: 4 CPU, 32 GiB">Compute</button></header>'
LIVE = COMPUTE + f'<iframe src="{POD}"></iframe>'
MENU = '<button data-testid="notebook-menu-dropdown">Actions</button>'


@pytest.mark.parametrize(
    "source",
    [ID, NOTEBOOK, NOTEBOOK + "/slides/?embed=true#section", NOTEBOOK + "/app"],
)
def test_canonical_notebook(source):
    assert existing.canonical_url(source) == NOTEBOOK


@pytest.mark.parametrize(
    "source",
    [
        "nb_",
        NOTEBOOK + "/../nb_other",
        NOTEBOOK + "/fork",
        "https://molab.marimo.io/notebooks",
        "https://fake.example/notebooks/nb_MyTest",
        "https://user@molab.marimo.io/notebooks/nb_MyTest",
        "https://molab.marimo.io:8000/notebooks/nb_MyTest",
        "http://molab.marimo.io/notebooks/nb_MyTest",
        "javascript:alert(1)",
    ],
)
def test_rejects_unrelated_or_ambiguous_urls(source):
    with pytest.raises(ValueError):
        existing.canonical_url(source)


@pytest.fixture
async def editor(tmp_path, monkeypatch):
    monkeypatch.setattr(existing, "_TIMEOUT", 2)
    owner = Browser(tmp_path / "profile", headless=True)
    async with async_playwright() as pw:
        chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
        if not chrome and not Path(pw.chromium.executable_path).exists():
            pytest.skip("Install Chromium with playwright install chromium.")
        browser = await pw.chromium.launch(executable_path=chrome)
        ctx = await browser.new_context()
        pages = {POD: MENU, NOTEBOOK: LIVE}
        await ctx.route(
            "**/*",
            lambda r: r.fulfill(
                content_type="text/html", body=pages.get(r.request.url, "")
            ),
        )
        page = await ctx.new_page()
        try:
            yield owner, page, pages
        finally:
            await browser.close()


async def test_ready_requires_live_editor(editor, monkeypatch):
    owner, page, pages = editor
    pages[POD] = (
        '<button data-testid="notebook-menu-dropdown" disabled>Disconnected</button>'
    )
    await page.goto(NOTEBOOK)
    monkeypatch.setattr(existing, "_TIMEOUT", 0.4)
    with pytest.raises(LifecycleError) as exc:
        await existing.start_existing(owner, page, ID)
    assert exc.value.code == "start_pending"
    await (
        page.frame_locator("iframe")
        .locator("button")
        .evaluate("el => el.disabled = false")
    )
    assert await existing.start_existing(owner, page, ID) == page


@pytest.mark.parametrize("modal", [True, False])
async def test_reclaimed_notebook_relaunch(editor, modal):
    owner, page, pages = editor
    tag = 'div role="alertdialog" aria-label="Notebook stopped"' if modal else "div"
    pages[NOTEBOOK] = (
        LIVE
        + f"""
        <{tag} id="stopped">
            <h2>Notebook stopped</h2>
            <p>Your sandbox stopped responding and was reclaimed. Relaunch it to keep working.</p>
            <button onclick="location.reload()">Relaunch</button>
        </div>
    """
    )
    await page.goto(NOTEBOOK)
    pages[NOTEBOOK] = LIVE + "<script>window.relaunched=true</script>"
    assert await existing.start_existing(owner, page, ID) == page
    assert await page.evaluate("window.relaunched") is True


async def test_dismissing_stopped_modal_does_not_revive_stale_editor(
    editor, monkeypatch
):
    owner, page, pages = editor
    pages[NOTEBOOK] = (
        LIVE
        + """
        <div role="alertdialog" aria-label="Notebook stopped">
            <button onclick="this.parentElement.remove()">Relaunch</button>
        </div>
    """
    )
    await page.goto(NOTEBOOK)
    monkeypatch.setattr(existing, "_TIMEOUT", 0.6)
    with pytest.raises(LifecycleError) as exc:
        await existing.start_existing(owner, page, ID)
    assert exc.value.code == "start_pending"


@pytest.mark.parametrize(
    ("ui", "code"),
    [
        ("<button>Sign In</button>", "sign_in_required"),
        (
            '<button aria-label="View mode: Preview">Preview</button><button>Fork</button>',
            "read_only",
        ),
        ("<button>Save a copy</button>", "read_only"),
        ("<div>Unable to load notebook</div>", "editor_unavailable"),
    ],
)
async def test_rejects_viewers_and_errors(editor, ui, code):
    owner, page, pages = editor
    pages[NOTEBOOK] = ui
    await page.goto(NOTEBOOK)
    with pytest.raises(LifecycleError) as exc:
        await existing.start_existing(owner, page, ID)
    assert exc.value.code == code


@pytest.mark.parametrize("wrong_id", [False, True])
async def test_relaunch_popup_must_match(editor, wrong_id):
    owner, page, pages = editor
    destination = (NOTEBOOK.replace(ID, "nb_other") if wrong_id else NOTEBOOK) + "/edit"
    pages[destination] = LIVE
    pages[NOTEBOOK] = (
        COMPUTE
        + f"""<button onclick="window.open('{destination}')">Open editor</button>"""
    )
    await page.goto(NOTEBOOK)
    if wrong_id:
        with pytest.raises(LifecycleError) as exc:
            await existing.start_existing(owner, page, ID)
        assert exc.value.code == "wrong_notebook"
    else:
        resumed = await existing.start_existing(owner, page, ID)
        assert resumed.url == destination
        assert resumed != page


async def test_pending_start_is_never_submitted_twice(editor, monkeypatch):
    owner, page, pages = editor
    pages[NOTEBOOK] = (
        COMPUTE
        + '<button onclick="window.starts=(window.starts||0)+1">Start notebook</button>'
    )
    await page.goto(NOTEBOOK)
    monkeypatch.setattr(existing, "_TIMEOUT", 0.5)
    for _ in range(2):
        with pytest.raises(LifecycleError) as exc:
            await existing.start_existing(owner, page, ID)
        assert exc.value.code == "start_pending"
    assert await page.evaluate("window.starts") == 1


async def test_wrong_tab_or_link_never_clicked(editor):
    owner, page, pages = editor
    pages[NOTEBOOK] = COMPUTE + '<a href="/notebooks/nb_other">Open editor</a>'
    await page.goto(NOTEBOOK)
    for expected in ["nb_wrong", ID]:
        with pytest.raises(LifecycleError) as exc:
            await existing.start_existing(owner, page, expected)
        assert exc.value.code == "wrong_notebook"
        assert page.url == NOTEBOOK
