import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.async_api import async_playwright

from marimo_mcp import catalog
from marimo_mcp.browser import HOME_URL, Browser
from marimo_mcp.lifecycle import LifecycleError


def card(title, href, *, extra="", running=False):
    badge = '<span title="Notebook is currently running"></span>' if running else ""
    return f"""<article><a title="{title}" href="{href}">{title}</a>{badge}
    <button aria-label="More actions for {title}" {extra}>...</button></article>"""


SEARCH = '<input aria-label="Search notebooks by name" value="{query}">'
INCLUDE = '<label><input id="include-untitled-notebooks" type="checkbox" checked>Show untitled (1)</label>'
EMPTY = "<p>No notebooks found</p>"
TWO = card("Alpha", "/notebooks/nb_one", running=True) + card(
    "Untitled notebook", "/notebooks/nb_two"
)
MIRROR = "/github/github.com/org/repo/blob/main/test.py"


@pytest.fixture
async def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_WAIT", 700)
    owner = Browser(tmp_path / "profile", headless=True)
    async with async_playwright() as pw:
        chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
        if not chrome and not Path(pw.chromium.executable_path).exists():
            pytest.skip("Install Chromium with playwright install chromium.")
        chromium = await pw.chromium.launch(executable_path=chrome)
        ctx = await chromium.new_context()
        state = {"content": TWO}
        urls = []

        async def handle(route):
            url = route.request.url
            urls.append(url)
            path = urlsplit(url)
            params = parse_qs(path.query)
            if path.path != "/notebooks":
                await route.abort()
                return
            if params.get("tab") == ["yours"]:
                ui = (
                    SEARCH.format(query=params.get("search", [""])[0])
                    + INCLUDE
                    + state["content"]
                )
            else:
                ui = "<h1>Discover</h1>" + card("Public", "/notebooks/nb_public")
            await route.fulfill(content_type="text/html", body=ui)

        await ctx.route("**/*", handle)
        page = await ctx.new_page()
        await page.goto(HOME_URL)
        yield owner, page, state, urls
        await chromium.close()


async def test_enumerates_untitled_and_search_without_opening_notebooks(workspace):
    owner, page, state, urls = workspace
    result = await catalog.list_notebooks(owner, page)
    assert result["complete"] is True
    assert result["count"] == 2
    assert [r["id"] for r in result["notebooks"]] == ["nb_one", "nb_two"]
    assert result["notebooks"][0]["status"] == "running"
    assert result["notebooks"][1]["title"] == "Untitled notebook"
    state["content"] = card("Alpha/ID ?", "/notebooks/nb_one")
    filtered = await catalog.list_notebooks(owner, page, "Alpha/ID ?")
    assert [r["id"] for r in filtered["notebooks"]] == ["nb_one"]
    assert all(urlsplit(u).path == "/notebooks" for u in urls)
    assert parse_qs(urlsplit(page.url).query) == {
        "tab": ["yours"],
        "includeUntitled": ["true"],
        "search": ["Alpha/ID ?"],
    }


@pytest.mark.parametrize(
    "empty", [EMPTY, "<span>No notebooks match these filters</span>"]
)
async def test_explicit_empty_and_cap(workspace, empty):
    owner, page, state, _ = workspace
    state["content"] = empty
    assert (await catalog.list_notebooks(owner, page))["notebooks"] == []
    state["content"] = (
        TWO + '<div role="alert"><h2>Showing first 1000 notebooks</h2></div>'
    )
    await page.reload()
    result = await catalog.list_notebooks(owner, page)
    assert result["count"] == 2
    assert not result["complete"]
    assert "narrower" in result["detail"]


async def test_mirror_id_comes_from_opened_row_menu(workspace):
    owner, page, state, urls = workspace
    state["content"] = (
        card("Alpha", "/notebooks/nb_one")
        + card(
            "Alpha",
            MIRROR,
            extra="""aria-controls="menu" onclick="document.querySelector('#menu').hidden=false" """,
        )
        + """
    <div id="menu" role="menu" hidden><div role="group" aria-label="Runtime">
        <a role="menuitem" href="/notebooks/nb_mirror/app">Run as app</a>
    </div></div>
    <script>document.addEventListener('keydown', e => {if(e.key === 'Escape') menu.hidden = true})</script>
    """
    )
    result = await catalog.list_notebooks(owner, page)
    assert result["complete"]
    assert [r["id"] for r in result["notebooks"]] == ["nb_one", "nb_mirror"]
    assert result["notebooks"][1]["source_url"].endswith(MIRROR)
    assert all(urlsplit(u).path == "/notebooks" for u in urls)
    assert not await page.locator("#menu").is_visible()


async def test_mirror_with_missing_id_is_reported(workspace):
    owner, page, state, _ = workspace
    state["content"] = card("Mirror", MIRROR)
    result = await catalog.list_notebooks(owner, page)
    assert not result["complete"]
    assert result["notebooks"][0]["title"] == "Mirror"
    assert result["notebooks"][0]["id"] is None


async def test_signed_out_discover_is_never_reported_as_an_empty_workspace(workspace):
    owner, page, _, _ = workspace
    await page.route(
        "**/*",
        lambda route: route.fulfill(
            content_type="text/html", body="<h1>Discover</h1><button>Sign In</button>"
        ),
    )
    with pytest.raises(LifecycleError) as error:
        await catalog.list_notebooks(owner, page)
    assert error.value.code == "sign_in_required"
