import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.async_api import async_playwright

from marimo_mcp import discovery
from marimo_mcp.browser import HOME_URL, Browser
from marimo_mcp.lifecycle import LifecycleError

MIRROR = "/github/edu/material/blob/main/demo.py/wasm"
CARD = f"""
<article>
  <a href="{MIRROR}" aria-label="Open Demo in molab"></a>
  <a href="https://github.com/edu">Teacher</a>
  <h3>Demo</h3><p>Quantum mechanics</p>
  <button aria-label="Star Demo" aria-pressed="false">4</button>
</article>"""
ROWS = """
<table>
  <tr><td><a href="/notebooks/nb_one" aria-label="Open First"></a>
  <a title="First" href="/notebooks/nb_one">First</a>
  <button aria-label="Unstar First" aria-pressed="true">3</button></td></tr>
  <tr><td><a title="Second" href="/notebooks/nb_two">Second</a></td></tr>
</table>"""
COURSE = """
<article>
  <button aria-label="Open Quantum mechanics course" onclick="openCourse()"></button>
  <span>University of Toronto</span>
  <h3>Quantum mechanics</h3><p>PHY ·<br>1 notebook</p>
</article>"""
COLLECTIONS = f"""
<h1>Collections</h1>
<section aria-label="Curated collections">
  <article>
    <button aria-label="Open Learn SQL collection"></button>
    <h3>Learn SQL</h3><p>Data exploration</p><p>6 notebooks</p>
  </article>
</section>
<section aria-label="From the classroom">{COURSE}</section>
<script>
function openCourse() {{
    document.querySelector('main').innerHTML =
        `<h1>Quantum mechanics</h1><button>All collections</button>{CARD}`;
}}
</script>"""


@pytest.fixture
async def dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "_WAIT", 800)
    owner = Browser(tmp_path / "profile", headless=True)
    async with async_playwright() as pw:
        chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
        if not chrome and not Path(pw.chromium.executable_path).exists():
            pytest.skip("Install Chromium with playwright install chromium.")
        browser = await pw.chromium.launch(executable_path=chrome)
        page = await browser.new_page()
        views = {
            "public": f"<h1>Discover</h1><button>Sign In</button>{CARD}{CARD}{ROWS}",
            "collections": COLLECTIONS,
            "stars": f"<h1>Stars</h1>{ROWS}",
        }
        requests = []

        async def serve(route):
            url = urlsplit(route.request.url)
            requests.append(url.path)
            tab = parse_qs(url.query).get("tab", ["public"])[0]
            await route.fulfill(
                content_type="text/html; charset=utf-8",
                body=f"<main>{views[tab]}</main>",
            )

        await page.route("**/*", serve)
        await page.goto(HOME_URL)
        yield owner, page, views, requests
        await browser.close()


async def test_discovery_deduplicates_and_pages_grid_list_and_dense_rows(dashboard):
    owner, page, _, requests = dashboard
    first = await discovery.browse_notebooks(owner, page, limit=2)
    assert first["total"] == 3 and first["next_offset"] == 2
    mirror, starred = first["notebooks"]
    assert mirror["notebook_url"] == f"https://molab.marimo.io{MIRROR}"
    assert mirror["starred"] is False
    assert starred["id"] == "nb_one" and starred["starred"] is True
    last = await discovery.browse_notebooks(owner, page, offset=2)
    assert last["next_offset"] is None
    assert [n["title"] for n in last["notebooks"]] == ["Second"]
    assert set(requests) == {"/notebooks"}


async def test_query_matches_description_and_never_returns_external_urls(dashboard):
    owner, page, views, _ = dashboard
    views["public"] += CARD.replace(MIRROR, "https://example.org/notebooks/nb_fake")
    found = await discovery.browse_notebooks(owner, page, query=" QUANTUM ")
    assert [n["title"] for n in found["notebooks"]] == ["Demo"]


async def test_courses_and_collections_select_by_exact_title_without_launching(
    dashboard,
):
    owner, page, _, requests = dashboard
    courses = await discovery.browse_notebooks(owner, page, "courses", query="toronto")
    assert [c["title"] for c in courses["collections"]] == ["Quantum mechanics"]
    assert (
        courses["collections"][0]["details"]
        == "University of Toronto · PHY · 1 notebook"
    )
    curated = await discovery.browse_notebooks(owner, page, "collections")
    assert [c["title"] for c in curated["collections"]] == ["Learn SQL"]
    opened = await discovery.browse_notebooks(
        owner, page, "courses", collection="Quantum mechanics"
    )
    assert [n["title"] for n in opened["notebooks"]] == ["Demo"]
    assert set(requests) == {"/notebooks"}


async def test_unknown_or_duplicate_course_cannot_open_a_different_collection(
    dashboard,
):
    owner, page, views, _ = dashboard
    views["collections"] = COLLECTIONS.replace(COURSE, COURSE * 2)
    for title in ("Learn SQL", "Quantum mechanics"):
        with pytest.raises(LifecycleError) as error:
            await discovery.browse_notebooks(owner, page, "courses", collection=title)
        assert error.value.code == "collection_not_found"


async def test_stars_distinguishes_empty_signed_out_and_wrong_view(dashboard):
    owner, page, views, _ = dashboard
    stars = await discovery.browse_notebooks(owner, page, "stars")
    assert stars["count"] == 2
    views["stars"] = "<h1>Stars</h1><p>No stars yet</p>"
    empty = await discovery.browse_notebooks(owner, page, "stars")
    assert empty["notebooks"] == []
    views["stars"] = views["public"]
    with pytest.raises(LifecycleError) as error:
        await discovery.browse_notebooks(owner, page, "stars")
    assert error.value.code == "sign_in_required"
    views["stars"] = "<h1>Discover</h1>" + CARD
    with pytest.raises(LifecycleError) as error:
        await discovery.browse_notebooks(owner, page, "stars")
    assert error.value.code == "discovery_unavailable"


async def test_no_navigation_from_editor_or_on_invalid_input(dashboard):
    owner, page, _, requests = dashboard
    with pytest.raises(ValueError):
        await discovery.browse_notebooks(owner, page, "stars", collection="Demo")
    with pytest.raises(ValueError):
        await discovery.browse_notebooks(owner, page, limit=0)
    await page.goto(HOME_URL + "/nb_keep")
    with pytest.raises(LifecycleError) as error:
        await discovery.browse_notebooks(owner, page)
    assert error.value.code == "wrong_page"
    assert requests == ["/notebooks", "/notebooks/nb_keep"]
