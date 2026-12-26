import shutil
from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from marimo_mcp.browser import HOME_URL
from marimo_mcp.lifecycle import LifecycleError

MIRROR = "https://molab.marimo.io/github/org/repo/blob/main/demo.py/wasm"
BUTTON = """<button aria-pressed="false" aria-busy="false" aria-label="Star Demo"
    onclick="this.dataset.clicked = 'yes'; this.ariaPressed = String(this.ariaPressed !== 'true')">1</button>"""


@pytest.fixture
async def dashboard(monkeypatch):
    from marimo_mcp import stars

    monkeypatch.setattr(stars, "_WAIT", 600)
    async with async_playwright() as driver:
        chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
        if not chrome and not Path(driver.chromium.executable_path).exists():
            pytest.skip("Install Chromium with playwright install chromium.")
        chromium = await driver.chromium.launch(executable_path=chrome)
        page = await chromium.new_page()
        await page.route(
            "**/*",
            lambda route: route.fulfill(content_type="text/html", body="<main/>"),
        )
        await page.goto(HOME_URL + "?tab=public")
        await page.set_content(f"""<main>
            <article><a href="/notebooks/nb_one">Demo</a>{BUTTON}</article>
            <article><a href="{MIRROR}">Demo</a>{BUTTON}</article>
            <table><tr><td><a href="/notebooks/nb_two">Demo</a>{BUTTON}</td></tr></table>
            </main>""")
        yield page
        await chromium.close()


@pytest.mark.parametrize(
    ("notebook", "index"), [("nb_one", 0), (MIRROR, 1), ("nb_two", 2)]
)
async def test_star_targets_exact_card_and_is_idempotent(dashboard, notebook, index):
    from marimo_mcp.stars import set_star

    assert (await set_star(dashboard, notebook, True))["starred"] is True
    assert (await set_star(dashboard, notebook, True))["status"] == "unchanged"
    assert await dashboard.locator("[data-clicked]").count() == 1
    assert (
        await dashboard.locator("button").nth(index).get_attribute("aria-pressed")
        == "true"
    )
    assert (await set_star(dashboard, notebook, False))["starred"] is False


async def test_viewer_matches_url_and_limits_controls_to_its_toolbar(dashboard):
    from marimo_mcp.stars import set_star

    await dashboard.goto(MIRROR)
    await dashboard.set_content(
        f'{BUTTON}<section aria-label="Notebook">{BUTTON}</section>'
    )
    with pytest.raises(LifecycleError):
        await set_star(dashboard, "nb_other", True)
    assert (await set_star(dashboard, MIRROR, True))["status"] == "updated"
    assert await dashboard.locator("section [data-clicked]").count() == 1
    assert await dashboard.locator("[data-clicked]").count() == 1


async def test_ambiguous_card_or_invalid_target_never_clicks(dashboard):
    from marimo_mcp.stars import set_star

    await dashboard.locator("article").first.evaluate("e => e.after(e.cloneNode(true))")
    for target in (
        "nb_one",
        "nb_missing",
        "https://example.org/notebooks/nb_one",
        MIRROR + "?token=test",
        MIRROR + '"]',
        MIRROR + "/../x",
    ):
        with pytest.raises((LifecycleError, ValueError)):
            await set_star(dashboard, target, True)
    assert not await dashboard.locator("[data-clicked]").count()


async def test_unsettled_or_reverted_star_is_never_reported_as_saved(dashboard):
    from marimo_mcp.stars import set_star

    await dashboard.locator("button").first.evaluate("""button => {
        button.onclick = () => {
            button.ariaPressed = "true";
            button.ariaBusy = "true";
            setTimeout(() => { button.ariaPressed = "false"; button.ariaBusy = "false" }, 100);
        };
    }""")
    result = await set_star(dashboard, "nb_one", True)
    assert result["status"] == "star_unverified" and "starred" not in result


async def test_signed_out_star_requests_login_without_click(dashboard):
    from marimo_mcp.stars import set_star

    await dashboard.locator("main").evaluate(
        'e => e.insertAdjacentHTML("beforeend","<button>Sign In</button>")'
    )
    with pytest.raises(LifecycleError) as error:
        await set_star(dashboard, "nb_one", True)
    assert error.value.code == "sign_in_required"
    assert not await dashboard.locator("[data-clicked]").count()
