import shutil
from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from marimo_mcp import terminate, visibility
from marimo_mcp.browser import HOME_URL
from marimo_mcp.lifecycle import LifecycleError

_DASHBOARD = """
<input role="checkbox" aria-label="Show untitled" type="checkbox" checked>
<main></main>
<div role="menu" hidden>
    <div role="group" aria-label="Notebook management">
        <button role="menuitem" onclick="openSettings()">Settings</button>
    </div>
    <div role="group" aria-label="Runtime"><a>Run as app</a></div>
</div>
<dialog>
    <form aria-label="Edit details">
        <fieldset><legend>Discovery</legend>
            <label>Public<input type="radio" name="visibility" value="PUBLIC"></label>
            <label>Unlisted<input type="radio" name="visibility" value="UNLISTED"></label>
        </fieldset>
        <button type="submit" disabled>Save changes</button>
    </form>
</dialog>
<script>
const menu = document.querySelector('[role="menu"]');
const dialog = document.querySelector('dialog');
const form = document.querySelector('form');
const saveButton = form.querySelector('button');
let target;
for (const id of ['nb_A', 'nb_B']) {
    document.querySelector('main').insertAdjacentHTML('beforeend',
        '<article><a href="/notebooks/'+id+'">Same title</a><button '+
        'aria-label="More actions for Same title" onclick="openMenu(this)" data-id="'+id+'">…</button></article>');
}
function openMenu(button) {
    target = button.dataset.id;
    const link = localStorage.wrongMenu ? 'nb_other' : target;
    menu.querySelector('a').href = '/notebooks/'+link+'/app';
    menu.hidden = false;
}
function openSettings() {
    menu.hidden = true;
    form.elements.visibility.value = localStorage[target] || 'UNLISTED';
    saveButton.disabled = true;
    dialog.showModal();
}
form.onchange = () => saveButton.disabled = false;
form.onsubmit = event => {
    event.preventDefault();
    localStorage.saves = Number(localStorage.saves || 0) + 1;
    if (!localStorage.ignore) localStorage[target] = form.elements.visibility.value;
    saveButton.disabled = true;
    if (!localStorage.staysOpen) dialog.close();
};
</script>
"""


@pytest.fixture
async def dashboard(monkeypatch):
    monkeypatch.setattr(terminate, "_WAIT_MS", 500)
    monkeypatch.setattr(visibility, "_WAIT_MS", 700)
    async with async_playwright() as driver:
        chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
        if not chrome and not Path(driver.chromium.executable_path).exists():
            pytest.skip("Install Chromium with playwright install chromium.")
        browser = await driver.chromium.launch(executable_path=chrome)
        page = await browser.new_page()
        await page.route(
            "**/*",
            lambda route: route.fulfill(content_type="text/html", body=_DASHBOARD),
        )
        await page.goto(HOME_URL)
        yield page
        await browser.close()


async def test_read_and_noop_preserve_visibility(dashboard):
    read = await visibility.notebook_visibility(dashboard, HOME_URL + "/nb_B")
    assert read["visibility"] == "unlisted" and read["status"] == "current"
    result = await visibility.notebook_visibility(dashboard, "nb_B", "unlisted")
    assert result["status"] == "unchanged"
    assert await dashboard.evaluate("localStorage.saves") is None
    assert not await dashboard.get_by_role("dialog").is_visible()


@pytest.mark.parametrize("stays_open", [True, False])
async def test_change_only_target_and_verify_saved_value(dashboard, stays_open):
    if stays_open:
        await dashboard.evaluate("localStorage.staysOpen = 'yes'")
    for desired in ["public", "unlisted"]:
        result = await visibility.notebook_visibility(dashboard, "nb_B", desired)
        assert result["status"] == "updated" and result["visibility"] == desired
        assert await dashboard.evaluate("localStorage.nb_B") == desired.upper()
    assert await dashboard.evaluate("localStorage.nb_A") is None
    assert await dashboard.evaluate("localStorage.saves") == "2"


async def test_unverified_save_does_not_claim_public_or_resubmit(dashboard):
    await dashboard.evaluate("localStorage.ignore = 'yes'")
    result = await visibility.notebook_visibility(dashboard, "nb_B", "public")
    assert result["status"] == "visibility_unverified"
    assert "visibility" not in result
    assert await dashboard.evaluate("localStorage.saves") == "1"


async def test_wrong_runtime_menu_or_unknown_state_cannot_publish(dashboard):
    await dashboard.evaluate("localStorage.wrongMenu = 'yes'")
    with pytest.raises(LifecycleError, match="Runtime"):
        await visibility.notebook_visibility(dashboard, "nb_B", "public")
    await dashboard.evaluate(
        "delete localStorage.wrongMenu; localStorage.nb_B = 'PRIVATE'"
    )
    with pytest.raises(LifecycleError):
        await visibility.notebook_visibility(dashboard, "nb_B", "public")
    assert await dashboard.evaluate("localStorage.saves") is None


async def test_does_not_discard_or_save_an_open_settings_draft(dashboard):
    await dashboard.evaluate("target='nb_A'; openSettings()")
    await dashboard.get_by_role("radio", name="Public").check()
    with pytest.raises(LifecycleError):
        await visibility.notebook_visibility(dashboard, "nb_B", "public")
    assert await dashboard.get_by_role("radio", name="Public").is_checked()
    assert await dashboard.evaluate("localStorage.saves") is None
