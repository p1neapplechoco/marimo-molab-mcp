import shutil
from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from marimo_mcp import naming
from marimo_mcp.browser import Browser
from marimo_mcp.lifecycle import LifecycleError

EDITOR = "https://molab.marimo.io/notebooks/nb_demo"
HEADER = """
<header>
  <h1><button title="Rename notebook">Untitled notebook</button></h1>
  <input hidden aria-label="Notebook name" maxlength="255" />
</header>
<script>
  const button = document.querySelector("button"), field = document.querySelector("input");
  window.writes = 0;
  button.onclick = () => {
    button.hidden = true; field.hidden = false; field.value = button.textContent;
  };
  field.onkeydown = e => {
    if (e.key !== "Enter") return;
    window.writes++;
    const old = button.textContent;
    button.textContent = field.value;
    button.hidden = false; field.hidden = true; button.disabled = true;
    setTimeout(() => {
      if (window.revert) button.textContent = old;
      button.disabled = false;
    }, 100);
  };
</script>
"""


@pytest.fixture
async def editor(tmp_path, monkeypatch):
    monkeypatch.setattr(naming, "_WAIT", 800)
    owner = Browser(tmp_path / "profile", headless=True)
    async with async_playwright() as pw:
        chrome = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
        if not chrome and not Path(pw.chromium.executable_path).exists():
            pytest.skip("Install Chromium with playwright install chromium.")
        chromium = await pw.chromium.launch(executable_path=chrome)
        page = await chromium.new_page()
        await page.route(
            "**/*", lambda route: route.fulfill(content_type="text/html", body=HEADER)
        )
        await page.goto(EDITOR)
        yield owner, page
        await chromium.close()


@pytest.mark.parametrize("title", [" ", "line\nbreak", "🐧" * 128, "a" * 256])
def test_invalid_titles_rejected_before_creation(title):
    with pytest.raises(ValueError):
        naming.validate_title(title)


async def test_verified_rename_waits_for_pending_update_and_is_idempotent(editor):
    owner, page = editor
    for _ in range(2):
        assert await naming.rename_notebook(owner, page, "  Exp240 🐧  ") == "Exp240 🐧"
    assert await page.get_by_title("Rename notebook").is_enabled()
    assert await page.evaluate("window.writes") == 1


async def test_reverted_optimistic_title_is_not_confirmation(editor):
    owner, page = editor
    await page.evaluate("window.revert=true")
    with pytest.raises(LifecycleError) as error:
        await naming.rename_notebook(owner, page, "Exp240")
    assert error.value.code == "rename_unverified"
    assert await page.evaluate("window.writes") == 1


async def test_preview_cannot_be_renamed(editor):
    owner, page = editor
    await page.goto(EDITOR + "/preview")
    with pytest.raises(LifecycleError):
        await naming.rename_notebook(owner, page, "Exp240")
    assert await page.evaluate("window.writes") == 0
