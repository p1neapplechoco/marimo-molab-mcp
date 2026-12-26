"""Name one newly created notebook from the Molab editor header."""

from playwright.async_api import Error as BrowserError
from playwright.async_api import Page, expect

from .browser import Browser
from .existing import _check_identity, notebook_id
from .lifecycle import LifecycleError, _owner_editor

_WAIT = 15000


def validate_title(title: str) -> str:
    """Use the editor's trimmed title and HTML maxlength, measured in UTF-16 units."""
    if (
        not isinstance(title, str)
        or not title.strip()
        or any(c in title for c in "\r\n\0")
    ):
        raise ValueError("Use a nonempty, single-line notebook title.")
    title = title.strip()
    if len(title.encode("utf-16-le")) > 510:
        raise ValueError("Notebook titles must fit in 255 UTF-16 code units.")
    return title


async def rename_notebook(browser: Browser, page: Page, title: str) -> str:
    """Submit the inline rename once and verify the settled title on the same notebook."""
    title = validate_title(title)
    await _owner_editor(page)
    target = notebook_id(page.url)
    if target is None:
        raise LifecycleError(
            "wrong_notebook", "Open the notebook's editor before naming it."
        )
    _check_identity(page.url, target)
    header = page.get_by_role("banner")
    button = header.locator('h1 button[title="Rename notebook"]')
    field = header.get_by_role("textbox", name="Notebook name", exact=True)
    submitted = False
    try:
        await button.wait_for(timeout=_WAIT)
        await expect(button).to_be_enabled(timeout=_WAIT)
        _check_identity(page.url, target)
        if await button.inner_text(timeout=_WAIT) == title:
            return title
        await button.click(timeout=_WAIT)
        await field.fill(title, timeout=_WAIT)
        _check_identity(page.url, target)
        submitted = True
        await field.press("Enter", timeout=_WAIT)
        # The title changes optimistically while the server action disables the button.
        await expect(button).to_have_text(title, timeout=_WAIT)
        await expect(button).to_be_enabled(timeout=_WAIT)
        _check_identity(page.url, target)
        if await button.inner_text(timeout=_WAIT) == title:
            return title
    except (BrowserError, AssertionError):
        if not submitted:
            raise LifecycleError(
                "rename_unavailable", "Wait for the editor's Rename notebook control."
            ) from None
    raise LifecycleError(
        "rename_unverified",
        "Check the existing notebook's title before retrying the rename.",
    )
