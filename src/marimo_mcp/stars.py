"""Set the star on a specific Molab card or notebook viewer."""

import re
from urllib.parse import urlsplit

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page

from .browser import display_url
from .catalog import _is_dashboard
from .existing import canonical_url, notebook_id
from .lifecycle import LifecycleError, _check_login

_WAIT = 8000
_STAR = re.compile(r"^(?:Un)?star\b", re.IGNORECASE)


def _target_url(notebook: str) -> str:
    if notebook.startswith("nb_"):
        return canonical_url(notebook)
    parts = urlsplit(notebook)
    if (
        not notebook.startswith("https://molab.marimo.io/")
        or not re.fullmatch(r"/[a-zA-Z0-9%_.~+/,=@()!-]+", parts.path)
        or notebook != display_url(notebook)
        or any(part in (".", "..") for part in parts.path.split("/"))
        or not (notebook_id(notebook) or parts.path.startswith("/github/"))
    ):
        raise ValueError(
            "Use the exact Molab notebook_url from molab_browse_notebooks."
        )
    return notebook


async def _control(page: Page, url: str) -> Locator:
    if _is_dashboard(page.url):
        path = urlsplit(url).path
        link = page.locator(f'a[href="{path}"], a[href="{url}"]')
        scope = page.locator("main article, main tr").filter(has=link)
    elif display_url(page.url) == url:
        scope = page.get_by_role("region", name="Notebook", exact=True)
    else:
        raise LifecycleError(
            "wrong_notebook", "Use the gallery tab or the selected notebook's viewer."
        )
    star = scope.get_by_role("button", name=_STAR)
    if await scope.count() != 1 or await star.count() != 1:
        raise LifecycleError(
            "star_unavailable",
            "Locate one matching notebook with a star in Grid or List view, or open its viewer.",
        )
    return star


async def set_star(page: Page, notebook: str, starred: bool) -> dict:
    """Apply an absolute state once. Optimistic changes can be rolled back by Molab."""
    url = _target_url(notebook)
    await _check_login(page)
    desired = str(starred).lower()
    result = {"notebook_url": url}
    submitted = False
    try:
        star = await _control(page, url)
        ready = star.and_(page.locator('button[aria-pressed]:not([aria-busy="true"])'))
        await ready.wait_for(timeout=_WAIT)
        current = await ready.get_attribute("aria-pressed", timeout=_WAIT)
        if current == desired:
            return {**result, "status": "unchanged", "starred": starred}
        if current not in ("true", "false") or not await ready.is_enabled():
            raise LifecycleError(
                "star_unavailable", "The star is unavailable in this view."
            )
        # Keep the state condition on the click itself in case another user action intervened.
        toggle = ready.and_(page.locator(f'button[aria-pressed="{current}"]'))
        await toggle.click(trial=True, timeout=_WAIT)
        submitted = True
        await toggle.click(timeout=_WAIT)
        saved = ready.and_(page.locator(f'button[aria-pressed="{desired}"]'))
        await saved.wait_for(timeout=_WAIT)
        if _is_dashboard(page.url) or display_url(page.url) == url:
            return {**result, "status": "updated", "starred": starred}
    except PlaywrightError:
        if not submitted:
            raise LifecycleError(
                "star_unavailable",
                "Wait for the star to finish loading and check the selected tab.",
            ) from None
    await _check_login(page)
    return {
        **result,
        "status": "star_unverified",
        "requested_starred": starred,
        "detail": "Check Stars or the viewer to confirm the change before retrying.",
    }
