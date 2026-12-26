"""Read or change one owned notebook's Discovery setting in Molab."""

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page

from .existing import canonical_url
from .lifecycle import LifecycleError
from .terminate import _open_runtime_menu

_WAIT_MS = 8000
_OPTIONS = ("public", "unlisted")


async def _open_settings(page: Page, target: str) -> tuple[Locator, Locator, str]:
    if await page.get_by_role("dialog").count():
        raise LifecycleError(
            "dialog_open", "Finish the open dashboard dialog before checking Discovery."
        )
    _, runtime = await _open_runtime_menu(page, target)
    # A dashboard also contains artifacts. Require Settings in the same menu
    # as the Run as app link that identified this particular notebook.
    menu = page.get_by_role("menu").filter(has=runtime)
    management = menu.get_by_role("group", name="Notebook management", exact=True)
    await management.get_by_role("menuitem", name="Settings", exact=True).click(
        timeout=_WAIT_MS
    )
    form = page.get_by_role("dialog").get_by_role(
        "form", name="Edit details", exact=True
    )
    discovery = form.get_by_role("group", name="Discovery", exact=True)
    await discovery.wait_for(timeout=_WAIT_MS)
    save = form.get_by_role("button", name="Save changes", exact=True)
    selected = discovery.get_by_role("radio", checked=True)
    if (
        await selected.count() != 1
        or await save.count() != 1
        or await save.is_enabled()
    ):
        raise LifecycleError(
            "visibility_unknown", "Check the saved selection in the Discovery settings."
        )
    value = (await selected.input_value()).lower()
    if value not in _OPTIONS:
        raise LifecycleError(
            "visibility_unknown", "Molab shows an unfamiliar Discovery setting."
        )
    return discovery, save, value


async def notebook_visibility(
    page: Page, notebook: str, visibility: str | None = None
) -> dict[str, str]:
    """Inspect by default. Confirm a requested change by reopening the saved settings."""
    if visibility is not None and visibility not in _OPTIONS:
        raise ValueError("Choose public or unlisted for Discovery.")
    url = canonical_url(notebook)
    target = url.rsplit("/", 1)[-1]
    result = {"notebook_id": target, "notebook_url": url}
    submitted = False
    try:
        discovery, save, current = await _open_settings(page, target)
        if visibility is None or visibility == current:
            await page.keyboard.press("Escape")
            return {
                **result,
                "visibility": current,
                "status": "current" if visibility is None else "unchanged",
            }
        settings_url = page.url
        button = await save.element_handle(timeout=_WAIT_MS)
        option = discovery.get_by_role("radio", name=visibility.title(), exact=True)
        if await option.input_value(timeout=_WAIT_MS) != visibility.upper():
            raise LifecycleError(
                "visibility_unknown", "Molab's Discovery option and label disagree."
            )
        await option.check(timeout=_WAIT_MS)
        await button.click(trial=True, timeout=_WAIT_MS)
        submitted = True
        await button.click(timeout=_WAIT_MS)
        # Some editor versions keep the dialog open with the saved form disabled.
        await page.wait_for_function(
            """button => !button.isConnected ||
                (button.disabled && button.textContent.trim() === 'Save changes')""",
            arg=button,
            timeout=_WAIT_MS,
        )
        if page.url == settings_url:
            await page.reload(wait_until="domcontentloaded", timeout=15000)
            _, _, saved = await _open_settings(page, target)
            await page.keyboard.press("Escape")
            if saved == visibility:
                return {**result, "visibility": saved, "status": "updated"}
    except LifecycleError:
        if not submitted:
            raise
    except PlaywrightError:
        if not submitted:
            raise LifecycleError(
                "settings_unavailable",
                "Inspect Settings and the Discovery options in the notebook's dashboard menu.",
            ) from None
    return {
        **result,
        "status": "visibility_unverified",
        "requested_visibility": visibility,
        "detail": "Save was requested. Read the setting again before retrying.",
    }
