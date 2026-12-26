"""Open a persistent editor for one existing Molab notebook."""

import asyncio
import re
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urljoin, urlsplit
from weakref import WeakKeyDictionary, WeakSet

from playwright.async_api import ElementHandle, Locator, Page
from playwright.async_api import Error as BrowserError

from .browser import Browser
from .lifecycle import LifecycleError, _check_login

_ID = r"nb_[A-Za-z0-9_-]+"
_ORIGIN = "https://molab.marimo.io"
_PATH = re.compile(
    rf"/notebooks/({_ID})(?:/(?:app|slides|wasm|preview|edit|server|code))?/?"
)
_TIMEOUT = 45
_COMPUTE = re.compile(
    r"^(?:Configure compute\b|Configure resources\b|Notebook specs\b|\d+\s*v?CPUs?\b)",
    re.IGNORECASE,
)
_START = re.compile(
    r"^(?:(?:Start|Resume|Reopen|Launch) notebook|Open (?:in )?editor)$", re.IGNORECASE
)


@dataclass
class _Attempt:
    notebook: str
    previous_pages: WeakSet[Page]
    stale_menu: ElementHandle | None


_PENDING: WeakKeyDictionary[Page, _Attempt] = WeakKeyDictionary()


def notebook_id(url: str) -> str | None:
    """Read the case-sensitive notebook ID from a supported Molab permalink."""
    if not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        return None
    try:
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or parts.hostname != "molab.marimo.io"
            or parts.port not in (None, 443)
            or parts.username is not None
        ):
            return None
    except ValueError:
        return None
    match = _PATH.fullmatch(parts.path)
    return match[1] if match else None


def canonical_url(notebook: str) -> str:
    """Use the owner's canonical notebook route, including for public view links."""
    target = (
        notebook
        if isinstance(notebook, str) and re.fullmatch(_ID, notebook)
        else notebook_id(notebook)
    )
    if target is None:
        raise ValueError(
            "Pass an nb_ notebook ID or an HTTPS molab.marimo.io/notebooks/ URL."
        )
    return f"{_ORIGIN}/notebooks/{target}"


def _check_identity(url: str, expected_id: str) -> None:
    if notebook_id(url) != expected_id:
        raise LifecycleError(
            "wrong_notebook", "The tab does not show the requested notebook ID."
        )
    if urlsplit(url).path.rstrip("/") not in {
        f"/notebooks/{expected_id}",
        f"/notebooks/{expected_id}/edit",
    }:
        raise LifecycleError(
            "read_only",
            "Open the canonical notebook URL to start its persistent editor.",
        )


def _compute(page: Page) -> Locator:
    return page.get_by_role("button", name=_COMPUTE).or_(
        page.get_by_title("Configure compute", exact=True)
    )


async def _editable_menu(browser: Browser, page: Page) -> Locator | None:
    if not await _compute(page).first.is_visible():
        return None
    for frame in browser.trusted_frames(page):
        if frame.parent_frame is not None:
            if frame.parent_frame != page.main_frame:
                continue
            if not await (await frame.frame_element()).is_visible():
                continue
        # marimo hides this control for a closed connection and disables it
        # while the kernel is connecting. Static previews lack the control.
        menu = frame.get_by_test_id("notebook-menu-dropdown").first
        if await menu.is_visible() and await menu.is_enabled():
            return menu
    return None


async def _relaunch_control(page: Page) -> Locator | None:
    # Reclaimed pods present either a modal above a stale editor or an error card.
    dialog = page.get_by_role("alertdialog", name="Notebook stopped", exact=True).or_(
        page.get_by_role("dialog", name="Notebook stopped", exact=True)
    )
    if await dialog.first.is_visible():
        return dialog.get_by_role("button", name="Relaunch", exact=True)
    stopped = page.get_by_text("Notebook stopped", exact=True)
    reclaimed = page.get_by_text(
        "Your sandbox stopped responding and was reclaimed. Relaunch it to keep working.",
        exact=True,
    )
    if await stopped.first.is_visible() and await reclaimed.first.is_visible():
        return page.get_by_role("button", name="Relaunch", exact=True)
    return None


async def _selected_page(
    browser: Browser, original: Page, expected_id: str
) -> Page | None:
    attempt = _PENDING.get(original)
    if attempt and attempt.notebook == expected_id:
        for candidate in browser.pages(original.context):
            if (
                candidate not in attempt.previous_pages
                and await candidate.opener() == original
            ):
                if candidate.url in ("", "about:blank"):
                    return None
                _check_identity(candidate.url, expected_id)
                return candidate
    return original


async def start_existing(browser: Browser, page: Page, expected_id: str) -> Page:
    """Wait for the owner's live editor, resuming a stopped instance at most once."""
    _check_identity(page.url, expected_id)
    previous = _PENDING.get(page)
    if previous and previous.notebook != expected_id:
        _PENDING.pop(page)
    deadline = monotonic() + _TIMEOUT
    while monotonic() < deadline:
        try:
            current = await _selected_page(browser, page, expected_id)
            if current is None:
                await asyncio.sleep(0.2)
                continue
            _check_identity(current.url, expected_id)
            await _check_login(current)
            # Shared Server mode can show a real marimo editor backed by a temporary
            # copy. The owner route has compute controls instead of a view-mode menu.
            viewer = current.get_by_role(
                "button", name=re.compile(r"^View mode:", re.IGNORECASE)
            ).or_(current.get_by_role("button", name="Save a copy", exact=True))
            if await viewer.first.is_visible():
                raise LifecycleError(
                    "read_only",
                    "This view offers a preview or temporary copy. Open the notebook in its owner's workspace.",
                )
            if await current.get_by_text(
                re.compile(
                    r"^(?:Unable to load notebook|Couldn.t start notebook|Notebook not found|Access denied)$",
                    re.IGNORECASE,
                )
            ).first.is_visible():
                _PENDING.pop(page, None)
                raise LifecycleError(
                    "editor_unavailable",
                    "Molab could not open this notebook. Inspect the message in its tab.",
                )
            control = await _relaunch_control(current)
            menu = await _editable_menu(browser, current)
            pending = _PENDING.get(page)
            if (
                pending is not None
                and pending.stale_menu is not None
                and current == page
            ):
                # Molab can show a stopped dialog over an otherwise enabled old
                # editor. Its Relaunch action reloads the document. Only accept
                # controls from a new runtime or a reconnected editor.
                try:
                    old_active = await pending.stale_menu.evaluate(
                        "e => e.isConnected && !e.matches(':disabled,[aria-disabled=true]')"
                    )
                except BrowserError:
                    old_active = False
                if old_active:
                    menu = None
                else:
                    pending.stale_menu = None
            if control is None:
                if menu is not None:
                    _check_identity(current.url, expected_id)
                    _PENDING.pop(page, None)
                    return current
                if await _compute(current).first.is_visible():
                    control = current.get_by_role("button", name=_START).or_(
                        current.get_by_role("link", name=_START)
                    )
            if (
                page not in _PENDING
                and control is not None
                and await control.first.is_visible()
            ):
                if await control.count() != 1:
                    raise LifecycleError(
                        "editor_unavailable",
                        "Molab shows multiple launch controls. Inspect the notebook tab.",
                    )
                href = await control.get_attribute("href")
                if href is not None:
                    _check_identity(urljoin(current.url, href), expected_id)
                if await control.is_enabled():
                    _check_identity(current.url, expected_id)
                    _PENDING[page] = _Attempt(
                        expected_id,
                        WeakSet(browser.pages(page.context)),
                        await menu.element_handle() if menu is not None else None,
                    )
                    await control.click(
                        timeout=min(5000, max(100, (deadline - monotonic()) * 1000))
                    )
        except BrowserError:
            # The iframe and top document may be replaced while a relaunch is in flight.
            if page.is_closed():
                raise LifecycleError(
                    "editor_unavailable", "The selected Molab tab closed."
                ) from None
        await asyncio.sleep(0.2)
    raise LifecycleError(
        "start_pending",
        "The persistent editor is not ready yet. Inspect the notebook tab and retry the same notebook to continue waiting.",
    )
