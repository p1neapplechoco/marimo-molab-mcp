"""Stop one hosted sandbox through its notebook's Runtime menu on Molab."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit
from weakref import WeakKeyDictionary

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page, expect

from .browser import HOME_URL, Browser
from .catalog import workspace_pages
from .existing import notebook_id
from .lifecycle import LifecycleError

_ACTIONS = re.compile(r"^More actions for ")
_WAIT_MS = 8_000
# A retry after an ambiguous response must not send a second shutdown to a
# sandbox that might already have been replaced under the same notebook ID.
_PENDING: WeakKeyDictionary[Browser, set[str]] = WeakKeyDictionary()


def clear_pending_after_start(browser: Browser, notebook_id: str) -> None:
    """A verified new start supersedes an unacknowledged stop of the prior runtime."""
    if pending := _PENDING.get(browser):
        pending.discard(notebook_id)


def _link(path: str) -> str:
    return f'a[href="{path}"], a[href="https://molab.marimo.io{path}"]'


async def _open_runtime_menu(page: Page, notebook_id: str) -> tuple[Locator, Locator]:
    path = f"/notebooks/{notebook_id}"
    cards = page.locator("article, tr")
    # Prefer the full workspace. Its running badges also provide readiness
    # evidence when another notebook is active. Use ID search for a source
    # mirror or a notebook beyond the current dashboard's display limit.
    for query in (None, notebook_id):
        async for _ in workspace_pages(page, query=query):
            target = cards.filter(has=page.locator(_link(path)))
            if await target.count() > 1:
                raise LifecycleError(
                    "ambiguous_notebook",
                    "Multiple dashboard rows match this notebook ID.",
                )
            # Source-backed notebooks can link to the source view instead. Their
            # Runtime > Run as app link still identifies the persistent notebook.
            direct = await target.count() == 1
            if not direct and query is None:
                break
            candidates = (
                target
                if direct
                else cards.filter(has=page.get_by_role("button", name=_ACTIONS))
            )
            for row in await candidates.all():
                button = row.get_by_role("button", name=_ACTIONS)
                if await button.count() != 1:
                    continue
                await button.click(timeout=_WAIT_MS)
                group = page.get_by_role("group", name="Runtime", exact=True).filter(
                    has=page.locator(_link(path + "/app"))
                )
                if direct:
                    try:
                        await group.first.wait_for(timeout=_WAIT_MS)
                    except PlaywrightError:
                        pass
                if await group.count() == 1 and await group.is_visible():
                    return row, group
                await page.keyboard.press("Escape")
            if query is None:
                break
    raise LifecycleError(
        "notebook_unconfirmed",
        "Find the notebook in your workspace dashboard. Its Runtime menu must link to this notebook ID.",
    )


async def _observed_stopped(page: Page, row: Locator, group: Locator) -> bool:
    if await row.get_by_title("Notebook is currently running", exact=True).count():
        return False
    # Both the action and badge can be absent while the running list loads.
    # The Running filter shows a dot until the list resolves. In server-paged
    # views a nonzero count can arrive early; require a resolved badge too.
    count = page.get_by_title("Notebooks currently running in a sandbox", exact=True)
    try:
        await expect(count).to_have_text(
            re.compile(r"^Running\s*\d+$"), timeout=_WAIT_MS
        )
    except AssertionError:
        return False
    if (
        not await group.is_visible()
        or await row.get_by_title("Notebook is currently running", exact=True).count()
        or await group.get_by_role(
            "menuitem", name="Shutdown notebook", exact=True
        ).count()
    ):
        return False
    if re.fullmatch(r"Running\s*0", (await count.text_content() or "").strip()):
        return True
    if await page.get_by_title("Notebook is currently running", exact=True).count():
        return True
    # A server-side text search can still report the workspace-wide count.
    # Verify every active slot in the full workspace against its canonical
    # notebook ID. A missing, ambiguous or source-only link remains unknown.
    query = parse_qs(urlsplit(page.url).query).get("search", [])
    if len(query) != 1 or not re.fullmatch(r"nb_[A-Za-z0-9_-]+", query[0]):
        return False
    await page.keyboard.press("Escape")
    async for _ in workspace_pages(page):
        count = page.get_by_title(
            "Notebooks currently running in a sandbox", exact=True
        )
        try:
            await expect(count).to_have_text(
                re.compile(r"^Running\s*\d+$"), timeout=_WAIT_MS
            )
        except AssertionError:
            return False
        reported = re.fullmatch(
            r"Running\s*(\d+)", (await count.text_content() or "").strip()
        )
        if reported is None:
            return False
        total = int(reported[1])
        active = page.locator("article, tr").filter(
            has=page.get_by_title("Notebook is currently running", exact=True)
        )
        if total != await active.count():
            return False
        live_ids: set[str] = set()
        for card in await active.all():
            hrefs = await card.locator("a[href]").evaluate_all(
                "links => links.map(a => a.href)"
            )
            ids = {found for href in hrefs if (found := notebook_id(href))}
            if len(ids) != 1:
                return False
            live_ids.update(ids)
        return len(live_ids) == total and query[0] not in live_ids
    return False


async def _fresh_menu(page: Page, notebook_id: str) -> tuple[Locator, Locator]:
    # Reload only the dashboard, never the editor (opening it can launch compute).
    await page.reload(wait_until="domcontentloaded", timeout=15_000)
    return await _open_runtime_menu(page, notebook_id)


async def terminate_notebook(
    browser: Browser, page: Page, expected_id: str
) -> dict[str, str]:
    """Return stopped, already_stopped or termination_unverified for the exact notebook."""
    if not re.fullmatch(r"nb_[A-Za-z0-9_-]+", expected_id):
        raise LifecycleError(
            "invalid_notebook_id", "Supply a Molab notebook ID beginning with nb_."
        )
    actual_id = notebook_id(page.url)
    if actual_id:
        if actual_id != expected_id:
            raise LifecycleError(
                "wrong_notebook", "The editor URL and the requested notebook ID differ."
            )
        page = await browser.page(await browser.new_tab(HOME_URL))
    if (
        urlsplit(page.url)[:2] != ("https", "molab.marimo.io")
        or urlsplit(page.url).path.rstrip("/") != "/notebooks"
    ):
        raise LifecycleError(
            "wrong_page", "Open your Molab dashboard or the target notebook tab."
        )

    result = {"notebook_id": expected_id, "dashboard_tab_id": browser.tab_id(page)}
    pending = _PENDING.setdefault(browser, set())
    shutdown = "Shutdown notebook"
    try:
        # Refresh stale menus and the dashboard's server-provided running list.
        row, group = await _fresh_menu(page, expected_id)
        stop = group.get_by_role("menuitem", name=shutdown, exact=True)
        running = row.get_by_title("Notebook is currently running", exact=True)
        if not await stop.count():
            if not await _observed_stopped(page, row, group):
                raise LifecycleError(
                    "runtime_unknown",
                    "Molab has not confirmed the running state for this notebook.",
                )
            status = "stopped" if expected_id in pending else "already_stopped"
            pending.discard(expected_id)
            await page.keyboard.press("Escape")
            return {
                **result,
                "status": status,
                "detail": "Molab lists no running sandbox for this notebook.",
            }

        if expected_id not in pending:
            if await stop.count() != 1 or not await stop.is_enabled():
                raise LifecycleError(
                    "shutdown_unavailable",
                    "This notebook's shutdown action is unavailable.",
                )
            await stop.click(trial=True, timeout=_WAIT_MS)
            pending.add(expected_id)
            await stop.click(timeout=_WAIT_MS)
            # The published dashboard applies Shutdown notebook directly. If a
            # same-action confirmation appears, scope the button to that dialog.
            confirm = page.get_by_role(
                "alertdialog",
                name=re.compile(r"^Shut\s?down (?:this )?notebook\??$", re.IGNORECASE),
            )
            if await confirm.is_visible():
                text = await confirm.inner_text()
                if not re.search(
                    r"\b(?:delete|all notebooks|other notebooks)\b", text, re.IGNORECASE
                ):
                    submit = confirm.get_by_role(
                        "button",
                        name=re.compile(
                            r"^(?:Confirm shutdown|Shut\s?down(?: notebook)?)$",
                            re.IGNORECASE,
                        ),
                    )
                    if await submit.count() == 1:
                        await submit.click(timeout=_WAIT_MS)
            # First allow Molab's own dashboard update to finish. An absent or
            # hidden badge alone is not sufficient evidence after this wait.
            if await running.count():
                try:
                    await expect(running).not_to_be_visible(timeout=_WAIT_MS)
                except AssertionError:
                    pass
        row, group = await _fresh_menu(page, expected_id)
        if not await group.get_by_role(
            "menuitem", name=shutdown, exact=True
        ).count() and await _observed_stopped(page, row, group):
            pending.discard(expected_id)
            await page.keyboard.press("Escape")
            return {
                **result,
                "status": "stopped",
                "detail": "The refreshed Molab dashboard lists no running sandbox for this notebook.",
            }
    except LifecycleError:
        if expected_id not in pending:
            raise
    except PlaywrightError:
        if expected_id not in pending:
            raise LifecycleError(
                "dashboard_unavailable",
                "Inspect the Molab workspace dashboard and retry.",
            ) from None
    return {
        **result,
        "status": "termination_unverified",
        "detail": "Shutdown was requested. Retry to check the dashboard without submitting another request.",
    }
