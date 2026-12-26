"""Enumerate notebooks from the signed-in owner's Molab workspace."""

import re
from collections.abc import AsyncIterator
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

from playwright.async_api import Error as BrowserError
from playwright.async_api import Locator, Page, expect

from .browser import HOME_URL, Browser
from .existing import canonical_url, notebook_id
from .lifecycle import LifecycleError, _check_login

_WAIT = 8000
_ACTIONS = re.compile(r"^More actions for ")
_EMPTY = re.compile(r"^No notebooks (?:found|yet|match these filters)$", re.IGNORECASE)
_CAP = re.compile(r"Showing first [\d,.]+ notebooks", re.IGNORECASE)
_DASHBOARD = urlsplit(HOME_URL)
_UNRESOLVED = "One or more notebook IDs could not be confirmed in the workspace."
_RECORDS = """rows => rows.map(row => ({
    title: row.querySelector('button[aria-label^="More actions for "]')?.getAttribute('aria-label')?.slice(17)
        || row.querySelector('a[title]')?.getAttribute('title') || '',
    links: [...row.querySelectorAll('a[href]')].map(a => a.href),
    running: Boolean(row.querySelector('[title="Notebook is currently running"]')),
}))"""


def _is_dashboard(url: str) -> bool:
    parsed = urlsplit(url)
    return (
        parsed.scheme == _DASHBOARD.scheme
        and parsed.netloc == _DASHBOARD.netloc
        and parsed.path.rstrip("/") == _DASHBOARD.path
    )


def _owner_markers(page: Page) -> Locator:
    return (
        page.get_by_label("Search notebooks by name", exact=True)
        .or_(page.get_by_title("Notebooks currently running in a sandbox", exact=True))
        .or_(page.get_by_role("checkbox", name=re.compile(r"^Show untitled")))
    )


def _rows(page: Page) -> Locator:
    # Only notebook rows expose these per-notebook actions in the owner's table/grid.
    return page.locator("article, tr").filter(
        has=page.get_by_role("button", name=_ACTIONS)
    )


async def _settled(page: Page) -> None:
    await _check_login(page)
    try:
        markers = _owner_markers(page)
        await markers.first.wait_for(state="visible", timeout=_WAIT)
        if not _is_dashboard(page.url):
            raise LifecycleError("wrong_page", "Open the Molab notebooks dashboard.")
        result = (
            _rows(page)
            .or_(page.get_by_text(_EMPTY))
            .or_(page.get_by_role("button", name="Show untitled notebooks", exact=True))
        )
        await result.first.wait_for(state="visible", timeout=_WAIT)
    except BrowserError:
        await _check_login(page)
        raise LifecycleError(
            "dashboard_unavailable",
            "The owner's notebook list has not loaded. Open your workspace dashboard.",
        ) from None


async def workspace_pages(page: Page, query: str | None = None) -> AsyncIterator[None]:
    """Show the owner collection, then report its display cap after visible rows are read."""
    if not _is_dashboard(page.url):
        raise LifecycleError("wrong_page", "Open the Molab notebooks dashboard.")
    query = (query or "").strip()
    params = {"tab": "yours", "includeUntitled": "true"}
    if query:
        params["search"] = query
    actual = parse_qs(urlsplit(page.url).query)
    if actual != {key: [value] for key, value in params.items()}:
        await page.goto(
            f"{HOME_URL}?{urlencode(params)}",
            wait_until="domcontentloaded",
            timeout=20000,
        )
    await _settled(page)
    search = page.get_by_label("Search notebooks by name", exact=True)
    if await search.is_visible() and (await search.input_value()) != query:
        raise LifecycleError(
            "dashboard_unavailable",
            "Molab has not applied the requested workspace search.",
        )
    show = page.get_by_role("button", name="Show untitled notebooks", exact=True)
    include = page.get_by_role("checkbox", name=re.compile(r"^Show untitled"))
    if await include.is_visible() and not await include.is_checked():
        await include.check(timeout=_WAIT)
        await expect(include).to_be_checked(timeout=_WAIT)
    elif await show.is_visible():
        await show.click(timeout=_WAIT)
        await show.wait_for(state="hidden", timeout=_WAIT)
    await _settled(page)
    yield
    if await page.get_by_text(_CAP).first.is_visible():
        raise LifecycleError(
            "catalog_partial",
            "Molab limits the displayed results. Use a narrower notebook search.",
        )


async def _mirror_id(page: Page, row: Locator, source: str) -> str | None:
    button = row.get_by_role("button", name=_ACTIONS)
    if await button.count() != 1 or source not in await row.locator(
        "a[href]"
    ).evaluate_all("as => as.map(a => a.href)"):
        return None
    if await page.get_by_role("group", name="Runtime", exact=True).is_visible():
        return None
    try:
        await button.click(timeout=_WAIT)
        # Current Molab renders the row menu in a portal. Use its trigger's
        # aria-controls when available and require the Runtime group's /app link.
        controls = await button.get_attribute("aria-controls")
        menu = page.get_by_role("menu")
        if controls:
            menu = (
                page.locator(f'[id="{controls}"]')
                if re.fullmatch(r"[A-Za-z0-9_:.-]+", controls)
                else menu
            )
        group = menu.get_by_role("group", name="Runtime", exact=True)
        try:
            await group.wait_for(state="visible", timeout=2000)
        except BrowserError:
            return None
        app = group.locator("a[href]").filter(
            has_text=re.compile(r"^Run as app$", re.IGNORECASE)
        )
        if await app.count() != 1:
            return None
        target = urljoin(page.url, await app.get_attribute("href") or "")
        return notebook_id(target) if urlsplit(target).path.endswith("/app") else None
    finally:
        await page.keyboard.press("Escape")


async def list_notebooks(
    browser: Browser, page: Page, query: str | None = None
) -> dict:
    """Read owner notebook identities from their rows without opening a notebook or runtime."""
    records = []
    seen_ids: set[str] = set()
    issues = []
    try:
        async for _ in workspace_pages(page, query):
            rows = _rows(page)
            for index, item in enumerate(await rows.evaluate_all(_RECORDS)):
                ids = {
                    target for href in item["links"] if (target := notebook_id(href))
                }
                source = next(
                    (
                        h
                        for h in item["links"]
                        if urlsplit(h).netloc == _DASHBOARD.netloc
                        and urlsplit(h).path.startswith("/github/")
                    ),
                    None,
                )
                target = next(iter(ids)) if len(ids) == 1 else None
                if not ids and source:
                    target = await _mirror_id(page, rows.nth(index), source)
                if target and target in seen_ids:
                    continue
                entry = {
                    "id": target,
                    "title": item["title"] or "Untitled notebook",
                    "notebook_url": canonical_url(target) if target else None,
                }
                if source:
                    entry["source_url"] = source
                if item["running"]:
                    entry["status"] = "running"
                if target:
                    seen_ids.add(target)
                elif _UNRESOLVED not in issues:
                    issues.append(_UNRESOLVED)
                records.append(entry)
    except LifecycleError as exc:
        if exc.code != "catalog_partial" and not records:
            raise
        issues.append(str(exc))
    except (BrowserError, AssertionError):
        if not records:
            raise LifecycleError(
                "dashboard_unavailable",
                "The workspace notebook list could not be read. Inspect the dashboard and retry.",
            ) from None
        issues.append("The workspace changed before all notebook rows could be read.")
    result = {
        "dashboard_tab_id": browser.tab_id(page),
        "notebooks": records,
        "count": len(records),
        "complete": not issues,
    }
    if query:
        result["query"] = query.strip()
    if issues:
        result["detail"] = " ".join(issues)
    return result
