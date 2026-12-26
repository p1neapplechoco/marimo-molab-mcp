"""Browse Molab galleries without following notebook links or launching compute."""

import re
from typing import Literal
from urllib.parse import urlsplit

from playwright.async_api import Error as BrowserError
from playwright.async_api import Locator, Page

from .browser import HOME_URL, Browser, display_url
from .catalog import _is_dashboard
from .existing import notebook_id
from .lifecycle import LifecycleError, _check_login

Section = Literal["discover", "stars", "courses", "collections"]
_WAIT = 8000
_SECTIONS = {"courses": "From the classroom", "collections": "Curated collections"}
_TABS = {
    "discover": "public",
    "stars": "stars",
    "courses": "collections",
    "collections": "collections",
}
_EMPTY = re.compile(
    r"^(?:No (?:stars|starred notebooks|notebooks)|You (?:haven.t|have not) starred)\b",
    re.IGNORECASE,
)

# The grid has an overlay link and an h3. Dense mode has a title link only.
_CARDS = """rows => rows.map(row => {
    const link = row.querySelector('a[aria-label^="Open "]') || row.querySelector("a[title]");
    const star = row.querySelector('button[aria-label^="Star "], button[aria-label^="Unstar "]');
    return {
        title: row.querySelector('h3')?.innerText || row.querySelector('a[title]')?.title,
        url: link?.href,
        description: row.querySelector('p')?.innerText,
        starred: star?.getAttribute('aria-pressed'),
        text: row.innerText
    };
})"""


async def _notebooks(main: Locator, query: str) -> list[dict]:
    rows = main.locator("article, tr").filter(
        has=main.page.locator('a[aria-label^="Open "], a[title]')
    )
    await rows.or_(main.get_by_text(_EMPTY)).first.wait_for(timeout=_WAIT)
    results = {}
    for card in await rows.evaluate_all(_CARDS):
        if not card.get("url") or not card.get("title"):
            continue
        url = urlsplit(card["url"])
        target = notebook_id(card["url"])
        if url.scheme != "https" or url.netloc != "molab.marimo.io":
            continue
        if not target and not url.path.startswith("/github/"):
            continue
        link = display_url(card["url"])
        if query not in f"{card['text']} {link}".casefold() or link in results:
            continue
        entry = {"title": card["title"], "notebook_url": link}
        if target:
            entry["id"] = target
        if card.get("description"):
            entry["description"] = card["description"]
        if card.get("starred") in ("true", "false"):
            entry["starred"] = card["starred"] == "true"
        results[link] = entry
    return list(results.values())


async def _collections(
    main: Locator, section: Section, collection: str | None, query: str
) -> list[dict]:
    region = main.get_by_role("region", name=_SECTIONS[section], exact=True)
    cards = region.locator("article")
    await cards.first.wait_for(timeout=_WAIT)
    if collection:
        kind = "course" if section == "courses" else "collection"
        button = region.get_by_role(
            "button", name=f"Open {collection} {kind}", exact=True
        )
        if await button.count() != 1:
            raise LifecycleError(
                "collection_not_found",
                "Choose an exact, unique title from the selected section.",
            )
        await button.click(timeout=_WAIT)
        await main.get_by_role(
            "heading", name=collection, level=1, exact=True
        ).wait_for(timeout=_WAIT)
        return await _notebooks(main, query)
    data = await cards.evaluate_all("""cards => cards.map(card => ({
        title: card.querySelector('h3')?.innerText,
        text: card.innerText
    }))""")
    results = []
    for card in data:
        if not card.get("title") or query not in card["text"].casefold():
            continue
        # Course code and count may wrap separately around their middle dot.
        lines = (line.strip(" ·") for line in card["text"].splitlines())
        details = " · ".join(line for line in lines if line and line != card["title"])
        results.append({"title": card["title"], "details": details})
    return results


async def browse_notebooks(
    browser: Browser,
    page: Page,
    section: Section = "discover",
    query: str | None = None,
    collection: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    """Filter cards on a dashboard, optionally drilling into one course or collection."""
    if not _is_dashboard(page.url):
        raise LifecycleError("wrong_page", "Open the Molab dashboard to browse.")
    if section not in _TABS:
        raise ValueError("Choose discover, stars, courses or collections.")
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Set limit to 1–100 and offset to a nonnegative number.")
    if collection is not None:
        collection = collection.strip()
        if section not in _SECTIONS or not collection:
            raise ValueError("Use collection with an exact course or collection title.")
    search = (query or "").strip().casefold()
    tab = _TABS[section]
    try:
        await page.goto(
            f"{HOME_URL}?tab={tab}", wait_until="domcontentloaded", timeout=20000
        )
        if section == "stars":
            await _check_login(page)
        if not _is_dashboard(page.url):
            raise LifecycleError(
                "wrong_page", "Molab redirected away from the dashboard."
            )
        main = page.get_by_role("main")
        if section in _SECTIONS:
            entries = await _collections(main, section, collection, search)
        else:
            heading = "Discover" if section == "discover" else "Stars"
            await main.get_by_role(
                "heading", name=heading, level=1, exact=True
            ).wait_for(timeout=_WAIT)
            entries = await _notebooks(main, search)
    except BrowserError:
        if section == "stars":
            await _check_login(page)
        raise LifecycleError(
            "discovery_unavailable",
            "The selected Molab section has not loaded. Inspect the dashboard and retry.",
        ) from None
    key = "collections" if section in _SECTIONS and not collection else "notebooks"
    items = entries[offset : offset + limit]
    return {
        "dashboard_tab_id": browser.tab_id(page),
        "section": section,
        key: items,
        "count": len(items),
        "total": len(entries),
        "next_offset": offset + limit if offset + limit < len(entries) else None,
    }
