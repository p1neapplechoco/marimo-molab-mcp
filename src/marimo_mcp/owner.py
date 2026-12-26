"""Tools registered only for the Molab workspace owner."""

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.tools import ToolManager
from playwright.async_api import Page

from . import catalog, discovery, existing, lifecycle, stars, terminate
from . import visibility as visibility_module
from .browser import HOME_URL, Browser, UIAction, display_url
from .connections import Connections, save_connection
from .gpu import gpu_status

if TYPE_CHECKING:
    from .broker import BrowserClient


def register_owner(
    server: FastMCP | ToolManager,
    browser: Browser,
    connections: Connections,
    state_dir: Path,
    proxy: "BrowserClient | None" = None,
):
    def ui_tool(fn):
        registered = proxy.forward(fn) if proxy else fn
        server.add_tool(registered)
        return registered

    def check_target(page, target: str | None) -> None:
        if target and existing.notebook_id(page.url) != target:
            raise lifecycle.LifecycleError(
                "wrong_notebook",
                "The editor navigated away from the selected notebook.",
            )

    async def pair_page(page, target: str | None = None) -> dict[str, Any]:
        check_target(page, target)
        grant = await lifecycle.issue_pair_token(browser, page)
        check_target(page, target)
        try:
            return save_connection(
                state_dir, grant, molab_id=existing.notebook_id(page.url)
            )
        except (ValueError, OSError, TypeError) as exc:
            raise lifecycle.LifecycleError(
                "pair_save_failed",
                f"Could not save the private Pair file. Check the owner state directory and Pair fields. {exc}",
            ) from None

    async def dashboard_tab() -> str:
        for tab in await browser.tabs():
            if (tab["url"] or "").rstrip("/") == HOME_URL:
                return tab["tab_id"]
        return await browser.new_tab(HOME_URL)

    async def select_tab(
        tab_id: str | None, notebook: str | None, *, stopping: bool = False
    ):
        url = existing.canonical_url(notebook) if notebook is not None else None
        requested_id = existing.notebook_id(url) if url else None
        if stopping and not (tab_id or requested_id):
            raise ValueError(
                "Specify the notebook URL, notebook ID or its open tab_id."
            )
        if tab_id is None and stopping:
            # Opening a stopped editor may launch compute. Use the dashboard to stop by ID.
            tab_id = await dashboard_tab()
        elif tab_id is None and requested_id:
            matches = [
                t["tab_id"]
                for t in await browser.tabs()
                if (t["url"] or "").rstrip("/") in (url, f"{url}/edit")
            ]
            if len(matches) > 1:
                raise ValueError(
                    "Multiple editor tabs show this notebook. Select a tab_id from molab_tabs."
                )
            if matches:
                tab_id = matches[0]
        if tab_id is None:
            tab_id = await browser.new_tab(url)
        page = await browser.page(tab_id)
        actual_id = existing.notebook_id(page.url)
        on_dashboard = display_url(page.url).rstrip("/") == HOME_URL
        if requested_id and actual_id != requested_id and not on_dashboard:
            raise ValueError(
                f"The selected tab does not show the requested notebook. Inspect tab {tab_id}."
            )
        if stopping and not (requested_id or actual_id):
            raise ValueError(
                "Select a notebook tab, or supply its notebook ID with a dashboard tab."
            )
        target_id = requested_id or actual_id
        if not stopping and target_id:
            # A dashboard tab with a target, or an app/slides tab, may need its own editor.
            canonical = existing.canonical_url(target_id)
            if display_url(page.url).rstrip("/") not in (
                canonical,
                f"{canonical}/edit",
            ):
                page = await browser.page(await browser.new_tab(canonical))
        return page, target_id

    @ui_tool
    async def molab_open(url: str | None = None) -> dict[str, Any]:
        """Open the Molab dashboard or a notebook URL. Complete sign-in in the browser window."""
        async with browser.lock:
            return {"tab_id": await browser.new_tab(url)}

    @ui_tool
    async def molab_tabs() -> list[dict[str, Any]]:
        """List this client's Molab tabs and editor popups. Other clients have separate tabs."""
        async with browser.lock:
            return await browser.tabs()

    async def on_tab(
        tab_id: str | None, operation: Callable[[Page], Awaitable[dict]]
    ) -> dict[str, Any]:
        async with browser.lock:
            current = tab_id if tab_id is not None else await dashboard_tab()
            try:
                data = await operation(await browser.page(current))
                return {"tab_id": current, **data}
            except lifecycle.LifecycleError as exc:
                return {
                    "tab_id": current,
                    "status": "incomplete",
                    "complete": False,
                    "code": exc.code,
                    "detail": str(exc),
                    "next_tool": "molab_snapshot",
                }

    @ui_tool
    async def molab_list_notebooks(
        tab_id: str | None = None, query: str | None = None
    ) -> dict[str, Any]:
        """List saved notebooks in the signed-in workspace, including those without a running editor.

        Pass a dashboard tab or omit tab_id. Optionally filter by name with query. Use the returned IDs with
        molab_init_notebook or molab_terminate_notebook.
        """
        return await on_tab(
            tab_id, lambda page: catalog.list_notebooks(browser, page, query=query)
        )

    @ui_tool
    async def molab_browse_notebooks(
        section: discovery.Section = "discover",
        query: str | None = None,
        collection: str | None = None,
        limit: int = 50,
        offset: int = 0,
        tab_id: str | None = None,
    ) -> dict[str, Any]:
        """Browse Discover, Stars, university courses or curated collections without starting a runtime.

        For courses or collections, pass a returned title as collection to list its notebooks.
        Use limit (1–100) and next_offset for paging. Use molab_open with notebook_url to view.
        """
        return await on_tab(
            tab_id,
            lambda page: discovery.browse_notebooks(
                browser, page, section, query, collection, limit, offset
            ),
        )

    @ui_tool
    async def molab_star_notebook(
        tab_id: str, notebook: str, starred: bool
    ) -> dict[str, Any]:
        """Set or remove a star using the tab_id and exact notebook_url from molab_browse_notebooks.

        A matching open viewer tab also works. Starring recommends the notebook for Discover.
        """
        return await on_tab(
            tab_id, lambda page: stars.set_star(page, notebook, starred)
        )

    @ui_tool
    async def molab_notebook_visibility(
        notebook: str,
        visibility: Literal["public", "unlisted"] | None = None,
        tab_id: str | None = None,
    ) -> dict[str, Any]:
        """Read Discovery for an owned notebook by ID or URL. Omit visibility to only inspect.

        Set public only if the user wants the notebook eligible for Discover. Unlisted hides it
        from discovery. Anyone with its link can view it in either mode. Use a dashboard tab.
        """
        return await on_tab(
            tab_id,
            lambda page: visibility_module.notebook_visibility(
                page, notebook, visibility
            ),
        )

    @ui_tool
    async def molab_snapshot(tab_id: str) -> dict[str, Any]:
        """Read visible controls and frames. Refresh after navigation or changes to a menu."""
        async with browser.lock:
            return await browser.snapshot(tab_id)

    @ui_tool
    async def molab_action(tab_id: str, action: UIAction) -> dict[str, Any]:
        """Interact with a visible Molab control, editor, file dialog or canvas using its frame and target."""
        async with browser.lock:
            return await browser.action(tab_id, action)

    @ui_tool
    async def molab_screenshot(tab_id: str) -> Image:
        """Capture the notebook UI for visual controls and coordinate-based actions."""
        async with browser.lock:
            return Image(data=await browser.screenshot(tab_id), format="png")

    @ui_tool
    async def molab_close_tab(tab_id: str) -> dict[str, Any]:
        """Close the selected browser tab. This may disconnect its live editor session."""
        async with browser.lock:
            await browser.close_tab(tab_id)
            return {"closed": tab_id}

    @ui_tool
    async def molab_attach_gpu(tab_id: str) -> dict[str, Any]:
        """Select GPU compute and apply the Molab restart. Inspect notebook_gpu_status after pairing."""
        async with browser.lock:
            result = await lifecycle.ensure_gpu(browser, await browser.page(tab_id))
            return {"tab_id": tab_id, **result}

    @ui_tool
    async def configure_compute(
        tab_id: str,
        gpu: bool | None = None,
        cpu: int | None = None,
        ram_gb: int | None = None,
    ) -> dict[str, Any]:
        """Read compute or apply CPU cores, RAM in GiB and RTX Pro 6000 (true) or CPU only (false).

        Omit all resource fields to inspect. Applying changes can restart the runtime and lose
        in-memory work. Pair the editor again after a restart.
        """
        return await on_tab(
            tab_id,
            lambda page: lifecycle.configure_compute(browser, page, gpu, cpu, ram_gb),
        )

    @ui_tool
    async def molab_pair_agent(tab_id: str) -> dict[str, Any]:
        """Obtain the editor's Pair credential. Returns a private connection file and its local ID."""
        async with browser.lock:
            return {"tab_id": tab_id, **await pair_page(await browser.page(tab_id))}

    @ui_tool
    async def molab_terminate_notebook(
        tab_id: str | None = None,
        notebook: str | None = None,
    ) -> dict[str, Any]:
        """Stop the target notebook's cloud runtime. Its in-memory state will be lost.

        Select an open notebook tab or pass its nb_ ID or Molab URL. The saved notebook
        can be initialized again with molab_init_notebook.
        """
        async with browser.lock:
            page, target = await select_tab(tab_id, notebook, stopping=True)
            result = {
                "tab_id": browser.tab_id(page),
                "notebook_url": existing.canonical_url(target),
            }
            try:
                return {
                    **result,
                    **await terminate.terminate_notebook(browser, page, target),
                }
            except lifecycle.LifecycleError as exc:
                return {
                    **result,
                    "status": "incomplete",
                    "stage": "terminate",
                    "code": exc.code,
                    "detail": str(exc),
                    "next_tool": "molab_snapshot",
                }

    @ui_tool
    async def molab_init_notebook(
        tab_id: str | None = None,
        gpu: bool = True,
        pair: bool = True,
        notebook: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Start an existing notebook by Molab URL, nb_ ID or notebook tab, or create one from the dashboard.

        With notebook set, only that existing notebook may be started or paired.

        GPU and Pair are enabled by default. GPU selection can restart the kernel.
        On partial completion reuse the returned tab_id and the indicated next tool.
        """
        if title is not None:
            from .naming import rename_notebook, validate_title

            title = validate_title(title)
        async with browser.lock:
            page, target = await select_tab(tab_id, notebook)
            result = {"tab_id": browser.tab_id(page)}
            stage = "start" if target else "create"
            try:
                if target:
                    result["notebook_url"] = existing.canonical_url(target)
                    page = await existing.start_existing(browser, page, target)
                    terminate.clear_pending_after_start(browser, target)
                else:
                    page = await lifecycle.create_notebook(browser, page)
                tab_id = browser.tab_id(page)
                url = urlsplit(page.url)
                result = {
                    "tab_id": tab_id,
                    "notebook_url": f"{url.scheme}://{url.hostname}{url.path}",
                }
                if title is not None:
                    stage = "name"
                    check_target(page, target)
                    result["title"] = await rename_notebook(browser, page, title)
                if gpu:
                    stage = "gpu"
                    check_target(page, target)
                    result["compute"] = await lifecycle.ensure_gpu(browser, page)
                if pair:
                    stage = "pair"
                    result.update(await pair_page(page, target))
            except lifecycle.LifecycleError as exc:
                next_tool = {
                    "name": "molab_init_notebook",
                    "create": "molab_snapshot",
                    "start": "molab_snapshot",
                    "gpu": "molab_attach_gpu",
                    "pair": "molab_pair_agent",
                }
                return {
                    **result,
                    "status": "incomplete",
                    "stage": stage,
                    "code": exc.code,
                    "detail": str(exc),
                    "next_tool": next_tool[stage],
                }
        if gpu and pair:
            check = await gpu_status(connections.client(result["connection_id"]), None)
            result["kernel_gpu"] = check
            if check["status"] != "available":
                return {
                    **result,
                    "status": "gpu_unverified",
                    "next_tool": check.get("next_tool", "notebook_gpu_status"),
                }
        if gpu and not pair:
            return {**result, "status": "gpu_" + result["compute"]["gpu"]}
        return {**result, "status": "completed"}

    @ui_tool
    async def create_notebook(
        title: str | None = None,
        gpu: bool = True,
        pair: bool = True,
        tab_id: str | None = None,
    ) -> dict[str, Any]:
        """Create and optionally name a notebook for an experiment. Use an existing dashboard tab
        or omit tab_id. Reuse a returned editor tab_id to resume interrupted setup.
        """
        return await molab_init_notebook(tab_id=tab_id, gpu=gpu, pair=pair, title=title)

    server.add_tool(molab_list_notebooks, name="list_notebooks")
    server.add_tool(molab_terminate_notebook, name="shutdown_runtime")
