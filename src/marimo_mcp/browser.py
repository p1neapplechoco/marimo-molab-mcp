"""Owner-side interaction with Molab's ordinary browser UI."""

import asyncio
import os
import re
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from playwright.async_api import (
    BrowserContext,
    Error,
    Frame,
    Locator,
    Page,
    Playwright,
    async_playwright,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .login import owner_launch_options

HOME_URL = "https://molab.marimo.io/notebooks"
SNAPSHOT_SIZE = 16000


class UITarget(BaseModel):
    """Choose one exact accessible locator or CSS selector within a snapshot frame."""

    model_config = ConfigDict(extra="forbid")
    role: str | None = None
    name: str | None = Field(None, description="Accessible name used with role.")
    text: str | None = None
    label: str | None = None
    title: str | None = None
    placeholder: str | None = None
    css: str | None = None
    index: int | None = Field(
        None, ge=0, description="Optional zero-based match index."
    )

    @model_validator(mode="after")
    def one_locator(self):
        if sum(
            x is not None
            for x in (
                self.role,
                self.text,
                self.label,
                self.title,
                self.placeholder,
                self.css,
            )
        ) != 1 or (self.name is not None and not self.role):
            raise ValueError("Choose one locator. Use name together with role.")
        if self.css is not None and ">>" in self.css:
            raise ValueError(
                "Choose the frame separately and use a single CSS selector."
            )
        return self

    def locate(self, frame: Frame) -> Locator:
        if self.role is not None:
            locator = frame.get_by_role(self.role, name=self.name, exact=True)
        elif self.css is not None:
            locator = frame.locator(f"css={self.css}")
        else:
            for key in ("text", "label", "title", "placeholder"):
                value = getattr(self, key)
                if value is not None:
                    locator = getattr(frame, f"get_by_{key}")(value, exact=True)
                    break
        return locator if self.index is None else locator.nth(self.index)


class UIAction(BaseModel):
    """One ordinary browser gesture. Read the current snapshot to locate controls."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal[
        "click",
        "double_click",
        "right_click",
        "hover",
        "fill",
        "type",
        "insert_text",
        "press",
        "select",
        "check",
        "uncheck",
        "drag",
        "scroll",
        "wait",
        "read",
        "copy",
        "upload",
        "download",
        "reload",
        "back",
        "forward",
    ]
    target: UITarget | None = None
    frame: int = Field(0, ge=0, description="Frame index from the latest snapshot.")
    destination: UITarget | None = Field(None, description="Drop target for drag.")
    value: str | None = Field(
        None, description="Input text, key chord, or option value."
    )
    path: str | None = Field(
        None, description="Workspace-relative upload source or new download filename."
    )
    x: float | None = Field(
        None, ge=0, description="Horizontal offset in the target for a click."
    )
    y: float | None = Field(
        None, ge=0, description="Vertical offset in the target for a click."
    )
    delta_x: int = 0
    delta_y: int = Field(
        600, description="Vertical wheel distance for scroll, in pixels."
    )
    offset: int = Field(0, ge=0, description="Character offset for paginating read.")
    dialog: Literal["accept", "dismiss"] | None = Field(
        None, description="Response to a native dialog opened by this gesture."
    )
    prompt_text: str | None = None

    @model_validator(mode="after")
    def required_args(self):
        navigation = self.kind in {"reload", "back", "forward"}
        if navigation and (self.target or self.frame):
            raise ValueError("Navigation applies to the entire tab.")
        if (
            not self.target
            and not navigation
            and self.kind not in {"press", "read", "scroll"}
        ):
            raise ValueError(f"The {self.kind} gesture requires a target.")
        if (
            self.kind in {"fill", "type", "insert_text", "press", "select"}
            and self.value is None
        ):
            raise ValueError(f"The {self.kind} gesture requires a value.")
        if self.kind == "drag" and not self.destination:
            raise ValueError("Choose a destination for drag.")
        if self.kind in {"upload", "download"} and not self.path:
            raise ValueError(f"The {self.kind} gesture requires a workspace path.")
        if (self.x is None) != (self.y is None):
            raise ValueError("Provide x and y together.")
        if self.x is not None and self.kind not in {
            "click",
            "double_click",
            "right_click",
            "hover",
        }:
            raise ValueError("Use target-relative coordinates with click or hover.")
        return self


def display_url(url: str) -> str:
    """Drop query and fragment, which may contain ephemeral authentication data."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname}{parts.path}"


_SECRET = re.compile(
    r"""(?i)((?:[?&](?:access_token|token|code|key)=|--(?:token|connection-token)(?:=|\s+)|"""
    r"""(?:MARIMO_TOKEN|Authorization)\s*[:=]\s*)["']?(?:Bearer\s+)?)[^&\s"'\x60]+"""
)
_PAIR_COMMAND = re.compile(r"(?im)(\bmarimo(?:@\S+)?\s+pair\s+connect\s+).*")
_PRIVATE_FIELDS = (
    'input[type=password], [name*="token" i], [aria-label*="token" i], '
    '[autocomplete="one-time-code"], [autocomplete="current-password"]'
)


def _pair_dialog(frame: Frame) -> Locator:
    return frame.get_by_role("dialog").filter(
        has_text=re.compile(r"pair.*agent|agent.*token|connection token", re.IGNORECASE)
    )


def _redact(text: str) -> str:
    return _PAIR_COMMAND.sub(r"\1[hidden]", _SECRET.sub(r"\1[hidden]", text))


async def _visible_tree(frame: Frame, locator: Locator) -> str:
    if await _pair_dialog(frame).count():
        return "(Pair dialog open. Use molab_pair_agent to obtain private access, or press Escape.)"
    tree = await locator.aria_snapshot(timeout=5000)
    values = await frame.locator(_PRIVATE_FIELDS).evaluate_all(
        "els => els.filter(e => e.getClientRects().length && e.value).map(e => String(e.value))"
    )
    for value in values:
        tree = tree.replace(value, "[hidden]")
    return _redact(tree)


def _snapshot_slice(tree: str, offset: int = 0) -> dict:
    end = offset + SNAPSHOT_SIZE
    return {"tree": tree[offset:end], "next_offset": end if end < len(tree) else None}


def ensure_private_profile(profile_dir: Path) -> None:
    """Accept only a dedicated profile directory private to this OS user."""
    profile_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = profile_dir.lstat()
    if profile_dir.is_symlink() or (
        os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077)
    ):
        raise ValueError(
            "Use a dedicated, owner-only browser profile directory (chmod 700)."
        )


class Browser:
    def __init__(
        self,
        profile_dir: Path | None = None,
        headless: bool = False,
        workspace: Path | None = None,
    ):
        data_home = Path(
            os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
        )
        self.profile_dir = (
            profile_dir or data_home / "marimo-mcp/browser"
        ).expanduser()
        self.workspace = (workspace or Path.cwd()).expanduser().resolve()
        # Stdio clients may omit the desktop environment even for an authenticated profile.
        self.headless = headless or (
            sys.platform.startswith("linux")
            and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        )
        self.lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._host: Browser | None = None
        self._standalone = True
        self._driver: Playwright | None = None
        self._context: BrowserContext | None = None
        self._pages: dict[str, Page] = {}

    def session(self, workspace: Path) -> "Browser":
        """Share one signed-in browser with a client that owns its own tabs."""
        client = Browser(self.profile_dir, self.headless, workspace)
        client._host = self._host or self
        client._standalone = self._standalone = False
        return client

    def pages(self, context: BrowserContext) -> list[Page]:
        """Only a standalone browser may discover arbitrary manually opened tabs."""
        if self._standalone:
            return context.pages
        return list(self._pages.values())

    @staticmethod
    def is_trusted(url: str) -> bool:
        try:
            parts = urlsplit(url)
            host = parts.hostname or ""
            return (
                not any(ord(c) < 32 or c == "\\" for c in url)
                and parts.scheme == "https"
                and parts.port in (None, 443)
                and parts.username is None
                and parts.password is None
                and (
                    host in {"molab.marimo.io", "marimo.app"}
                    or host.endswith(".molab.run")
                )
            )
        except ValueError:
            return False

    def trusted_frames(self, page: Page) -> list[Frame]:
        frames = []
        for frame in page.frames:
            current = frame
            while current is not None and self.is_trusted(current.url):
                current = current.parent_frame
            if current is None:
                frames.append(frame)
        return frames

    async def _start(self) -> BrowserContext:
        if self._host is not None:
            return await self._host._start()
        async with self._start_lock:
            if self._context is None:
                self._context = await self._launch()
            return self._context

    async def _launch(self) -> BrowserContext:
        ensure_private_profile(self.profile_dir)
        options = owner_launch_options(self.profile_dir)
        if self._driver is None:
            self._driver = await async_playwright().start()
        try:
            context = await self._driver.chromium.launch_persistent_context(
                self.profile_dir,
                headless=self.headless,
                accept_downloads=True,
                **options,
            )
        except Error as exc:
            await self.close()
            if re.search(
                r"ProcessSingleton|SingletonLock|user data directory is already in use|profile appears to be in use",
                str(exc),
                re.IGNORECASE,
            ):
                raise RuntimeError(
                    "Another browser or older MCP owner is using this Molab profile. "
                    "Use list_connections and reconnect_kernel for an already paired notebook. "
                    "For dashboard access, wait until the other owner can safely exit and "
                    "restart both clients with the same updated MCP version."
                ) from None
            raise RuntimeError(
                "Cannot start Chromium. Install it with 'playwright install chromium', or set "
                "MARIMO_MCP_BROWSER_CHANNEL=chrome for installed Chrome. For visible login, "
                "use a desktop session. For a paired notebook, use list_connections and "
                "reconnect_kernel without opening a browser."
            ) from None
        context.set_default_timeout(6000)

        def release_context(closed: BrowserContext):
            if self._context == closed:
                self._context = None

        context.on("close", release_context)
        return context

    def tab_id(self, page: Page) -> str:
        for tab_id, registered in self._pages.items():
            if registered == page:
                return tab_id
        if not self._standalone:
            raise ValueError("Unknown or closed tab in this browser session.")
        return self._register(page)

    def _register(self, page: Page) -> str:
        # A context-wide 'page' listener would also claim other clients' tabs.
        tab_id = uuid4().hex
        self._pages[tab_id] = page
        page.on("close", lambda _: self._pages.pop(tab_id, None))
        page.on("popup", self._register)
        return tab_id

    async def new_tab(self, url: str | None = None) -> str:
        url = url or HOME_URL
        if not self.is_trusted(url):
            raise ValueError("Open an HTTPS Molab notebook or workspace URL.")
        context = await self._start()
        page = None
        if self._standalone:
            page = next((p for p in context.pages if p.url == "about:blank"), None)
        if page is None:
            page = await context.new_page()
            tab_id = self._register(page)
        else:
            tab_id = self.tab_id(page)
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        except Error:
            raise RuntimeError(
                f"Navigation did not finish. Inspect tab {tab_id} or retry."
            ) from None
        return tab_id

    async def page(self, tab_id: str) -> Page:
        page = self._pages.get(tab_id)
        if page is None or page.is_closed():
            raise ValueError(
                "Unknown or closed tab. List tabs to find an open notebook."
            )
        if not self.is_trusted(page.url):
            raise ValueError(
                "Complete the external page in the visible browser and return to Molab."
            )
        return page

    async def tabs(self) -> list[dict]:
        context = await self._start()
        return [
            {
                "tab_id": self.tab_id(page),
                "url": display_url(page.url) if self.is_trusted(page.url) else None,
                "state": "ready" if self.is_trusted(page.url) else "manual",
            }
            for page in self.pages(context)
            if page.url != "about:blank"
        ]

    async def snapshot(self, tab_id: str) -> dict:
        page = await self.page(tab_id)
        frames = []
        for index, frame in enumerate(self.trusted_frames(page)):
            try:
                tree = await _visible_tree(frame, frame.locator("body"))
            except Error:
                tree = "(Frame is loading. Take a fresh snapshot.)"
            frames.append(
                {"frame": index, "url": display_url(frame.url), **_snapshot_slice(tree)}
            )
        return {"tab_id": tab_id, "frames": frames}

    async def screenshot(self, tab_id: str) -> bytes:
        page = await self.page(tab_id)
        masks = []
        frames = self.trusted_frames(page)
        for frame in frames:
            masks.extend([frame.locator(_PRIVATE_FIELDS), _pair_dialog(frame)])
            for embedded in await frame.locator("iframe, frame").all():
                handle = await embedded.element_handle(timeout=1500)
                if handle is None or await handle.content_frame() not in frames:
                    masks.append(embedded)
        return await page.screenshot(type="png", mask=masks, timeout=10000)

    def _path(self, name: str) -> Path:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Choose a path inside the configured workspace.")
        resolved = (self.workspace / path).resolve()
        private_dirs = (
            self.profile_dir,
            self.profile_dir.parent / "connections",
            self.profile_dir.parent / "bindings",
            self.profile_dir.parent / "ipc",
        )
        if not resolved.is_relative_to(self.workspace) or any(
            resolved.is_relative_to(p.resolve()) for p in private_dirs
        ):
            raise ValueError(
                "Choose a workspace file outside the private browser and connection directories."
            )
        return resolved

    async def action(self, tab_id: str, action: UIAction) -> dict:
        page = await self.page(tab_id)
        frames = self.trusted_frames(page)
        if action.frame >= len(frames):
            raise ValueError("Unknown frame. Take a fresh snapshot.")
        frame = frames[action.frame]
        locator = (
            action.target.locate(frame) if action.target else frame.locator("body")
        )

        async def respond(dialog):
            if action.dialog == "accept":
                await dialog.accept(prompt_text=action.prompt_text)
            else:
                await dialog.dismiss()

        if action.dialog:
            page.once("dialog", respond)
        try:
            if action.kind == "read":
                return _snapshot_slice(
                    await _visible_tree(frame, locator), action.offset
                )
            if action.kind == "copy":
                if await _pair_dialog(frame).count():
                    raise ValueError(
                        "Use molab_pair_agent to save the Pair credential privately."
                    )
                copied = await self.copy_from(page, locator)
                # Share links and snippets are readable. Opaque credentials are saved by pairing.
                if re.fullmatch(r"[A-Za-z0-9_./+=-]{24,}", copied.strip()):
                    copied = "[hidden]"
                return {"text": _redact(copied)[:SNAPSHOT_SIZE]}
            await self._gesture(page, frame, locator, action)
        except Error:
            # Playwright diagnostics can contain input values, editor code or authenticated URLs.
            raise RuntimeError(
                f"Browser gesture '{action.kind}' did not complete. Inspect the tab and target "
                "before retrying. Specify an index for duplicate matches."
            ) from None
        finally:
            if action.dialog:
                page.remove_listener("dialog", respond)
        return {"tab_id": tab_id, "completed": action.kind}

    async def _gesture(self, page: Page, frame: Frame, locator: Locator, a: UIAction):
        if a.target and await locator.evaluate("e => e.matches('iframe, frame')"):
            raise ValueError(
                "Select a control inside its trusted frame using the snapshot frame index."
            )
        if a.kind in {"click", "right_click", "double_click", "hover"}:
            position = None if a.x is None else {"x": a.x, "y": a.y}
            if position:
                await locator.scroll_into_view_if_needed()
                on_frame = await locator.evaluate(
                    """(el, pos) => {
                    const box = el.getBoundingClientRect();
                    const hit = el.ownerDocument.elementFromPoint(
                        box.x + el.clientLeft + pos.x, box.y + el.clientTop + pos.y);
                    return hit?.matches('iframe, frame');
                }""",
                    position,
                )
                if on_frame:
                    raise ValueError(
                        "Select the embedded notebook's frame before clicking."
                    )
            if a.kind == "hover":
                await locator.hover(position=position)
            elif a.kind == "double_click":
                await locator.dblclick(position=position)
            else:
                await locator.click(
                    position=position,
                    button="right" if a.kind == "right_click" else "left",
                )
        elif a.kind == "fill":
            await locator.fill(a.value)
        elif a.kind == "type":
            await locator.press_sequentially(a.value)
        elif a.kind == "insert_text":
            await locator.focus()
            await page.keyboard.insert_text(a.value)
        elif a.kind == "press":
            if a.target:
                await locator.press(a.value)
            else:
                # :focus in the requested frame preserves the active notebook editor/selection.
                focused = frame.locator(":focus")
                if await focused.count():
                    if await focused.evaluate("e => e.matches('iframe, frame')"):
                        raise ValueError(
                            "Choose the focused notebook's frame from the snapshot."
                        )
                    await focused.press(a.value)
                else:
                    await locator.press(a.value)
        elif a.kind == "select":
            await locator.select_option(value=a.value)
        elif a.kind in {"check", "uncheck"}:
            await locator.set_checked(a.kind == "check")
        elif a.kind == "drag":
            await locator.drag_to(a.destination.locate(frame))
        elif a.kind == "wait":
            await locator.wait_for(state="visible")
        elif a.kind == "scroll":
            await locator.hover()
            await page.mouse.wheel(a.delta_x, a.delta_y)
        elif a.kind == "upload":
            path = self._path(a.path)
            if not path.is_file():
                raise ValueError("Upload source must be a regular workspace file.")
            if await locator.evaluate("e => e.matches('input[type=file]')"):
                await locator.set_input_files(path)
            else:
                async with page.expect_file_chooser() as chooser:
                    await locator.click()
                opened = await chooser.value
                if await opened.element.owner_frame() not in self.trusted_frames(page):
                    raise ValueError("Select a file chooser inside the Molab notebook.")
                await opened.set_files(path)
        elif a.kind == "download":
            path = self._path(a.path)
            if path.exists() or not path.parent.is_dir():
                raise ValueError(
                    "Choose a new filename in an existing workspace directory."
                )
            async with page.expect_download(timeout=30000) as pending:
                await locator.click()
            download = await pending.value
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                await download.save_as(tmp_path)
                os.link(
                    tmp_path, path
                )  # atomic and never replaces an existing download
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            navigation = {
                "reload": page.reload,
                "back": page.go_back,
                "forward": page.go_forward,
            }
            await navigation[a.kind](wait_until="domcontentloaded", timeout=30000)

    async def copy_from(self, page: Page, locator: Locator) -> str:
        """Capture only text written by the selected trusted UI's copy operation."""
        element = await locator.element_handle()
        if element is None or await element.owner_frame() not in self.trusted_frames(
            page
        ):
            raise ValueError("Open the Pair dialog on the Molab notebook first.")
        # Intercept this button's clipboard write without reading the user's OS clipboard.
        capture = await element.evaluate_handle("""() => {
            const cb = navigator.clipboard;
            if (!cb) throw new Error("Clipboard unavailable");
            const previous = Object.getOwnPropertyDescriptor(cb, "writeText");
            let text;
            Object.defineProperty(cb, "writeText", {configurable: true, value: async s => { text = String(s); }});
            return {
                read: () => text,
                restore: () => previous ? Object.defineProperty(cb, "writeText", previous) : delete cb.writeText,
            };
        }""")
        try:
            await element.click()
            for _ in range(50):
                value = await capture.evaluate("c => c.read()")
                if value is not None:
                    return value
                await asyncio.sleep(0.1)
            raise ValueError(
                "The selected button did not copy text. Reopen the Pair dialog."
            )
        finally:
            try:
                await capture.evaluate("c => c.restore()")
            finally:
                await capture.dispose()

    async def close_tab(self, tab_id: str):
        page = self._pages.get(tab_id)
        if page is None:
            raise ValueError("Unknown or closed tab.")
        await page.close()

    async def close(self):
        if self._host is not None:
            async with self.lock:
                while self._pages:
                    _, page = self._pages.popitem()
                    with suppress(Error):
                        await page.close()
            return
        try:
            if self._context is not None:
                await self._context.close()
        finally:
            if self._driver is not None:
                await self._driver.stop()
            self._pages.clear()
            self._context = None
            self._driver = None
