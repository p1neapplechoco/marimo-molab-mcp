"""Owner-side Molab actions performed through the signed-in editor's controls."""

from __future__ import annotations

import asyncio
import re
from contextlib import suppress
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Frame, Locator, Page, expect
from playwright.async_api import TimeoutError as PlaywrightTimeout

from .pair import PairError, validate_pair_url

if TYPE_CHECKING:
    from .browser import Browser


class LifecycleError(RuntimeError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


_PENDING_CREATIONS: WeakKeyDictionary[Page, set[int]] = WeakKeyDictionary()
# A failed resource request can leave the form edited but unsaved.
_GPU_DRAFTS: WeakKeyDictionary[Page, str] = WeakKeyDictionary()
_AFTER_RESTART: WeakKeyDictionary[Page, str] = WeakKeyDictionary()
_GPU = re.compile(r"\b(?:NVIDIA\s+)?RTX\s+Pro\s+6000\b", re.IGNORECASE)
_NO_GPU = re.compile(r"^(?:None|No GPU|CPU only)$", re.IGNORECASE)
_SPECS = re.compile(
    r"^\s*(?:\d+\s*(?:v?CPUs?)\b|notebook specs\b|configure (?:resources|compute)\b)",
    re.IGNORECASE,
)
_PAIR = re.compile(r"^Pair (?:with )?an agent\b", re.IGNORECASE)
_LOGIN = re.compile(r"^Sign in$|^Log in$", re.IGNORECASE)
_TIMEOUT = 30_000


def is_notebook_page(page: Page) -> bool:
    url = urlsplit(page.url)
    return (
        url.scheme == "https"
        and url.netloc == "molab.marimo.io"
        and re.fullmatch(r"/notebooks/nb_[A-Za-z0-9_-]+(?:/[^?#]*)?", url.path)
        is not None
    )


async def _check_login(page: Page) -> None:
    login = page.get_by_role("button", name=_LOGIN).or_(
        page.get_by_role("link", name=_LOGIN)
    )
    if "sign-in" in urlsplit(page.url).path or await login.first.is_visible():
        raise LifecycleError(
            "sign_in_required", "Sign in to Molab in the owner browser and retry."
        )


async def create_notebook(browser: Browser, page: Page) -> Page:
    """Submit the dashboard's Create action once, or resume a notebook tab."""
    if is_notebook_page(page):
        await _owner_editor(page)
        return page
    url = urlsplit(page.url)
    if (
        url.netloc != "molab.marimo.io"
        or url.scheme != "https"
        or url.path.rstrip("/") not in ("", "/notebooks")
    ):
        raise LifecycleError(
            "wrong_page",
            "Open the Molab notebooks dashboard or an existing notebook tab.",
        )

    if page not in _PENDING_CREATIONS:
        create = page.get_by_role(
            "button",
            name=re.compile(r"^(?:Create (?:a )?|New )notebook$", re.IGNORECASE),
        )
        try:
            await create.wait_for(timeout=_TIMEOUT)
            await _check_login(page)
            # A navigation timeout can occur after the click has reached Molab.
            _PENDING_CREATIONS[page] = {
                id(existing) for existing in browser.pages(page.context)
            }
            await create.click(timeout=_TIMEOUT)
        except PlaywrightError:
            if page not in _PENDING_CREATIONS:
                raise LifecycleError(
                    "create_unavailable", "The Create a notebook button is unavailable."
                ) from None

    deadline = monotonic() + _TIMEOUT / 1000
    while monotonic() < deadline:
        if is_notebook_page(page):
            return page
        for popup in browser.pages(page.context):
            if (
                id(popup) not in _PENDING_CREATIONS[page]
                and is_notebook_page(popup)
                and await popup.opener() == page
            ):
                return popup
        try:
            await _check_login(page)
        except LifecycleError:
            _PENDING_CREATIONS.pop(page, None)
            raise
        await asyncio.sleep(0.25)
    raise LifecycleError(
        "creation_pending",
        "Creation was submitted. Inspect this tab and newly opened tabs, then resume the notebook by tab ID.",
    )


async def _owner_editor(page: Page) -> None:
    if not is_notebook_page(page):
        raise LifecycleError(
            "wrong_page", "Open the hosted notebook's editor from the Molab dashboard."
        )
    await _check_login(page)
    if await page.get_by_role(
        "button", name=re.compile(r"^View mode: Preview$", re.IGNORECASE)
    ).first.is_visible():
        raise LifecycleError(
            "preview", "Open a running editor for a notebook in your workspace."
        )


async def _one_visible(locator: Locator, message: str) -> Locator:
    candidates = [item for item in await locator.all() if await item.is_visible()]
    if len(candidates) != 1:
        raise LifecycleError("control_unavailable", message)
    return candidates[0]


async def _check_gpu_access(page: Page) -> None:
    denied = page.get_by_text(
        re.compile(
            r"(?:GPU|quota).{0,60}(?:restricted|unavailable|exceeded|exhausted|limit reached)"
            r"|(?:no|out of) GPU (?:capacity|quota)|(?:cannot|unable to) (?:allocate|attach) (?:a )?GPU",
            re.IGNORECASE,
        )
    )
    if await denied.first.is_visible():
        raise LifecycleError(
            "gpu_unavailable",
            "Molab reports a GPU access, capacity or quota limitation.",
        )


async def ensure_gpu(browser: Browser, page: Page) -> dict[str, str]:
    """Select the documented GPU and apply the config; device verification is separate."""
    compute = await configure_compute(browser, page, gpu=True)
    status = compute["status"]
    result = {
        "gpu": "configured" if status == "unchanged" else status,
        "model": compute["model"],
    }
    if status == "selected":
        result["detail"] = (
            "The open form shows this GPU. Verify the live kernel or apply Save and restart."
        )
    return result


async def _resource(panel: Locator, name: str) -> tuple[Locator, int | None, list[int]]:
    """Molab exposes a slider for configurable plans and a text row for fixed plans."""
    slider = panel.get_by_role("slider", name=name, exact=True)
    if await slider.is_visible():
        current = await slider.get_attribute("aria-valuetext") or ""
        labels = (
            await slider.locator("../..")
            .locator(":scope > div:last-child span")
            .all_inner_texts()
        )
        bounds = [int(m[1]) for label in labels if (m := re.match(r"(\d+)\b", label))]
    else:
        label = panel.get_by_text("CPU" if name == "CPU cores" else name, exact=True)
        if not await label.is_visible():
            return slider, None, []
        current = await label.locator("..").inner_text()
        bounds = []
    value = re.search(r"(\d+)\s*(?:cores?|GiB)\b", current, re.IGNORECASE)
    return slider, int(value[1]) if value else None, bounds


async def _move_slider(slider: Locator, target: int) -> None:
    # aria-valuenow is the index of an allowed level, not its CPU or memory value.
    index = int(await slider.get_attribute("aria-valuenow") or "-1")
    maximum = int(await slider.get_attribute("aria-valuemax") or "-1")
    direction = 0
    while 0 <= index <= maximum:
        label = await slider.get_attribute("aria-valuetext") or ""
        match = re.match(r"(\d+)\b", label)
        if not match:
            break
        value = int(match[1])
        if value == target:
            return
        step = 1 if value < target else -1
        if direction and direction != step:
            # The desired value falls between two account-supported levels.
            break
        if not 0 <= index + step <= maximum or await slider.is_disabled():
            break
        direction = step
        await slider.press("ArrowRight" if step > 0 else "ArrowLeft")
        index += step
        await expect(slider).to_have_attribute(
            "aria-valuenow", str(index), timeout=1500
        )
    raise LifecycleError(
        "resource_unavailable", f"Molab does not offer the requested level {target}."
    )


async def configure_compute(
    browser: Browser,
    page: Page,
    gpu: bool | None = None,
    cpu: int | None = None,
    ram_gb: int | None = None,
) -> dict:
    """Read or apply one exact compute configuration, preserving unspecified resources."""
    if any(
        value is not None and (type(value) is not int or value < 1)
        for value in (cpu, ram_gb)
    ):
        raise ValueError("Choose positive integer CPU cores and memory in GiB.")
    if gpu is not None and not isinstance(gpu, bool):
        raise ValueError("Set gpu to true or false.")
    await _owner_editor(page)
    initial_url = page.url
    current_heading = page.get_by_role("heading", name="Compute", exact=True)
    heading = page.get_by_text("Configure Resources", exact=True).or_(current_heading)
    specs = page.get_by_role("button", name=_SPECS)
    save = page.get_by_role(
        "button", name=re.compile(r"^(?:Apply|Save) and restart$", re.IGNORECASE)
    )
    changed: list[tuple[Locator, int]] = []
    try:
        already_open = await heading.first.is_visible()
        if not already_open:
            await specs.first.wait_for(timeout=_TIMEOUT)
            await (
                await _one_visible(
                    specs, "Select the notebook specs control in the header."
                )
            ).click()
        await heading.first.wait_for(timeout=5_000)
        if gpu:
            await _check_gpu_access(page)
        # Scope the selector to the resource popover, even when its GPU field is unlabeled.
        panel = heading.locator(
            "xpath=ancestor::*[.//button[normalize-space()='Apply and restart' or "
            "normalize-space()='Save and restart']][1]"
        )
        combos = panel.get_by_role("combobox").or_(
            panel.get_by_role(
                "button", name=re.compile(r"^None$|RTX\s+Pro\s+6000", re.IGNORECASE)
            )
        )
        combo = await _one_visible(
            combos, "Inspect Configure Resources and choose the GPUs field."
        )
        native = await combo.evaluate("node => node.tagName === 'SELECT'")
        current = (
            (await combo.locator("option:checked").inner_text())
            if native
            else (await combo.inner_text())
        )
        enabled = bool(_GPU.search(current))
        if not enabled and not _NO_GPU.fullmatch(current.strip()):
            raise LifecycleError(
                "unknown_gpu",
                "Inspect the current GPU selection before changing resources.",
            )
        result = {"gpu": enabled, "model": current.strip() if enabled else None}
        levels = [
            ("cpu", cpu, await _resource(panel, "CPU cores")),
            ("ram_gb", ram_gb, await _resource(panel, "Memory")),
        ]
        updates = []
        for key, requested, (slider, value, bounds) in levels:
            result[key] = value
            if len(bounds) == 2:
                result[f"{key}_range"] = bounds
            if requested is None or requested == value:
                continue
            if (
                value is None
                or not await slider.is_visible()
                or await slider.is_disabled()
            ):
                raise LifecycleError(
                    "resource_unavailable",
                    f"Molab cannot change {key} to {requested} here.",
                )
            updates.append((key, slider, value, requested))
        read_only = cpu is None and ram_gb is None and gpu is None
        change_gpu = gpu is not None and gpu != enabled
        resume = gpu is not None and _GPU_DRAFTS.get(page) == page.url
        if read_only or not (change_gpu or updates or resume):
            if not already_open:
                await page.keyboard.press("Escape")
            status = "current" if read_only else "unchanged"
            return {"status": "selected" if already_open else status, **result}
        if (
            already_open
            and not resume
            and await current_heading.is_visible()
            and await save.is_enabled()
        ):
            raise LifecycleError(
                "compute_draft",
                "Finish or cancel the open compute changes before changing resources.",
            )
        for key, slider, value, requested in updates:
            changed.append((slider, value))
            await _move_slider(slider, requested)
            result[key] = requested
        if change_gpu:
            if await combo.is_disabled():
                raise LifecycleError(
                    "gpu_unavailable",
                    "Molab disabled the GPU selector for this notebook.",
                )
            desired = _GPU if gpu else _NO_GPU
            if native:
                option = combo.locator("option").filter(has_text=desired)
            else:
                await combo.click()
                option = (
                    page.get_by_role("option", name=desired)
                    .or_(page.get_by_role("menuitem", name=desired))
                    .or_(page.get_by_role("menuitemradio", name=desired))
                )
            try:
                await option.first.wait_for(
                    state="attached" if native else "visible", timeout=5_000
                )
            except PlaywrightTimeout:
                await _check_gpu_access(page)
                raise LifecycleError(
                    "gpu_unavailable",
                    "Molab does not offer the selected GPU setting here.",
                ) from None
            if await option.count() != 1 or await option.is_disabled():
                raise LifecycleError(
                    "gpu_unavailable",
                    "The GPU option is ambiguous or disabled in Molab.",
                )
            model = (await option.inner_text()).strip()
            _GPU_DRAFTS[page] = page.url
            if native:
                await combo.select_option(label=model)
            else:
                await option.click()
            result.update(gpu=gpu, model=model if gpu else None)
        if gpu:
            await _check_gpu_access(page)
        save = await _one_visible(
            save, "Inspect the resource form and apply the compute selection."
        )
        if await save.is_disabled():
            raise LifecycleError(
                "gpu_unavailable" if gpu else "resource_unavailable",
                "Molab disabled Apply and restart after changing compute.",
            )
        if page.url != initial_url:
            raise LifecycleError(
                "wrong_notebook", "The notebook changed during compute configuration."
            )
        current_form = await current_heading.is_visible()
        submit = await save.element_handle()
        # After dispatch a timeout is ambiguous. Do not submit a second restart
        # solely because we did not observe its acknowledgement.
        _GPU_DRAFTS.pop(page, None)
        _AFTER_RESTART[page] = page.url
        changed.clear()
        await save.click(timeout=_TIMEOUT)
        if current_form:
            # Molab dismisses the compute form when applying the change succeeds.
            await current_heading.wait_for(state="hidden", timeout=_TIMEOUT)
        elif await heading.first.is_visible():
            # The loading spinner can remove the button's accessible name.
            await page.wait_for_function(
                """button => !button.isConnected || (
                    button.textContent.trim().toLowerCase() === 'save and restart'
                    && !button.matches(':disabled,[aria-disabled=true]')
                )""",
                arg=submit,
                timeout=_TIMEOUT,
            )
            if gpu:
                await _check_gpu_access(page)
            await page.keyboard.press("Escape")
            await heading.first.wait_for(state="hidden", timeout=5_000)
        if gpu:
            await _check_gpu_access(page)
        return {"status": "requested", **result}
    except (PlaywrightError, AssertionError):
        raise LifecycleError(
            "resources_pending",
            "Inspect the notebook's resource controls and resume this tab.",
        ) from None
    finally:
        # Restore draft sliders if another field was rejected before submission.
        for slider, original in reversed(changed):
            if page.url == initial_url and await slider.is_visible():
                with suppress(PlaywrightError, AssertionError, LifecycleError):
                    await _move_slider(slider, original)


def _field(text: str, name: str) -> str | None:
    match = re.search(rf"^{name}:\s*([^\s`]+)", text, re.MULTILINE | re.IGNORECASE)
    return match[1] if match else None


def _flag(text: str, name: str) -> str | None:
    match = re.search(
        rf"(?:^|\s)--{name}\s+(?:'([^']+)'|\"([^\"]+)\"|([^\s\x22\x27`\)]+))", text
    )
    return (
        next((value for value in match.groups() if value is not None), None)
        if match
        else None
    )


def parse_pair_prompt(text: str, token: str | None = None) -> dict[str, str]:
    """Parse displayed Pair data without executing a command or following a token-file path."""
    url = _field(text, "URL") or _flag(text, "url")
    if not url:
        raise LifecycleError(
            "invalid_pair_prompt",
            "Copy the Pair prompt or Pair command with the runtime URL.",
        )
    if token is None:
        assignment = re.search(
            r"\bMARIMO_TOKEN=(?:'([^']+)'|\"([^\"]+)\"|([^\s\x22\x27`]+))", text
        )
        token = (
            next((v for v in assignment.groups() if v), None)
            if assignment
            else _field(text, "(?:Auth )?Token") or _flag(text, "token")
        )
    if not token or not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", token):
        raise LifecycleError(
            "missing_pair_token",
            "Use the unmasked token from the editor's Copy token control.",
        )
    try:
        result = {"url": validate_pair_url(url), "token": token}
    except PairError as exc:
        raise LifecycleError("invalid_pair_url", str(exc)) from None
    for name in ("notebook", "session"):
        target = _field(text, name) or _flag(text, name)
        if target:
            result[name] = target
    return result


def _pair_dialog(frame: Frame) -> Locator:
    return frame.get_by_role("dialog", name=_PAIR)


async def _open_pair(browser: Browser, page: Page) -> Locator:
    deadline = monotonic() + _TIMEOUT / 1000
    while monotonic() < deadline:
        for frame in browser.trusted_frames(page):
            # Nested user-authored iframe content is outside the editor chrome.
            if frame.parent_frame not in (None, page.main_frame):
                continue
            dialog = _pair_dialog(frame)
            if await dialog.first.is_visible():
                if _AFTER_RESTART.get(page) != page.url:
                    return dialog
                # The modal fetches its token at mount time. Reopen any dialog
                # left over from the CPU runtime after changing compute.
                await _close_pair(dialog)
                await dialog.wait_for(state="hidden", timeout=5_000)
            item = frame.get_by_role("menuitem", name=_PAIR)
            menu = frame.get_by_test_id("notebook-menu-dropdown")
            if not await item.first.is_visible():
                if (
                    not await menu.first.is_visible()
                    or not await menu.first.is_enabled()
                ):
                    continue
                await menu.click(timeout=5_000)
            await item.click(timeout=5_000)
            await dialog.wait_for(timeout=5_000)
            _AFTER_RESTART.pop(page, None)
            return dialog
        await asyncio.sleep(0.25)
    raise LifecycleError(
        "pair_unavailable",
        "Wait for the running editor, then open Actions > Pair an agent.",
    )


async def _close_pair(dialog: Locator) -> None:
    close = dialog.get_by_role("button", name="Close", exact=True)
    if await close.first.is_visible():
        await close.first.click()


async def issue_pair_token(browser: Browser, page: Page) -> dict[str, str]:
    """Retrieve the official pairing credential shown for this running notebook."""
    await _owner_editor(page)
    try:
        dialog = await _open_pair(browser, page)
        other = dialog.get_by_role(
            "tab", name=re.compile(r"^(?:Other|Any) agents?$", re.IGNORECASE)
        )
        if await other.is_visible() and await other.is_enabled():
            await other.click()
        # Some editors show a single prompt with no tab strip.
        prompt_button = dialog.get_by_role("button", name="Copy prompt", exact=True)
        if await prompt_button.count():
            await expect(prompt_button).to_be_enabled(timeout=_TIMEOUT)
            prompt = await browser.copy_from(page, prompt_button)
            try:
                credentials = parse_pair_prompt(prompt)
            except LifecycleError as exc:
                if exc.code != "missing_pair_token":
                    raise
            else:
                await _close_pair(dialog)
                return credentials

        # Terminal tabs wrap the same Pair URL and selector in different commands.
        # Read the displayed command without running it or assuming a client name.
        command = dialog.locator("code:visible").filter(has_text=re.compile(r"--url\s"))
        if not await command.count():
            for tab in await dialog.get_by_role("tab").all():
                if (
                    await tab.is_disabled()
                    or await tab.get_attribute("aria-selected") == "true"
                ):
                    continue
                await tab.click()
                if await command.count():
                    break
        await command.wait_for(timeout=_TIMEOUT)
        copy = dialog.get_by_role("button", name="Copy token", exact=True)
        # Older versions render an unlabeled copy icon next to the masked token.
        legacy_copy = (
            dialog.locator("code:visible")
            .filter(has_text=re.compile(r"^\*{4,}"))
            .locator("..")
            .get_by_role("button")
        )
        copy = copy.or_(legacy_copy)
        await copy.first.wait_for(timeout=10_000)
        # Current dialogs can publish a token before verifying the active session.
        command_copy = command.locator("..").get_by_role("button")
        await command_copy.wait_for(timeout=_TIMEOUT)
        await expect(command_copy).to_be_enabled(timeout=_TIMEOUT)
        command_text = await command.inner_text()
        token = await browser.copy_from(
            page, await _one_visible(copy, "Open the token step of the Pair dialog.")
        )
        credentials = parse_pair_prompt(command_text, token.strip())
        await _close_pair(dialog)
        return credentials
    except (PlaywrightError, AssertionError, ValueError):
        # Playwright diagnostics can include the currently displayed command.
        raise LifecycleError(
            "pair_unavailable",
            "The Pair dialog is not ready. Wait for the editor and inspect its token step.",
        ) from None
