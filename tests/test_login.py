"""The manual login launcher must leave the user's normal profile alone."""

import os
from unittest.mock import AsyncMock, Mock

import pytest

from marimo_mcp.browser import HOME_URL, Browser


@pytest.fixture
def chrome(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("The test browser is a POSIX script.")
    binary = tmp_path / "google-chrome"
    binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$0.args"\n')
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("MARIMO_MCP_BROWSER_CHANNEL", raising=False)
    monkeypatch.delenv("MARIMO_MCP_BROWSER_EXECUTABLE", raising=False)
    return binary


@pytest.mark.parametrize("explicit", [False, True])
def test_login_uses_dedicated_profile_without_automation(chrome, explicit):
    from marimo_mcp.login import login

    state = chrome.parent / "MCP data"
    login(state, str(chrome) if explicit else None)
    profile = state / "browser"
    assert profile.stat().st_mode & 0o777 == 0o700
    assert chrome.with_suffix(".args").read_text().splitlines() == [
        f"--user-data-dir={profile}",
        HOME_URL,
    ]


@pytest.mark.parametrize("lock", ["browser/SingletonLock", "ipc/ui.sock"])
def test_login_leaves_busy_profile_untouched(chrome, lock, monkeypatch):
    from marimo_mcp.login import login

    state = chrome.parent / "state"
    marker = state / lock
    marker.parent.mkdir(mode=0o700, parents=True)
    if marker.name == "SingletonLock":
        marker.symlink_to("hostname-12345")
    else:
        # Keep the test socket in tmp_path even with long pytest paths.
        monkeypatch.setattr("marimo_mcp.broker._ipc_dir", lambda state: state / "ipc")
        marker.touch()
    with pytest.raises(RuntimeError, match="in use"):
        login(state, str(chrome))
    assert os.path.lexists(marker)
    assert not chrome.with_suffix(".args").exists()


def test_login_excludes_broker_during_startup(chrome):
    import fcntl

    from marimo_mcp.broker import _ipc_dir
    from marimo_mcp.login import login

    state = chrome.parent / "state"
    directory = _ipc_dir(state)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # The broker has the lock but has not yet created its socket.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="in use"):
            login(state, str(chrome))
        assert not chrome.with_suffix(".args").exists()
    finally:
        os.close(fd)


def test_login_rejects_symlinks_and_nonprivate_profiles(chrome):
    from marimo_mcp.login import login

    state = chrome.parent
    profile = state / "browser"
    profile.symlink_to(state)
    with pytest.raises(ValueError, match="700"):
        login(state, str(chrome))
    profile.unlink()
    profile.mkdir()
    profile.chmod(0o755)
    with pytest.raises(ValueError, match="700"):
        login(state, str(chrome))
    assert not chrome.with_suffix(".args").exists()
    assert not (state / "ipc").exists()


def test_login_rejects_invalid_executable_without_falling_back(chrome):
    from marimo_mcp.login import login

    with pytest.raises(ValueError, match="executable"):
        login(chrome.parent, str(chrome) + " --some-flag")
    assert not chrome.with_suffix(".args").exists()


def test_login_reports_browser_failure(chrome):
    from marimo_mcp.login import login

    chrome.write_text("#!/bin/sh\nexit 22\n")
    with pytest.raises(RuntimeError, match="22"):
        login(chrome.parent, str(chrome))
    assert not list((chrome.parent / "browser").iterdir())


def test_login_command_selects_state_and_executable(chrome, monkeypatch):
    import sys

    from marimo_mcp.cli import main

    state = chrome.parent / "custom"
    monkeypatch.setattr(
        sys,
        "argv",
        ["marimo-mcp", "login", "--state-dir", str(state), "--executable", str(chrome)],
    )
    main()
    assert chrome.with_suffix(".args").read_text().splitlines() == [
        f"--user-data-dir={state / 'browser'}",
        HOME_URL,
    ]


async def _launch_options(profile):
    browser = Browser(profile, headless=True)
    launch = AsyncMock(return_value=Mock())
    browser._driver = Mock()
    browser._driver.chromium.launch_persistent_context = launch
    await browser._launch()
    return launch.await_args.kwargs


async def test_only_manual_login_uses_installed_browser_and_native_store(
    chrome, monkeypatch
):
    from marimo_mcp.login import login

    profile = chrome.parent / "browser"
    defaults = await _launch_options(profile)
    assert defaults == {"headless": True, "accept_downloads": True, "channel": None}
    # Both browsers are available, and the user chose Chromium.
    chromium = chrome.with_name("chromium")
    chromium.write_bytes(chrome.read_bytes())
    chromium.chmod(0o700)
    login(chrome.parent, str(chromium))
    (marker,) = profile.iterdir()
    assert marker.stat().st_mode & 0o777 == 0o600
    assert str(chromium) not in marker.read_text()
    options = await _launch_options(profile)
    assert options["executable_path"] == str(chromium)
    assert set(options["ignore_default_args"]) == {
        "--password-store=basic",
        "--use-mock-keychain",
    }
    monkeypatch.setenv("MARIMO_MCP_BROWSER_CHANNEL", "chrome-beta")
    override = await _launch_options(profile)
    assert override["channel"] == "chrome-beta" and not override.get("executable_path")
    assert override["ignore_default_args"] == options["ignore_default_args"]


async def test_custom_browser_requires_explicit_override_and_never_runs_saved_text(
    chrome, monkeypatch
):
    from marimo_mcp.login import login

    profile = chrome.parent / "browser"
    custom = chrome.rename(chrome.with_name("custom-browser"))
    login(chrome.parent, str(custom))
    with pytest.raises(ValueError, match="MARIMO_MCP_BROWSER_EXECUTABLE"):
        await _launch_options(profile)
    (marker,) = profile.iterdir()
    marker.write_text(str(custom))
    with pytest.raises(ValueError):
        await _launch_options(profile)
    login(chrome.parent, str(custom))
    monkeypatch.setenv("MARIMO_MCP_BROWSER_EXECUTABLE", str(custom))
    assert (await _launch_options(profile))["executable_path"] == str(custom)


def test_login_can_recover_after_stale_broker_socket(chrome):
    import socket

    from marimo_mcp.broker import _ipc_dir
    from marimo_mcp.login import login

    state = chrome.parent
    address = _ipc_dir(state) / "ui.sock"
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(address))
        sock.listen(1)
        with pytest.raises(RuntimeError, match="in use"):
            login(state, str(chrome))
    login(state, str(chrome))
    assert address.is_socket()
    assert chrome.with_suffix(".args").exists()
