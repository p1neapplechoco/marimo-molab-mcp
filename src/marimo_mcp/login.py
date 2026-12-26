"""Open an ordinary browser for manual sign-in to the dedicated owner profile."""

import hashlib
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

_MARKER = ".marimo-mcp-manual-login"
_BUSY = (
    "The Molab browser profile appears to be in use. Wait until all owner clients "
    "and the dedicated browser can safely close, then retry login. "
    "Use list_connections and reconnect_kernel for an already paired notebook."
)


@contextmanager
def _exclusive_login(state: Path):
    """Reserve the profile even while the browser or its broker is starting up."""
    if os.name != "posix":
        yield
        return

    import fcntl

    from .broker import _ipc_dir

    directory = _ipc_dir(state)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(_BUSY) from None
        address = directory / "ui.sock"
        if os.path.lexists(address):
            if address.is_symlink() or not address.is_socket():
                raise RuntimeError(_BUSY)
            # A crashed broker can leave a socket. Only the broker removes it.
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(0.5)
                try:
                    probe.connect(str(address))
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
                else:
                    raise RuntimeError(_BUSY)
        yield
    finally:
        os.close(fd)


def _browser_id(binary: str) -> str:
    return hashlib.sha256(os.fsencode(os.path.realpath(binary))).hexdigest()


def _browser_executable(executable: str | None, expected: str | None = None) -> str:
    if executable is not None:
        candidates = [os.path.expanduser(executable)]
    else:
        candidates = [
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
        ]
        if sys.platform == "darwin":
            candidates.extend(
                f"/Applications/{name}.app/Contents/MacOS/{name}"
                for name in ("Google Chrome", "Chromium")
            )
        elif os.name == "nt":
            candidates.extend(
                str(Path(os.environ[key]) / "Google/Chrome/Application/chrome.exe")
                for key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
                if key in os.environ
            )
    for candidate in candidates:
        if (path := shutil.which(candidate)) and (
            expected is None or _browser_id(path) == expected
        ):
            return os.path.abspath(path)
    if expected is not None:
        raise ValueError(
            "Cannot locate the browser used for manual login. Set MARIMO_MCP_BROWSER_EXECUTABLE "
            "to its path or repeat login with an installed Chrome or Chromium."
        )
    raise ValueError(
        "Cannot find Chrome or Chromium. Pass --executable with the path to the installed browser."
    )


def owner_launch_options(profile: Path) -> dict:
    """Keep normal Playwright defaults unless this profile used manual sign-in."""
    channel = os.getenv("MARIMO_MCP_BROWSER_CHANNEL") or None
    options = {"channel": channel}
    marker = profile / _MARKER
    try:
        info = marker.lstat()
    except FileNotFoundError:
        return options
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_size != 64
        or (os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077))
    ):
        raise ValueError("Invalid manual login marker. Repeat marimo-mcp login.")
    # Use the same OS key store as the ordinary interactive browser.
    options["ignore_default_args"] = ["--password-store=basic", "--use-mock-keychain"]
    if not channel:
        explicit = os.getenv("MARIMO_MCP_BROWSER_EXECUTABLE") or None
        options["executable_path"] = _browser_executable(
            explicit, None if explicit else marker.read_text(encoding="ascii")
        )
    return options


def login(state_dir: Path, executable: str | None = None) -> None:
    """Wait for the user to sign in and close the browser before starting an owner."""
    from .browser import HOME_URL, ensure_private_profile

    binary = _browser_executable(executable)
    state = state_dir.expanduser().absolute()
    profile = state / "browser"
    ensure_private_profile(profile)
    with _exclusive_login(state):
        # Chromium uses a symlink to a host and PID that doesn't resolve as a file.
        if os.path.lexists(profile / "SingletonLock"):
            raise RuntimeError(_BUSY)
        print(
            "Sign in to Molab in the dedicated browser. Close its windows before starting the MCP owner.",
            file=sys.stderr,
        )
        result = subprocess.run(
            [binary, f"--user-data-dir={profile}", HOME_URL], check=False
        )
        if result.returncode:
            raise RuntimeError(
                f"The browser exited with code {result.returncode}. "
                "Run login from a desktop session with an installed Chrome or Chromium browser."
            )
        # Remember only the browser identity. Never run a path read from the profile.
        with tempfile.NamedTemporaryFile(dir=profile, mode="w", delete=False) as tmp:
            tmp.write(_browser_id(binary))
        Path(tmp.name).replace(profile / _MARKER)
