"""What is done in another way on macOS, Linux and Windows."""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"


def python_of(venv: Path) -> Path:
    """The Python of a virtual environment."""
    return venv / "Scripts" / "python.exe" if WINDOWS else venv / "bin" / "python"


def apart() -> dict[str, Any]:
    """The options of Popen for a program that Ctrl+C on the terminal does not reach."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def interrupt(process: subprocess.Popen) -> None:
    """Send Ctrl+C to a program that was started with `apart`, and to those that it started."""
    try:
        if WINDOWS:
            # Only this one can be sent to a group. `listen` makes it a KeyboardInterrupt there.
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGINT)
    except (ProcessLookupError, PermissionError):
        pass


def listen() -> None:
    """Prepare a command: take `interrupt` as Ctrl+C, and write UTF-8 to a pipe."""
    # A program that was started in the background of a shell would ignore it.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if WINDOWS:
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def open_file(file: Path, as_text: bool = False) -> None:
    """Open a file with the program that belongs to it. Raises RuntimeError."""
    try:
        if WINDOWS:
            os.startfile(file)
            return
        command = ["open", *(["-t"] if as_text else [])] if MAC else ["xdg-open"]
        subprocess.run([*command, str(file)], check=True, capture_output=True, timeout=60)
    except (subprocess.SubprocessError, OSError) as error:
        raise RuntimeError(f"{file} could not be opened") from error


def browser() -> Path | None:
    """The program of the browser of the person on Linux or Windows, None when it is not found.

    The page in an address such as file.pdf#page=12 is lost when the system opens it, and only the
    browser itself takes it.
    """
    if WINDOWS:
        return _browser_of_windows()
    names = []
    if asking := shutil.which("xdg-settings"):
        try:
            done = subprocess.run(
                [asking, "get", "default-web-browser"], capture_output=True, text=True, timeout=10
            )
            names = [done.stdout.strip().removesuffix(".desktop")]
        except (subprocess.SubprocessError, OSError):
            pass
    names += ["x-www-browser", "firefox", "google-chrome", "chromium", "brave-browser"]
    return next((Path(found) for name in names if name and (found := shutil.which(name))), None)


def _browser_of_windows() -> Path | None:
    import re
    import winreg

    chosen = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, chosen) as key:
            name = winreg.QueryValueEx(key, "ProgId")[0]
        command = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, rf"{name}\shell\open\command")
    except OSError:
        return None
    found = re.match(r'"([^"]+)"|(\S+)', command)
    path = Path(found[1] or found[2]) if found else None
    return path if path and path.is_file() else None


def cell() -> tuple[int, int]:
    """The width and the height of a sign in the terminal, in pixels."""
    try:
        import fcntl  # not on Windows
        import struct
        import termios

        size = fcntl.ioctl(1, termios.TIOCGWINSZ, b"\0" * 8)
        rows, columns, wide, high = struct.unpack("HHHH", size)
        if wide and high:
            return wide // columns, high // rows
    except (ImportError, OSError, ZeroDivisionError):
        pass
    return 16, 34
