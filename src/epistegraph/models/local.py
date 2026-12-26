"""Run llama.cpp on this computer, only as long as it is needed."""

import json
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .. import config, system

_PLACES = ("/opt/homebrew/bin", "/usr/local/bin", "~/.local/bin")
_GOMP = {  # how to install the library that lets it use all cores
    "apt-get": "apt-get install libgomp1",
    "dnf": "dnf install libgomp",
    "zypper": "zypper install libgomp1",
    "pacman": "pacman -S gcc-libs",
}
_WAIT = 180  # seconds for a model to be loaded


def program(settings: config.Settings) -> Path | None:
    """Return the server of llama.cpp: the one of the person, or the one that was installed."""
    if found := shutil.which("llama-server"):
        return Path(found)
    name = "llama-server.exe" if system.WINDOWS else "llama-server"
    # The usual places too: a program that was not started in a shell can have a short PATH.
    some = [Path(place).expanduser() / name for place in _PLACES]
    some += settings.llama.rglob(name) if settings.llama.is_dir() else []
    return next((path for path in some if path.is_file()), None)


def check(settings: config.Settings) -> None:
    """Start the server only to ask for its version. Raises RuntimeError for a missing library."""
    try:
        done = subprocess.run(
            [str(program(settings)), "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return  # the start with a model says more
    if done.returncode and (lack := _missing_library(done.stderr)):
        raise RuntimeError(lack)


def _missing_library(said: str) -> str:
    """How to get the library of the system that Linux did not find, or ""."""
    found = re.search(r"error while loading shared libraries: ([^:\s]+)", said)
    if not found:
        return ""
    text = f"llama.cpp needs {found[1]}, which this system does not have"
    if found[1].startswith("libgomp"):
        for tool, how in _GOMP.items():
            if shutil.which(tool):
                return f"{text}. Install it with `sudo {how}`, and then do this again"
    return f"{text}. Install the package with it, and then do this again"


@contextmanager
def running(command: Callable[[], list[str]], logs: Path) -> Iterator[Callable[[], str]]:
    """Give the block a function that returns the address of a server on this computer.

    The first call starts it with `command`, and a later one starts it again when it ended. With the
    block it is ended. The function raises RuntimeError when the server does not start.
    """
    process: subprocess.Popen[bytes] | None = None
    there = ""
    closed = False  # a thread can still ask after the end of the block

    def address() -> str:
        nonlocal process, there
        if closed:
            raise RuntimeError("the server is closed")
        if process is not None and process.poll() is None:
            return there
        parts = command()
        with socket.socket() as some:
            some.bind(("127.0.0.1", 0))
            port = some.getsockname()[1]
        log = logs / f"{parts[parts.index('--alias') + 1]}.log"
        with log.open("wb") as out:
            process = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).with_name("guard.py")), *parts]
                + ["--host", "127.0.0.1", "--port", str(port)],
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=out,
                **system.apart(),  # so that Ctrl+C does not end it before the work
            )
        there = f"http://127.0.0.1:{port}"
        end = time.monotonic() + _WAIT
        while not _is_ready(there):
            if closed or process.poll() is not None or time.monotonic() > end:
                _end(process)
                raise RuntimeError(f"the model does not start on this computer: {_last(log)}")
            time.sleep(0.1)
        return there

    try:
        yield address
    finally:
        closed = True
        if process is not None:
            _end(process)


def _is_ready(address: str) -> bool:
    try:
        with urllib.request.urlopen(f"{address}/health", timeout=2) as response:
            return json.load(response).get("status") == "ok"
    except (OSError, ValueError, AttributeError):
        return False


def _end(process: subprocess.Popen[bytes]) -> None:
    """Close the pipe, so that the guard ends the server."""
    process.stdin.close()
    try:
        process.wait(8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _last(log: Path) -> str:
    """The last line of the log with an error, or its last line."""
    if lack := _missing_library(log.read_text(errors="replace")):
        return lack
    lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
    wrong = [line for line in lines if "error" in line.lower() or "failed" in line.lower()]
    return f"{(wrong or lines or ['it said nothing'])[-1][:300]} (more in {log})"
