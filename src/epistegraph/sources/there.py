"""Run Epistegraph on another computer, which is reached with ssh, and put it there.

The program there is always made from the one that runs here, so that both understand each other,
also when this one is run from a folder with changed code. Its version says from which code it was
made: 0.1.0+c1f3a9d07b52.
"""

import base64
import hashlib
import importlib.metadata
import io
import re
import shlex
import subprocess
import zipfile
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path

NAME = "epistegraph"
# ssh runs no login shell, so the folder where uv puts programs is often not in PATH.
_PATH = 'PATH="$HOME/.local/bin:$PATH"'
PROGRAM = f"{_PATH} exec {NAME}"
SSH = (
    "ssh",
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=15",
)
_WAIT = 600  # seconds for the installation
_NO_UV = 9
_INSTALL = (
    f"export {_PATH}; command -v uv > /dev/null || exit {_NO_UV}; "
    'd=$(mktemp -d) && cat > "$d"/%s && uv tool install --quiet --force --python 3.13 "$d"/%s; '
    's=$?; rm -r "$d"; exit $s'
)


def command(host: str, *words: str) -> list[str]:
    """The command that runs Epistegraph there with these words."""
    return [*SSH, "--", host, f"{PROGRAM} {shlex.join(words)}"]


def run(host: str, words: Sequence[str]) -> int:
    """Run a command there without a terminal, and show its lines. Returns its exit code."""
    return subprocess.run(command(host, *words), stdin=subprocess.DEVNULL).returncode


@cache
def version() -> str:
    """The version of the code that runs here."""
    # What was put here by `install` has it in its number.
    now = importlib.metadata.version(NAME)
    if "+" in now:
        return now
    sum = hashlib.sha256()
    for name, data in _files():
        sum.update(f"{name}\0{len(data)}\0".encode() + data)
    return f"{now}+{sum.hexdigest()[:12]}"


def install(host: str, say: Callable[[str], None]) -> None:
    """Put the program that runs here on the other computer. Raises RuntimeError."""
    say(f"{host} gets this version of Epistegraph, {version()}")
    name = f"{NAME}-{version()}-py3-none-any.whl"
    try:
        done = subprocess.run(
            [*SSH, "--", host, _INSTALL % (name, name)],
            input=_wheel(),
            capture_output=True,
            timeout=_WAIT,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Epistegraph was not installed on {host}: {error}") from None
    if done.returncode == _NO_UV:
        raise RuntimeError(
            f"uv is not on {host}. Install it there as https://docs.astral.sh/uv says, and run "
            "this again"
        )
    if done.returncode:
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
        why = lines[-1] if lines else f"status {done.returncode}"
        raise RuntimeError(f"Epistegraph was not installed on {host}: {why}")


def _files() -> list[tuple[str, bytes]]:
    """The files of the program that runs here, by their names in a package."""
    root = Path(__file__).resolve().parent.parent
    return [
        (f"{NAME}/{path.relative_to(root).as_posix()}", path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in (".py", ".js") and "__pycache__" not in path.parts
    ]


def _wheel() -> bytes:
    """A package of the program that runs here, as pip and uv install it."""
    about = importlib.metadata.distribution(NAME)
    folder = f"{NAME}-{version()}.dist-info"
    text = about.read_text("METADATA")
    metadata = re.sub("(?m)^Version: .*$", f"Version: {version()}", text, count=1)
    wheel = "Wheel-Version: 1.0\nGenerator: epistegraph\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    files = [
        *_files(),
        (f"{folder}/METADATA", metadata.encode()),
        (f"{folder}/WHEEL", wheel.encode()),
        (f"{folder}/entry_points.txt", about.read_text("entry_points.txt").encode()),
    ]
    record = ""
    for name, data in files:
        sum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        record += f"{name},sha256={sum},{len(data)}\n"
    files.append((f"{folder}/RECORD", f"{record}{folder}/RECORD,,\n".encode()))
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files:
            archive.writestr(name, data)
    return packed.getvalue()
