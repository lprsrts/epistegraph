"""See, start and stop the model servers on another computer, when they are Docker containers."""

import json
import shlex
import subprocess
from dataclasses import dataclass
from urllib.parse import urlsplit

_TIMEOUT = 40  # seconds
_LOOK = (
    "docker ps -aq | xargs -r docker inspect --format "
    "'{{.Name}}\t{{.State.Running}}\t{{json .HostConfig.PortBindings}}'"
)


@dataclass(frozen=True, slots=True)
class Container:
    name: str
    running: bool


def _ssh(host: str, command: str) -> str:
    """Run a command there and return what it writes. Raises RuntimeError with the reason."""
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    try:
        done = subprocess.run(
            ["ssh", *options, "--", host, command],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{host} did not answer within {_TIMEOUT} seconds") from None
    if done.returncode:
        lines = done.stderr.strip().splitlines()
        raise RuntimeError(f"{host}: {lines[-1] if lines else f'status {done.returncode}'}")
    return done.stdout


def container(host: str, url: str) -> Container | None:
    """Return the container that serves the port of the address, or None when there is none.

    Raises RuntimeError when the computer is not reached or has no Docker.
    """
    parts = urlsplit(url)
    port = str(parts.port or (443 if parts.scheme == "https" else 80))
    found = []
    for line in _ssh(host, _LOOK).splitlines():
        name, running, ports = line.split("\t")
        bound = [some for row in (json.loads(ports) or {}).values() for some in row or ()]
        if any(some.get("HostPort") == port for some in bound):
            found.append(Container(name.removeprefix("/"), running == "true"))
    # Several can be made for one port, but only one of them can run.
    return next((some for some in found if some.running), found[0] if found else None)


def start(host: str, name: str) -> None:
    _ssh(host, f"docker start {shlex.quote(name)}")


def stop(host: str, name: str) -> None:
    _ssh(host, f"docker stop {shlex.quote(name)}")
