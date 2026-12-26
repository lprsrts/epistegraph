"""Turn texts into vectors, with the embeddings server."""

import json
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import IO, Any
from urllib.parse import urlsplit

import numpy
from numpy.typing import NDArray

from .. import config
from ..sources.passage import Vector

_WAITS = (1, 2, 4, 8)  # seconds between the tries
_TIMEOUT = 300  # seconds for one try
_CONTEXT_EXCEEDED = "Context size has been exceeded"


class Refused(Exception):
    """The server does not take this input, and would not take it on another try.

    `code`: the HTTP status. `answer`: the start of the server's answer, at most 500 characters.
    """

    def __init__(self, code: int, answer: str) -> None:
        super().__init__(f"HTTP {code}: {answer}")
        self.code = code
        self.answer = answer


def headers(server: Any) -> dict[str, str]:
    """The headers of a request to a `jobs.Server`."""
    return _headers(server.key)


def _headers(key: str | None) -> dict[str, str]:
    some = {"Content-Type": "application/json"}
    return some | {"Authorization": f"Bearer {key}"} if key else some


@contextmanager
def reach(url: str, ssh: str | None = None, *, wait: float = 15.0) -> Iterator[Callable[[], str]]:
    """Give the block a function that returns the address to ask instead of `url`.

    Without `ssh` that is `url` itself. `ssh` is the name of a host as the program ssh takes it.
    Then the first call starts ssh, which forwards a free port of this computer to the host and the
    port of `url`, as they are seen from the other machine. The call waits until the port takes a
    connection. Later calls return the same address. When the block ends, ssh is ended. When the
    function was never called, ssh was never started.

    The function raises RuntimeError when ssh ends before the port answers, and when the port does
    not answer within `wait` seconds. The message names the host and the reason. When there is no
    program ssh, the error of the system passes through.
    """
    if ssh is None:
        yield lambda: url
        return
    process: subprocess.Popen[bytes] | None = None
    there = ""
    closed = False  # a thread can still ask after the end of the block

    def address() -> str:
        nonlocal process, there
        if closed:
            raise RuntimeError("the connection is closed")
        if not there:
            port = _free_port()
            # A file and not a pipe: nobody reads a pipe while ssh runs, and a full one stops ssh.
            with tempfile.TemporaryFile() as said:
                process = subprocess.Popen(
                    _forward(url, ssh, port),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=said,
                )
                if reason := _why_closed(process, port, said, wait):
                    _end(process)
                    raise RuntimeError(f"ssh does not reach {ssh}: {reason}")
            if closed:
                _end(process)
                raise RuntimeError("the connection is closed")
            parts = urlsplit(url)
            user, at, _ = parts.netloc.rpartition("@")
            there = parts._replace(netloc=f"{user}{at}127.0.0.1:{port}").geturl()
        return there

    try:
        yield address
    finally:
        closed = True
        if process is not None:
            _end(process)


def _free_port() -> int:
    with socket.socket() as some:
        some.bind(("127.0.0.1", 0))
        return some.getsockname()[1]


def _forward(url: str, ssh: str, port: int) -> list[str]:
    """The command that forwards `port` to the host and the port of `url`."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:  # an IPv6 address
        host = f"[{host}]"
    far = parts.port or (443 if parts.scheme == "https" else 80)
    command = ["ssh", "-N", "-L", f"127.0.0.1:{port}:{host}:{far}"]
    for option in (
        "ExitOnForwardFailure=yes",
        "BatchMode=yes",
        "ConnectTimeout=10",
        "ServerAliveInterval=30",
        # A connection that ssh shares with other calls would keep the forward after this one ends.
        "ControlPath=none",
    ):
        command += ["-o", option]
    return [*command, "--", ssh]


def _why_closed(
    process: subprocess.Popen[bytes], port: int, said: IO[bytes], wait: float
) -> str | None:
    """Wait until the port answers and return None, or say why it does not.

    `said` is the file with what the process writes to stderr.
    """
    end = time.monotonic() + wait
    while process.poll() is None:
        if _answers(port):
            return None
        if time.monotonic() >= end:
            return f"no connection within {wait:g} seconds"
        time.sleep(0.05)
    said.seek(0)
    lines = [line.strip() for line in said.read().decode("utf-8", errors="replace").splitlines()]
    return next(filter(None, reversed(lines)), f"it ended with status {process.returncode}")


def _answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1) as line:
            # While nobody listens on a free port, the system can join a connection to itself.
            return line.getsockname() != line.getpeername()
    except OSError:
        return False


def _end(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    try:
        process.wait(3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def embed(
    text: str,
    *,
    url: str = config.EMBED_URL,
    model: str = config.EMBED_MODEL,
    prefix: str = "",
    dim: int | None = None,
) -> Vector:
    """Return the vector of `prefix + text`, scaled to length 1.

    The text goes to `url` in one POST. A failed try is repeated, up to 5 tries with waits of 1, 2,
    4 and 8 seconds between them. When the fifth try fails, its error is raised.

    Raises RuntimeError when `dim` is given and the vector has another length.
    """
    body = json.dumps({"model": model, "input": [prefix + text]}).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    numbers = _ask_with_retries(request)
    if dim is not None and len(numbers) != dim:
        raise RuntimeError(f"the server returned {len(numbers)} numbers, expected {dim}")
    vector = numpy.array(numbers, dtype=numpy.float64)
    # A vector of zeros has no direction, so it cannot get length 1. It stays as it is.
    length = numpy.linalg.norm(vector) or 1.0
    return (vector / length).astype(numpy.float32)


def many(
    texts: Sequence[str],
    *,
    url: str = config.EMBED_URL,
    model: str = config.EMBED_MODEL,
    prefix: str = "",
    dim: int | None = None,
    key: str | None = None,
    patient: bool = True,
) -> NDArray[numpy.float32]:
    """Return the vectors of several texts, from one call of the server.

    The result has one row for each text, in the order of `texts`, each scaled to length 1. `prefix`
    goes in front of each text, and `key` is that of a server that asks for one. No texts: the
    server is not called, and the result has no rows.

    A failed try, or an answer that cannot be read, is repeated as in `embed`, unless `patient` is
    False: whoever only looks whether a server is there must not wait. These are not repeated:

    - `Refused`: the server does not take the input (HTTP status 400, or 500 for a text that is too
      long).
    - RuntimeError: the answer does not have exactly one vector for each text, the vectors differ in
      length, or their length is not `dim`.
    """
    if len(texts) == 0:
        return numpy.zeros((0, dim or 0), dtype=numpy.float32)
    body = json.dumps({"model": model, "input": [prefix + text for text in texts]}).encode()
    request = urllib.request.Request(url, data=body, headers=_headers(key), method="POST")
    entries = _ask_many_with_retries(request) if patient else _ask_many(request)
    if len(entries) != len(texts):
        raise RuntimeError(f"the server returned {len(entries)} embeddings, expected {len(texts)}")
    by_index = {entry["index"]: entry["embedding"] for entry in entries}
    if by_index.keys() != set(range(len(texts))):
        raise RuntimeError(f"the indexes of the answer are not 0 to {len(texts) - 1}, each once")
    expected = len(by_index[0]) if dim is None else dim
    for i, numbers in by_index.items():
        if len(numbers) != expected:
            raise RuntimeError(
                f"the server returned {len(numbers)} numbers for text {i}, expected {expected}"
            )
    rows = numpy.array([by_index[i] for i in range(len(texts))], dtype=numpy.float64)
    lengths = numpy.linalg.norm(rows, axis=1, keepdims=True)
    # A row of zeros has no direction, so it stays as it is.
    lengths[lengths == 0] = 1.0
    return (rows / lengths).astype(numpy.float32)


def _ask_with_retries(request: urllib.request.Request) -> list[float]:
    for wait in _WAITS:
        try:
            return _ask(request)
        except Exception:
            time.sleep(wait)
    return _ask(request)


def _ask(request: urllib.request.Request) -> list[float]:
    # An answer that cannot be read counts as a failed try, like no answer at all.
    with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
        return json.load(response)["data"][0]["embedding"]


def _ask_many_with_retries(request: urllib.request.Request) -> list[dict]:
    for wait in _WAITS:
        try:
            return _ask_many(request)
        except Refused:
            raise
        except Exception:
            time.sleep(wait)
    return _ask_many(request)


def _ask_many(request: urllib.request.Request) -> list[dict]:
    """Return the entries of `data`, each with an `index` and an `embedding`."""
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
            entries = json.load(response)["data"]
    except urllib.error.HTTPError as error:
        answer = error.read().decode("utf-8", errors="replace")
        if error.code == 400 or (error.code == 500 and _CONTEXT_EXCEEDED in answer):
            raise Refused(error.code, answer[:500]) from error
        raise
    if not isinstance(entries, list) or not all(_is_readable(entry) for entry in entries):
        raise ValueError("the answer of the server cannot be read: `data` has another form")
    return entries


def _is_readable(entry: object) -> bool:
    # `type(...)` and not `isinstance`, because True and False are instances of int.
    return (
        isinstance(entry, dict)
        and type(entry.get("index")) is int
        and isinstance(entry.get("embedding"), list)
        and all(type(number) in (int, float) for number in entry["embedding"])
    )
