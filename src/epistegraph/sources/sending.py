"""Read files of this computer into the library on another one.

`add` runs here. It finds the files and starts `epistegraph receive` there with ssh, which is
`receive`. Both talk in lines of JSON, and the bytes of the files go between them:

1. Here: the folders and files with the size and the checksum of each.
2. There: which of them it does not have yet, and which it has at another place.
3. Here: what to do with each of these, and then the bytes of those that are sent.
4. There: the lines of `epistegraph add`, which now reads the copies.

The reading runs there in a session of its own. So it goes on when the connection ends, as when the
computer here sleeps, and a later `add` shows its lines again. Ctrl+C stops it.
"""

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any, BinaryIO

from .. import config, system
from ..wording import count, one_line, why_failed
from . import files, source, there
from .copies import Computer, Copies, this
from .intake import Shelf, left_out

GOES_ON = "goes on by itself from here, also when this computer sleeps"
_PIECE = 1 << 20  # bytes
_SAY = 5.0  # seconds between two lines about the sending
# The job is a program of its own, so it gets the code that is installed when it starts.
_JOB = "from epistegraph.sources.sending import work; work()"


class NotReady(RuntimeError):
    """The other computer cannot do it yet, and the person does not want what it needs."""


# On the computer of the person.


@dataclass(frozen=True, slots=True)
class _Sent:
    """A file as it is told to the other computer."""

    path: Path
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class _Root:
    """A path that is added, with its files. `is_folder` is False for a file alone."""

    path: Path
    is_folder: bool
    files: list[_Sent]


def add(
    paths: Sequence[Path],
    settings: config.Settings,
    *,
    formulas: bool = False,
    again: bool = False,
    agree: Callable[[str], bool] = lambda question: False,
    say: Callable[[str], None] = print,
) -> int:
    """Read files, and all files in folders, into the library on `settings.library_on`.

    Returns the exit code of the reading there. Only what is not there yet is sent. The rules by
    which files of a folder are left out are used here, so what sounds like a key is never sent.

    `agree` is asked before Epistegraph or Docling are installed there, and before the sources of
    files that are gone are removed. Raises `NotReady` when it does not agree to an installation,
    and RuntimeError when the other computer cannot be reached or fails.
    """
    host = settings.library_on
    _prepare(host, agree, say)
    roots, missed = _roots(paths, settings, say)
    if not any(root.files or root.is_folder for root in roots):
        return 1
    kinds = {files.kind_of(some.path) or "text" for root in roots for some in root.files}
    asked = {
        "ask": "files",
        "model": settings.embed_model,
        "computer": asdict(this(settings)),
        "kinds": sorted(kinds),
        "again": again,
        "formulas": formulas,
        "roots": [
            {
                "path": str(root.path),
                "folder": root.is_folder,
                "files": [[str(some.path), some.size, some.sha256] for some in root.files],
            }
            for root in roots
        ],
    }
    while True:
        with _Line(host) as line:
            line.tell(asked)
            answer = line.hear()
            if answer.get("busy"):
                say(f"{host} is still reading what was sent before:")
            elif lacks := answer["lacks"]:
                pass
            else:
                gone = _gone(answer["gone"], answer["want"], agree)
                _send(line, roots, answer["want"], gone, host, say)
                code = _follow(line, host, say)
                return code or int(missed)
        if answer.get("busy"):
            follow(settings, say)
            continue
        size = "about 3 GB, or 8 GB with a graphics card" if lacks == "pdf" else "about 200 MB"
        what = "PDF files" if lacks == "pdf" else "documents"
        if not agree(f"{host} cannot read {what} yet. Install Docling there, {size}?"):
            raise NotReady(f"nothing was sent, because {host} cannot read {what}")
        if there.run(host, ["models", "install", lacks]):
            raise RuntimeError(f"Docling was not installed on {host}")


def follow(settings: config.Settings, say: Callable[[str], None] = print) -> int | None:
    """Show the lines of the reading that runs there until it ends. None when none runs."""
    with _Line(settings.library_on) as line:
        line.tell({"ask": "follow"})
        answer = line.hear()
        if not answer.get("busy"):
            return None
        return _follow(line, settings.library_on, say)


def _prepare(host: str, agree: Callable[[str], bool], say: Callable[[str], None]) -> None:
    """See that the Epistegraph there is the one that runs here."""
    done = subprocess.run(
        there.command(host, "receive", "--version"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode == 0:
        version, _, busy = done.stdout.strip().partition(" ")
        if version != there.version() and not busy:
            there.install(host, say)
        return
    lines = done.stderr.strip().splitlines()
    if done.returncode == 255:  # of ssh itself
        raise RuntimeError(f"{host} is not reached: {lines[-1] if lines else 'no answer'}")
    if done.returncode == 127 and not agree(
        f"Epistegraph is not on {host} yet. Install it there with uv?"
    ):
        raise NotReady(f"nothing was sent, because Epistegraph is not on {host}")
    there.install(host, say)


def _roots(
    paths: Sequence[Path], settings: config.Settings, say: Callable[[str], None]
) -> tuple[list[_Root], bool]:
    """Find the files. Returns also whether one that was named cannot be sent."""
    roots, missed = [], False
    for path in paths:
        path = Path(os.path.abspath(path))
        if path.is_dir():
            found = files.find(path, without=settings.home)
            sent, keys = [], 0
            for file in found.files:
                try:
                    sent.append(_look(file))
                except (OSError, ValueError):
                    keys += 1
            pdfs = sum(files.kind_of(some.path) == "pdf" for some in sent)
            of_them = f", {pdfs} of them PDF" if pdfs else ""
            say(one_line(f"{path}: {count(len(sent), 'file')} to look at{of_them}"))
            if found.left_out:
                say(one_line(f"  left out: {left_out(found)}"))
            if keys:
                say(f"  left out: {keys:,} that hold a private key or cannot be opened")
            roots.append(_Root(path, True, sent))
            continue
        try:
            roots.append(_Root(path, False, [_look(path)]))
        except (OSError, ValueError) as error:
            why = why_failed(error) if path.exists() else "not there"
            print(one_line(f"{path}: {why}"), file=sys.stderr)
            missed = True
    return roots, missed


def _look(file: Path) -> _Sent:
    """Raises ValueError for a file that must not leave this computer."""
    if (files.kind_of(file) or "text") in source.LINED:
        data = file.read_bytes()
        if files.holds_key(data):
            raise ValueError("holds a private key")
        return _Sent(file, len(data), hashlib.sha256(data).hexdigest())
    return _Sent(file, file.stat().st_size, source.checksum(file))


def _gone(gone: list[str], want: list[list], agree: Callable[[str], bool]) -> list[str]:
    """The files whose sources the person wants to remove, because they are not here any more."""
    moved = {origin for _, _, origin in want if origin}
    lost = [path for path in gone if path not in moved and not Path(path).is_file()]
    if not lost:
        return []
    names = ", ".join(Path(path).name for path in lost[:5]) + (", …" if lost[5:] else "")
    text = f"{count(len(lost), 'file')} {'is' if len(lost) == 1 else 'are'} gone"
    return lost if agree(f"{text}: {names}. Remove them from the sources?") else []


def _send(
    line: "_Line",
    roots: Sequence[_Root],
    want: list[list],
    gone: list[str],
    host: str,
    say: Callable[[str], None],
) -> None:
    """Send what the other computer wants. What it has at another place is moved there."""
    ways, sent = [], []
    for root, number, origin in want:
        some = roots[root].files[number]
        if origin is None:
            ways.append("send")
            sent.append(some)
        else:
            ways.append("copy" if not origin or Path(origin).is_file() else "move")
    line.tell({"ways": ways, "gone": gone})
    total = sum(some.size for some in sent)
    if sent:
        say(f"sending {count(len(sent), 'file')} to {host}, {_size(total)}")
    done, said = 0, time.monotonic()
    for some in sent:
        left = some.size
        try:
            data = open(some.path, "rb")
        except OSError as error:
            raise RuntimeError(f"{some.path}: {why_failed(error)}") from error
        with data:
            while left:
                piece = data.read(min(_PIECE, left))
                if not piece:
                    raise RuntimeError(f"{some.path} became shorter while it was sent")
                line.send(piece)
                left -= len(piece)
                done += len(piece)
                if time.monotonic() - said > _SAY:
                    say(f"  {_size(done)} of {_size(total)}")
                    said = time.monotonic()
    line.flush()


def _follow(line: "_Line", host: str, say: Callable[[str], None]) -> int:
    """Show the lines of the reading there, and return its exit code."""
    started = False
    try:
        while True:
            try:
                answer = line.hear()
            except EOFError as error:
                if not started:
                    raise RuntimeError(f"{host}: {error}") from None
                raise RuntimeError(
                    f"the connection to {host} ended, but the reading goes on there: "
                    "`epistegraph add` shows it again"
                ) from None
            if "code" in answer:
                return answer["code"]
            if "started" in answer:
                started = True
                say(f"{host} {GOES_ON}")
                continue
            say(answer["line"])
    except KeyboardInterrupt:
        if started:
            line.stop()
        raise


def _size(bytes: int) -> str:
    if bytes < 1e6:
        return f"{math.ceil(bytes / 1e3)} kB"
    return f"{bytes / 1e6:,.1f} MB" if bytes < 1e9 else f"{bytes / 1e9:,.1f} GB"


class _Line:
    """The connection to `receive` on the other computer."""

    def __init__(self, host: str) -> None:
        self._host = host

    def __enter__(self) -> "_Line":
        self._said = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            there.command(self._host, "receive"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._said,
            **system.apart(),  # so that Ctrl+C does not end ssh before the other side is told
        )
        return self

    def __exit__(self, *_: object) -> None:
        try:
            self._process.stdin.close()
        except OSError:
            pass
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process.stdout.close()
        self._said.close()

    def tell(self, what: dict[str, Any]) -> None:
        self.send(json.dumps(what).encode() + b"\n")
        self.flush()

    def send(self, data: bytes) -> None:
        try:
            self._process.stdin.write(data)
        except OSError:
            self._broken()

    def flush(self) -> None:
        try:
            self._process.stdin.flush()
        except OSError:
            self._broken()

    def _broken(self) -> None:
        """Say why the other side does not listen any more."""
        try:
            self.hear()
        except EOFError as error:
            raise RuntimeError(f"{self._host}: {error}") from None
        raise RuntimeError(f"the connection to {self._host} ended")

    def hear(self) -> dict[str, Any]:
        """The next answer. Raises EOFError when the connection ended, RuntimeError for an error."""
        line = self._process.stdout.readline()
        if not line.endswith(b"\n"):
            self._said.seek(0)
            said = self._said.read().decode("utf-8", "replace").strip().splitlines()
            raise EOFError(said[-1] if said else "the connection ended")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(f"{self._host}: {answer['error']}")
        return answer

    def stop(self) -> None:
        """Let the reading there stop, and wait for its last lines."""
        try:
            self.tell({"stop": True})
            while "code" not in self.hear():
                pass
        except (EOFError, RuntimeError):
            pass


# On the computer with the library.


def receive(settings: config.Settings, asked: BinaryIO, answers: IO[str]) -> None:
    """Take files from another computer, read them, and send the lines of the reading back."""

    def answer(**values: Any) -> None:
        print(json.dumps(values), file=answers, flush=True)

    try:
        about = json.loads(asked.readline())
        if system.is_taken(settings.busy):
            answer(busy=True)
            if about["ask"] == "follow":
                if (_folder(settings) / "code").is_file():
                    time.sleep(1)  # it is ending
                _show(settings, asked, answer)
            return
        if about["ask"] == "follow":
            answer(busy=False)
            return
        listed = _take(settings, about, asked, answer)
        if listed is not None:
            _start(settings, listed)
            _show(settings, asked, answer)
    except (BrokenPipeError, EOFError):  # the other computer is gone
        pass
    except (RuntimeError, ValueError, OSError) as error:
        try:
            answer(error=why_failed(error))
        except BrokenPipeError:
            pass


def _take(
    settings: config.Settings, about: dict, asked: BinaryIO, answer: Callable[..., None]
) -> dict | None:
    """Bring the copies up to date. Returns what is to be read, None when something is missing."""
    from ..models import setup  # loaded only when used

    if about["model"] != settings.embed_model:
        raise ValueError(
            f"its passages are embedded with {settings.embed_model}, and questions with "
            f"{about['model']}: the setting embed_model must be the same on both"
        )
    lacks = setup.lacks_reader(settings, about["kinds"])
    if lacks:
        answer(lacks=lacks)
        return None
    copies, shelf = Copies(settings.copies), Shelf(settings.sources)
    computer = Computer(**about["computer"])
    copies.meet(computer)
    sums = {card.file: card.sha256 for card in shelf.cards.values() if card.kind != "wiki"}
    roots, want, gone = [], [], []
    for r, root in enumerate(about["roots"]):
        folder = copies.of(computer, root["path"])
        rows = [(copies.of(computer, path), size, sum) for path, size, sum in root["files"]]
        roots.append((folder, root["folder"], rows))
        for n, (copy, size, sum) in enumerate(rows):
            if copy.is_file() and copy.stat().st_size == size:
                if (sums.get(str(copy)) or source.checksum(copy)) == sum:
                    continue
            same = shelf.by_sum.get(sum)
            card = shelf.cards.get(same) if same else None
            if card is None or not Path(card.file).is_file():
                want.append([r, n, None])
                continue
            origin = copies.origin(card.file)
            mine = origin and origin[0].id == computer.id
            want.append([r, n, origin[1] if mine else ""])
        if root["folder"]:
            now = {str(copy) for copy, _, _ in rows}
            for number in shelf.within(folder):
                file = shelf.cards[number].file
                if file not in now and (origin := copies.origin(file)):
                    gone.append(origin[1])
    answer(lacks="", want=want, gone=gone)
    said = json.loads(_whole_line(asked))
    for (r, n, origin), way in zip(want, said["ways"], strict=True):
        copy, size, sum = roots[r][2][n]
        if way == "send":
            _take_file(asked, copy, size, sum)
            continue
        card = shelf.cards[shelf.by_sum[sum]]
        old = copies.of(computer, origin) if origin else Path(card.file)
        if way == "move":
            copies.move(old, copy)
        else:
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.unlink(missing_ok=True)
            os.link(old, copy)
    for path in said["gone"]:
        if path in gone:
            copies.drop(copies.of(computer, path))
    return {
        "again": about["again"],
        "formulas": about["formulas"],
        "paths": [str(folder) for folder, _, _ in roots],
        "listed": {
            str(folder): [str(copy) for copy, _, _ in rows]
            for folder, is_folder, rows in roots
            if is_folder
        },
    }


def _whole_line(asked: BinaryIO) -> bytes:
    line = asked.readline()
    if not line.endswith(b"\n"):
        raise EOFError
    return line


def _take_file(asked: BinaryIO, copy: Path, size: int, sum: str) -> None:
    """Write the next bytes as a file, whole or not at all."""
    copy.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=copy.parent, prefix=".coming-")
    try:
        made = hashlib.sha256()
        with open(handle, "wb") as new:
            left = size
            while left:
                piece = asked.read(min(_PIECE, left))
                if not piece:
                    raise EOFError
                new.write(piece)
                made.update(piece)
                left -= len(piece)
        if made.hexdigest() != sum:
            raise ValueError(f"{copy.name} changed while it was sent, run the command again")
        os.replace(name, copy)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _folder(settings: config.Settings) -> Path:
    """The folder of the reading: what it does, its number, its lines and how it ended."""
    return settings.home / "reading"


def _start(settings: config.Settings, listed: dict) -> None:
    """Start the reading in a session of its own."""
    folder = _folder(settings)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "code").unlink(missing_ok=True)
    (folder / "asked.json").write_text(json.dumps(listed), encoding="utf-8")
    with open(folder / "lines", "wb") as lines:
        job = subprocess.Popen(
            [sys.executable, "-P", "-u", "-c", _JOB],
            stdin=subprocess.DEVNULL,
            stdout=lines,
            stderr=lines,
            cwd=settings.home,
            **system.apart(),
        )
    (folder / "pid").write_text(str(job.pid), encoding="utf-8")


def work() -> None:
    """Do what `_start` has written down. This is a program."""
    from .. import cli

    settings = config.read()
    folder = _folder(settings)
    code: Any = 1
    try:
        cli.main(["add", "--listed", str(folder / "asked.json"), "--here", "--yes"])
        code = 0
    except SystemExit as end:
        if isinstance(end.code, str):
            print(end.code, file=sys.stderr)
        code = end.code if isinstance(end.code, int) else int(end.code is not None)
    finally:
        (folder / "code").write_text(str(code), encoding="utf-8")


def _show(settings: config.Settings, asked: BinaryIO, answer: Callable[..., None]) -> None:
    """Send the lines of the reading until it ends or the other computer is gone."""
    folder = _folder(settings)
    try:
        pid = int((folder / "pid").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pid = 0
    if not pid or not (_runs(pid) or (folder / "code").is_file()):
        # An `add` that was called on this computer itself has the lock.
        raise ValueError("files are being read there now, try again later")
    left = threading.Event()

    def listen() -> None:
        while line := asked.readline():
            if json.loads(line).get("stop"):
                try:
                    os.killpg(pid, signal.SIGINT)
                except (ProcessLookupError, PermissionError):
                    pass
        left.set()

    threading.Thread(target=listen, daemon=True).start()
    answer(started=True)
    copies = Copies(settings.copies)
    with _tail(folder / "lines") as more:
        while not left.is_set():
            # In this order, so that the last lines are not lost.
            ended = (folder / "code").is_file() or not _runs(pid)
            for line in more():
                if line := line.rstrip("\r").rpartition("\r")[2].rstrip():  # the end of a bar
                    answer(line=copies.as_there(line))
            if ended:
                file = folder / "code"
                answer(code=int(file.read_text(encoding="utf-8")) if file.is_file() else 1)
                return
            time.sleep(0.3)


@contextmanager
def _tail(file: Path) -> Iterator[Callable[[], list[str]]]:
    with open(file, "rb") as lines:
        rest = b""

        def more() -> list[str]:
            nonlocal rest
            *whole, rest = (rest + lines.read()).split(b"\n")
            return [line.decode("utf-8", "replace") for line in whole]

        yield more


def _runs(pid: int) -> bool:
    try:
        # A child of this program that ended stays until it is asked for.
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def doing(settings: config.Settings) -> str:
    """The last line of the reading that runs on this computer, "" when none runs."""
    if not system.is_taken(settings.busy):
        return ""
    try:
        lines = (_folder(settings) / "lines").read_text("utf-8", "replace").strip().splitlines()
    except OSError:
        lines = []
    return lines[-1].strip() if lines else "reading files"
