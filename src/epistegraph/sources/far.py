"""A library that another computer holds, and the search over it and the one that is here.

A whole Wikipedia does not fit on every computer. So another one can read it, keep it and search in
it, and only the passages that were found come here. Epistegraph is installed there too: `serve` is
what `epistegraph serve` does there, `Far` starts it with ssh and asks it, and `Joined` puts its
passages together with those of the map that is here.

Both talk in lines of JSON over the input and output of ssh, so no port is opened. Nothing can be
changed that way. Sources are added with Epistegraph on the other computer.

The numbers of the sources there begin anew at 1. So that each source has one number, `FAR` is added
to them here, and `FAR * PAGES` to the ids of their pages.
"""

import json
import queue
import subprocess
import tempfile
import threading
import time
from base64 import b64decode, b64encode
from collections.abc import Callable, Collection, Iterable
from dataclasses import asdict, replace
from typing import IO, Any, Self

import numpy

from .. import config
from . import link, source
from .map import Map
from .passage import Near, Passage, Place, Vector
from .source import PAGES, Card

FAR = 1_000_000
_PAGES = FAR * PAGES
_SPEAKS = 1  # goes up when one side would not understand the other any more
_WAIT = 90.0  # seconds for an answer
_AGAIN = 30.0  # seconds until a computer that was not reached is tried again
# ssh runs no login shell, so the folder where uv puts programs is often not in PATH.
PROGRAM = 'PATH="$HOME/.local/bin:$PATH" exec epistegraph'


class Away(RuntimeError):
    """The other computer does not answer, or cannot. The message says why."""


def is_far(number: int) -> bool:
    """Whether the source with this number is on the other computer."""
    return number >= FAR


# On the computer with the library.


def serve(settings: config.Settings, asked: IO[str], answers: IO[str]) -> None:
    """Answer the lines of `asked` until they end."""
    map: Map | None = None
    stamp: tuple[int, ...] = ()
    files = (settings.map, settings.map.with_suffix(".par.json"))
    try:
        for line in asked:
            try:
                question = json.loads(line)
                if not settings.map.is_file():
                    raise ValueError("no source is read there yet")
                # The map changes when sources are added there.
                now = tuple(file.stat().st_mtime_ns for file in files if file.is_file())
                if map is None or now != stamp:
                    if map:
                        map.close()
                    map = None
                    map, stamp = Map(settings.map), now
                answer = {"answer": _answer(settings, map, **question)}
            except Exception as error:
                answer = {"error": str(error) or type(error).__name__}
            print(json.dumps(answer), file=answers, flush=True)
    finally:
        if map:
            map.close()


def _answer(settings: config.Settings, map: Map, ask: str, **given: Any) -> Any:
    match ask:
        case "hello":
            about = json.loads(settings.map.with_suffix(".par.json").read_text(encoding="utf-8"))
            return {
                "speaks": _SPEAKS,
                "model": about["model"],
                "dim": map.dim,
                "query_prefix": map.query_prefix,
            }
        case "near":
            vector = numpy.frombuffer(b64decode(given["vector"]), dtype="<f4")
            found = map.near(vector, given["n"], given["sources"])
            return [[*_row(some.place), some.score] for some in found]
        case "passages":
            return _rows(map.passages(Place(*row) for row in given["places"]).values())
        case "around":
            return _rows(map.around(Place(*given["place"]), given["before"], given["after"]))
        case "named":
            return _rows(map.named(Place(*given["place"]), given["words"], given["n"]))
        case "cards":
            known = source.known(settings.map)
            cards = [source.card(folder) for folder in _folders(settings)]
            return [[asdict(card), known[card.id][1]] for card in cards if card.id in known]
    raise ValueError(f"the version of Epistegraph there does not know {ask!r}")


def _folders(settings: config.Settings) -> list[Any]:
    return sorted(file.parent for file in settings.sources.glob("*/card.json"))


def _row(place: Place) -> tuple[int, str, int]:
    return place.page, place.section, place.para


def _rows(passages: Iterable[Passage]) -> list[list]:
    return [[*_row(some.place), some.title, some.text, some.kind] for some in passages]


# On the computer of the person.


class Far:
    """The library on another computer. Its functions may be called from any thread.

    The first call starts ssh, and `close` ends it. They raise `Away` when no answer comes. `model`
    is the name of the model that the questions are embedded with: the library there must have the
    vectors of the same one. `command` is what is started instead of ssh.
    """

    def __init__(self, host: str, model: str, command: list[str] | None = None) -> None:
        self.host = host
        self._model = model
        self._command = command or [
            *("ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"),
            *("-o", "ServerAliveInterval=15", "--", host, f"{PROGRAM} serve"),
        ]
        self._one_at_a_time = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._said: IO[str] | None = None
        self._failed: tuple[float, str] = (float("-inf"), "")
        self._cards: dict[int, tuple[Card, int]] | None = None
        self.query_prefix = ""

    def close(self) -> None:
        with self._one_at_a_time:
            self._end()

    def reach(self) -> None:
        """Start the connection when there is none. Raises `Away`."""
        with self._one_at_a_time:
            self._begin()

    def near(self, vector: Vector, n: int, sources: Collection[int] = ()) -> tuple[Near, ...]:
        """As `Map.near`."""
        packed = b64encode(numpy.asarray(vector, dtype="<f4").tobytes()).decode()
        there = [number - FAR for number in sources]
        rows = self._ask("near", vector=packed, n=n, sources=there)
        return tuple(Near(_here(page, *rest), score) for page, *rest, score in rows)

    def passages(self, places: Iterable[Place]) -> dict[Place, Passage]:
        """As `Map.passages`."""
        if not (rows := [_there(place) for place in places]):
            return {}
        return {some.place: some for some in _read(self._ask("passages", places=rows))}

    def around(self, place: Place, before: int, after: int) -> list[Passage]:
        """As `Map.around`."""
        return _read(self._ask("around", place=_there(place), before=before, after=after))

    def named(self, place: Place, words: str, n: int) -> list[Passage]:
        """As `Map.named`."""
        return _read(self._ask("named", place=_there(place), words=words, n=n))

    def cards(self) -> dict[int, tuple[Card, int]]:
        """The card of each source with its number of passages, by the number that it has here."""
        if self._cards is None:
            found = {}
            for values, passages in self._ask("cards"):
                card = Card(**values)
                found[card.id + FAR] = replace(card, id=card.id + FAR), passages
            self._cards = found
        return self._cards

    def address(self, place: Place) -> str:
        """The address of the article of a passage. Raises ValueError for another kind of source."""
        card, _ = self.cards()[place.page // PAGES]
        if not card.site:
            raise ValueError(f"the file is on {self.host}: {card.file}")
        return link.article(card, place)

    def _ask(self, ask: str, **given: Any) -> Any:
        with self._one_at_a_time:
            for once_more in (True, False):
                self._begin()
                try:
                    return self._exchange(ask, given)
                except EOFError:  # the connection was lost, as after a sleep of the computer
                    reason = self._why()
                    self._end()
                    if not once_more:
                        raise self._fail(reason) from None

    def _begin(self) -> None:
        if self._process and self._process.poll() is None:
            return
        at, reason = self._failed
        if time.monotonic() - at < _AGAIN:
            raise Away(reason)
        self._end()
        # A file and not a pipe: nobody reads a pipe while ssh runs, and a full one stops ssh.
        self._said = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        try:
            self._process = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._said,
                text=True,
                encoding="utf-8",
            )
        except OSError as error:
            raise self._fail(f"{self._command[0]} does not start: {error}") from None
        self._lines, self._cards = queue.Queue(), None
        threading.Thread(target=_listen, args=(self._process, self._lines), daemon=True).start()
        try:
            hello = self._exchange("hello", {})
        except EOFError:
            raise self._fail(self._why()) from None
        except Away as error:
            raise self._fail(str(error)) from None
        if hello["speaks"] != _SPEAKS:
            raise self._fail(f"{self.host} has another version of Epistegraph")
        if hello["model"] != self._model:
            raise self._fail(
                f"the library on {self.host} was embedded with {hello['model']}, and questions "
                f"are embedded with {self._model}"
            )
        self.query_prefix = hello["query_prefix"]
        self._failed = float("-inf"), ""

    def _exchange(self, ask: str, given: dict[str, Any]) -> Any:
        """Send a question and wait for the answer. Raises EOFError when the connection ended."""
        try:
            print(json.dumps({"ask": ask, **given}), file=self._process.stdin, flush=True)
        except OSError:
            raise EOFError from None
        try:
            line = self._lines.get(timeout=_WAIT)
        except queue.Empty:
            raise self._fail(f"{self.host} gave no answer in {_WAIT:.0f} seconds") from None
        if line is None:
            raise EOFError
        try:
            answer = json.loads(line)
        except ValueError:
            raise self._fail(f"{self.host} answered: {line.strip()[:200]}") from None
        if "error" in answer:
            raise Away(f"{self.host}: {answer['error']}")
        return answer["answer"]

    def _why(self) -> str:
        """Why the connection ended, as ssh or the other computer said it."""
        code = None
        if self._process:
            try:
                code = self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        lines = []
        if self._said:
            self._said.seek(0)
            lines = self._said.read().strip().splitlines()
        if code == 127:
            return f"Epistegraph is not installed on {self.host}"
        if lines and "invalid choice" in lines[-1]:
            return f"Epistegraph on {self.host} is too old: it cannot be asked for its library"
        return f"{self.host} is not reached: {lines[-1] if lines else 'the connection ended'}"

    def _fail(self, reason: str) -> Away:
        self._end()
        self._failed = time.monotonic(), reason
        return Away(reason)

    def _end(self) -> None:
        if self._process:
            if self._process.stdin:
                try:
                    self._process.stdin.close()  # then the other side ends by itself
                except OSError:
                    pass
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        if self._said:
            self._said.close()
            self._said = None


def _listen(process: subprocess.Popen[str], lines: "queue.Queue[str | None]") -> None:
    try:
        for line in process.stdout:
            lines.put(line)
    except ValueError:  # it was closed
        pass
    lines.put(None)


def _here(page: int, section: str, para: int) -> Place:
    return Place(page + _PAGES, section, para)


def _there(place: Place) -> tuple[int, str, int]:
    return place.page - _PAGES, place.section, place.para


def _read(rows: list[list]) -> list[Passage]:
    return [
        Passage(_here(page, section, para), title, text, kind)
        for page, section, para, title, text, kind in rows
    ]


class Joined:
    """The map that is here and the library on another computer, asked as one. Either can be None.

    When the other computer does not answer, what is here is searched alone, and `away` says why.
    """

    def __init__(self, map: Map | None, far: Far | None) -> None:
        self._map, self._far = map, far
        self.away = ""

    @property
    def query_prefix(self) -> str:
        if self._map:
            return self._map.query_prefix
        self._far.reach()
        return self._far.query_prefix

    def near(self, vector: Vector, n: int, sources: Collection[int] = ()) -> tuple[Near, ...]:
        """As `Map.near`. Raises `Away` when only sources there are asked and it does not answer."""
        here = [number for number in sources if not is_far(number)]
        there = [number for number in sources if is_far(number)]
        found: list[Near] = []
        if self._map and (here or not sources):
            found += self._map.near(vector, n, here)
        if self._far and (there or not sources):
            found += self._try(lambda: self._far.near(vector, n, there), ())
            if self.away and not (self._map and (here or not sources)):
                raise Away(self.away)
        # The sort is stable, so with equal scores what is here comes first.
        return tuple(sorted(found, key=lambda some: -some.score)[: max(n, 0)])

    def passages(self, places: Iterable[Place]) -> dict[Place, Passage]:
        """As `Map.passages`, without those of a computer that does not answer."""
        here, there = [], []
        for place in places:
            (there if is_far(place.page // PAGES) else here).append(place)
        found = self._map.passages(here) if self._map and here else {}
        if self._far and there:
            found |= self._try(lambda: self._far.passages(there), {})
        return found

    def around(self, place: Place, before: int, after: int) -> list[Passage]:
        """As `Map.around`."""
        if is_far(place.page // PAGES):
            return self._try(lambda: self._far.around(place, before, after), [])
        return self._map.around(place, before, after) if self._map else []

    def named(self, place: Place, words: str, n: int) -> list[Passage]:
        """As `Map.named`."""
        if is_far(place.page // PAGES):
            return self._try(lambda: self._far.named(place, words, n), [])
        return self._map.named(place, words, n) if self._map else []

    def unsure(self, place: Place) -> bool:
        """Whether it cannot be said now if a passage is still there."""
        return is_far(place.page // PAGES) and (self._far is None or bool(self.away))

    def _try[T](self, ask: Callable[[], T], nothing: T) -> T:
        if self._far is None or self.away:
            return nothing
        try:
            return ask()
        except Away as error:
            self.away = str(error)
            return nothing

    def close(self) -> None:
        """Close the map. The connection stays for the next question."""
        if self._map:
            self._map.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
