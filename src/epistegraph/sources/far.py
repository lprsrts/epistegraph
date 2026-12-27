"""A library that another computer holds, and the search over it and the one that is here.

A whole Wikipedia does not fit on every computer. So another one can read it, keep it and search in
it, and only the passages that were found come here. Epistegraph is installed there too: `serve` is
what `epistegraph serve` does there, `Far` starts it with ssh and asks it, and `Joined` puts its
passages together with those of the map that is here.

Both talk in lines of JSON over the input and output of ssh, so no port is opened. Nothing can be
changed that way. `sending` brings files there.

The numbers of the sources there begin anew at 1. So that each source has one number, `FAR` is added
to them here, and `FAR * PAGES` to the ids of their pages.
"""

import json
import queue
import re
import secrets
import subprocess
import tempfile
import threading
import time
from base64 import b64decode, b64encode
from collections.abc import Callable, Collection, Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import IO, Any, Self

import numpy
from numpy.typing import NDArray

from .. import config
from . import cuttings, figures, link, sending, source, there
from .copies import Copies, this
from .map import Map
from .passage import Near, Passage, Place, Vector
from .source import PAGES, Card

FAR = 1_000_000
_PAGES = FAR * PAGES
_SPEAKS = 3  # goes up when one side would not understand the other any more
_WAIT = 90.0  # seconds for an answer
_AGAIN = 30.0  # seconds until a computer that was not reached is tried again
_PIECE = 2_000_000  # bytes of a file in one answer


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
                # The map changes when sources are added there.
                now = tuple(file.stat().st_mtime_ns for file in files if file.is_file())
                if now != stamp:
                    if map:
                        map.close()
                    map = None
                    # Without its vectors it is being made for the first time.
                    map, stamp = Map(settings.map) if len(now) == len(files) else None, now
                answer = {"answer": _answer(settings, map, **question)}
            except Exception as error:
                answer = {"error": str(error) or type(error).__name__}
            print(json.dumps(answer), file=answers, flush=True)
    finally:
        if map:
            map.close()


def _answer(settings: config.Settings, map: Map | None, ask: str, **given: Any) -> Any:
    match ask:
        case "hello":
            if map is None:
                return {"speaks": _SPEAKS, "model": settings.embed_model, "query_prefix": ""}
            about = json.loads(settings.map.with_suffix(".par.json").read_text(encoding="utf-8"))
            return {
                "speaks": _SPEAKS,
                "model": about["model"],
                "query_prefix": map.query_prefix,
            }
        case "doing":
            return sending.doing(settings)
        case "file":
            _, card = link.source_of(Place(given["source"] * PAGES, "", 0), settings.sources)
            with open(card.file, "rb") as file:
                file.seek(given["at"])
                return b64encode(file.read(_PIECE)).decode()
        case "place":
            at = link.position(Place(*given["place"]), settings.sources)
            return at.page, at.line, at.unit
        case "figures":
            vectors = [numpy.frombuffer(b64decode(some), dtype="<f4") for some in given["vectors"]]
            found = figures.near(
                settings.figures, numpy.stack(vectors), given["n"], given["sources"]
            )
            return [asdict(some) for some in found]
        case "figures_of":
            return [asdict(some) for some in figures.get(settings.figures, given["ids"])]
        case "cut_figures":
            asked, cell = [tuple(some) for some in given["asked"]], tuple(given["cell"])
            some = settings
            made = cuttings.cut_figures(
                asked, some.figures, some.sources, some.reader, cell, given["ink"]
            )
            return [[*key, *cut] for key, cut in made.items()]
        case _ if map is None:
            return []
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
            kept = Copies(settings.copies)
            return [
                [asdict(card), known[card.id][1], _origin(kept, card)]
                for card in cards
                if card.id in known
            ]
        case "cut":
            places = [(Place(*place), columns) for *place, columns in given["places"]]
            cell, ink = tuple(given["cell"]), given["ink"]
            made = cuttings.cut(places, settings.map, settings.sources, settings.reader, cell, ink)
            return [[*_row(place), columns, *some] for (place, columns), some in made.items()]
    raise ValueError(f"the version of Epistegraph there does not know {ask!r}")


def _origin(kept: Copies, card: Card) -> dict[str, str] | None:
    """Where a file that was sent stands on its own computer."""
    if not (found := kept.origin(card.file)):
        return None
    computer, path = found
    folder = kept.origin(card.folder) if card.folder else None
    return {
        "computer": computer.id,
        "name": computer.name,
        "file": path,
        "folder": folder[1] if folder else "",
    }


def _folders(settings: config.Settings) -> list[Any]:
    return sorted(file.parent for file in settings.sources.glob("*/card.json"))


def _row(place: Place) -> tuple[int, str, int]:
    return place.page, place.section, place.para


def _rows(passages: Iterable[Passage]) -> list[list]:
    return [[*_row(some.place), some.title, some.text, some.kind] for some in passages]


# On the computer of the person.


def of(settings: config.Settings) -> "Far | None":
    """The library on the other computer of the settings, None when none is set."""
    if not settings.library_on:
        return None
    return Far(settings.library_on, settings.embed_model, this(settings).id)


class Far:
    """The library on another computer. Its functions may be called from any thread.

    The first call starts ssh, and `close` ends it. They raise `Away` when no answer comes. `model`
    is the name of the model that the questions are embedded with: the library there must have the
    vectors of the same one. `computer` is the id of the one that this runs on, as `copies.this`
    says. `command` is what is started instead of ssh.
    """

    def __init__(
        self, host: str, model: str, computer: str = "", command: list[str] | None = None
    ) -> None:
        self.host = host
        self._model, self._computer = model, computer
        self._command = command or there.command(host, "serve")
        self._one_at_a_time = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._said: IO[str] | None = None
        self._failed: tuple[float, str] = (float("-inf"), "")
        self._cards: dict[int, tuple[Card, int]] | None = None
        self._from: dict[int, str] = {}  # the name of the computer that has the file of a source
        self._mine: set[int] = set()  # the sources whose files are of this computer
        self._updated = False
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
            self._from, self._mine = {}, set()
            for values, passages, origin in self._ask("cards"):
                card = Card(**values)
                number = card.id + FAR
                card = replace(card, id=number)
                if origin:
                    card = replace(card, file=origin["file"], folder=origin["folder"])
                    if origin["computer"] == self._computer:
                        self._mine.add(number)
                self._from[number] = origin["name"] if origin else self.host
                found[number] = card, passages
            self._cards = found
        return self._cards

    def forget(self) -> None:
        """Ask for the cards again the next time, because sources were added or removed."""
        self._cards = None

    def is_mine(self, number: int) -> bool:
        """Whether the file of a source was sent from this computer."""
        self.cards()
        return number in self._mine

    def owner(self, number: int) -> str:
        """The name of the computer that the file of a source is from."""
        self.cards()
        return self._from.get(number, self.host)

    def doing(self) -> str:
        """The last line of the reading that runs there, "" when none runs."""
        return self._ask("doing")

    def near_figures(
        self, vectors: NDArray[numpy.float32], n: int, sources: Collection[int] = ()
    ) -> list[figures.Figure]:
        """As `figures.near`."""
        packed = [b64encode(numpy.asarray(v, dtype="<f4").tobytes()).decode() for v in vectors]
        numbers = [number - FAR for number in sources]
        return _figures(self._ask("figures", vectors=packed, n=n, sources=numbers))

    def get_figures(self, ids: Iterable[int]) -> list[figures.Figure]:
        """As `figures.get`."""
        return _figures(self._ask("figures_of", ids=[id - FAR for id in ids]))

    def cut(
        self, places: Collection[tuple[Place, int]], cell: tuple[int, int], ink: str
    ) -> dict[tuple[Place, int], cuttings.Cutting]:
        """As `cuttings.cut`. Nothing is cut out when no answer comes."""
        asked = [[*_there(place), columns] for place, columns in places]
        try:
            rows = self._ask("cut", places=asked, cell=cell, ink=ink)
        except Away:
            return {}
        return {
            (_here(page, section, para), columns): tuple(some)
            for page, section, para, columns, *some in rows
        }

    def cut_figures(
        self, asked: Collection[tuple[int, int, int]], cell: tuple[int, int], ink: str
    ) -> dict[tuple[int, int, int], cuttings.Cutting]:
        """As `cuttings.cut_figures`. Nothing is cut out when no answer comes."""
        numbers = [(id - FAR, columns, rows) for id, columns, rows in asked]
        try:
            made = self._ask("cut_figures", asked=numbers, cell=cell, ink=ink)
        except Away:
            return {}
        return {(id + FAR, columns, rows): tuple(cut) for id, columns, rows, *cut in made}

    def position(self, place: Place, fetched: Path) -> link.Position:
        """Where a passage stands: in the file on this computer when it has it, and else in a copy
        that is put into the folder `fetched`.
        """
        number = place.page // PAGES
        card = self.cards()[number][0]
        if card.site:
            page = place.page % PAGES
            return link.Position(Path(), page, address=link.article(card, place))
        page, line, unit = self._ask("place", place=_there(place))
        file = Path(card.file)
        if number not in self._mine or not file.is_file():
            file = self._fetch(card, fetched)
        return link.Position(file, page, line, unit)

    def _fetch(self, card: Card, fetched: Path) -> Path:
        """Get the file of a source, unless it was fetched before."""
        name = re.split(r"[\\/]", card.file)[-1]
        file = fetched / card.sha256[:16] / name
        if file.is_file():
            return file
        file.parent.mkdir(parents=True, exist_ok=True)
        coming = file.with_name(f".coming-{secrets.token_hex(4)}")
        try:
            with open(coming, "wb") as new:
                while piece := b64decode(self._ask("file", source=card.id - FAR, at=new.tell())):
                    new.write(piece)
            coming.replace(file)
        finally:
            coming.unlink(missing_ok=True)
        return file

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
        if hello["speaks"] > _SPEAKS:
            raise self._fail(f"the Epistegraph on {self.host} is newer than this one: update it")
        if hello["speaks"] < _SPEAKS:
            self._update()
            return
        if hello["model"] != self._model:
            raise self._fail(
                f"the library on {self.host} was embedded with {hello['model']}, and questions "
                f"are embedded with {self._model}"
            )
        self.query_prefix = hello["query_prefix"]
        self._failed = float("-inf"), ""

    def _update(self) -> None:
        """Put the Epistegraph that runs here there, which was made for an earlier one."""
        self._end()
        if self._updated:
            raise self._fail(f"the Epistegraph on {self.host} is too old, and stays so")
        self._updated = True
        try:
            there.install(self.host, lambda _: None)
        except RuntimeError as error:
            raise self._fail(str(error)) from None
        self._begin()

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
            return f"Epistegraph is not on {self.host} yet: `epistegraph there` puts it there"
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


def _figures(rows: list[dict[str, Any]]) -> list[figures.Figure]:
    found = [figures.Figure(**{**row, "place": Place(**row["place"])}) for row in rows]
    return [figures.add_to(some, FAR) for some in found]


def _read(rows: list[list]) -> list[Passage]:
    return [
        Passage(_here(page, section, para), title, text, kind)
        for page, section, para, title, text, kind in rows
    ]


class Joined:
    """The map that is here and the library on another computer, asked as one. Either can be None.

    When the other computer does not answer, what is here is searched alone, and `away` says why.
    """

    def __init__(self, map: Map | None, far: Far | None, figures: Path) -> None:
        self._map, self._far, self._figures = map, far, figures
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

    def near_figures(
        self, vectors: NDArray[numpy.float32], n: int, sources: Collection[int] = ()
    ) -> list[figures.Figure]:
        """As `figures.near`, those that are here first."""
        here = [number for number in sources if not is_far(number)]
        there = [number for number in sources if is_far(number)]
        found = []
        if here or not sources:
            found += figures.near(self._figures, vectors, n, here)
        if self._far and (there or not sources):
            found += self._try(lambda: self._far.near_figures(vectors, n, there), [])
        return found

    def get_figures(self, ids: Collection[int]) -> list[figures.Figure]:
        """As `figures.get`."""
        found = {some.id: some for some in figures.get(self._figures, [n for n in ids if n < FAR])}
        if self._far and (there := [n for n in ids if n >= FAR]):
            more = self._try(lambda: self._far.get_figures(there), [])
            found |= {some.id: some for some in more}
        return [found[id] for id in ids if id in found]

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
