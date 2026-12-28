"""What the TUI and the commands do with searches: ask, go on, open and mark as known."""

import json
import math
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import numpy
from numpy.typing import NDArray

from .. import config
from ..models import embed as embedding
from ..models import jobs, reading, rerank, servers
from ..models.jobs import Server
from ..sources import far, figures, intake, libraries, link, source
from ..sources.far import Far, Joined
from ..sources.libraries import Library
from ..sources.map import Map
from ..sources.passage import Passage, Place
from ..store import Store
from . import compute, removal, trail
from .backward import Need, Node, Room, Search, Searcher, Sentence
from .compute import Computation

_CANDIDATES = 60  # passages that the reranker sorts anew in one step
_CAPTION = 1.0  # how much worse a caption or a footnote counts, because it says little alone
_AROUND = (2, 5)  # passages before and after one, that belong to it
_NAMED = 3  # passages with the number that a phrase names
_FITS = 0.5  # the score of the reranker from which a figure is shown

type Report = Callable[[Search, str], None]


class Desk:
    """The searches of one person. Its functions may be called from any thread.

    `finder` and `reranker` are those of `jobs.reach` for the two servers, and `ask` sends one
    prompt to the reading model. `there` is the library on another computer.
    """

    def __init__(
        self,
        settings: config.Settings,
        person: str,
        finder: Callable[[], Server],
        reranker: Callable[[], Server],
        ask: Callable[[str], str] | None,
        there: Far | None = None,
    ) -> None:
        self._settings, self._person, self._ask = settings, person, ask
        self._room = Room()
        self._finder, self._reranker, self._far = finder, reranker, there
        self.library: Library | None = None  # in which the next question is asked
        self._one_at_a_time = threading.Lock()  # so that two searches do not both start ssh

    def ask(
        self,
        question: str,
        report: Report,
        on: Search | None = None,
        pointed: int | None = None,
    ) -> Search:
        """Find the passages for a question. `on` is the search on the screen, and `pointed` its
        chosen passage, which can be any of its nodes.
        """
        with self._open() as (map, store):
            if on is not None and pointed and on.nodes[pointed].id is None:
                trail.save(store, on, self._person)  # so that the question can name it
            worker = self._worker(map, store, report)
            search = Search(question, library=self.library)
            if search.library and not search.sources:
                raise ValueError(f"the library {search.library.name} has no sources any more")
            worker.begin(search, "Reading the question")
            if on is not None and on.id is not None:
                if worker.follow(search, on, pointed):
                    search.parent, search.under = on.id, on.nodes[pointed or 0].id
                    search.given, search.about = trail.way(store, search.parent, search.under)
                    search.thread = trail.thread(store, search.parent)
            else:
                worker.read(search)
            search.figures = self._figures(search, map)
            search.tell(f"figures: {len(search.figures)}")
            try:
                worker.run(search)
            finally:
                _tell_away(search, map)
                search.calls = worker.calls
                search.end()
            return search

    def grow(self, search: Search, some: Sequence[tuple[int, Need]], report: Report) -> None:
        """Look for the passages that give what some phrases stand for, each with the position of
        the passage that it stands in.
        """
        self._work_on(search, report, lambda worker: worker.look(search, some))

    def weigh(self, search: Search, node: int, text: str, report: Report) -> None:
        """Put passages beside what the person wrote about a passage or the question."""
        self._work_on(search, report, lambda worker: worker.weigh(search, node, text))

    def _work_on(self, search: Search, report: Report, work: Callable[[Searcher], object]) -> None:
        with self._open() as (map, store):
            search.note, search.stopped, search.steps = "", "", []
            worker = self._worker(map, store, report)
            try:
                work(worker)
            finally:
                _tell_away(search, map)
                search.calls = worker.calls
                search.end()

    def load(self, number: int) -> Search:
        with self._open() as (map, store):
            search = trail.load(store, map, self._person, number)
            search.figures = map.get_figures(trail.figures_of(store, number))
            return search

    def translate(self, words: str, passage: str, wait: Callable[[], None]) -> Computation:
        """Write as a line what the person wants to compute, for them to look at."""
        if self._ask is None:
            raise ValueError("this is no expression, and no model is set that could make one of it")
        return compute.translate(words, self._ask, passage, wait)

    def compute(
        self, line: str, typed: str, search: int | None, wait: Callable[[], None]
    ) -> Computation:
        """Compute a line and keep it, in the search with this number when there is one."""
        done = Computation(line, compute.run(line, wait=wait), typed, True)
        if self._settings.has_library:
            with self._open() as (_, store):
                trail.keep_computation(store, self._person, search, done)
        return done

    def computed(self, most: int) -> list[Computation]:
        """The last computations outside a search."""
        with self._open() as (_, store):
            return trail.computations(store, self._person, None, most)

    def kept(self) -> list[trail.Kept]:
        with self._open() as (_, store):
            return trail.kept(store, self._person, self.library.id if self.library else None)

    def left(self) -> list[trail.Open]:
        """What is left to do in the searches of the chosen library."""
        with self._open() as (_, store):
            return trail.left(store, self._person, self.library.id if self.library else None)

    def know(self, search: Search, node: Node) -> None:
        """Turn around whether the person knows a passage of a search."""
        with self._open() as (_, store):
            if node.id is None:
                trail.save(store, search, self._person)
            trail.know(store, self._person, node.id, not node.known)
        node.known = not node.known

    def remove(self, part: removal.Part, only_look: bool = False) -> removal.Removed:
        """Remove a part of the tree with what hangs only below it, or say what would go."""
        with self._open() as (_, store):
            return removal.remove(store, self._person, part, only_look)

    def restore(self, gone: removal.Removed) -> None:
        with self._open() as (_, store):
            removal.restore(store, gone)

    def libraries(self) -> list[Library]:
        with self._open() as (_, store):
            return libraries.every(store)

    def read_with(self, settings: config.Settings) -> None:
        """Let the model of these settings read from the next question on. Nothing else changes: a
        search that runs ends with the model that it has, and the connections stay.
        """
        self._ask, self._settings = reading.reader(settings), settings
        self._room = Room()

    def remember(self) -> None:
        """Take the library that the person chose last."""
        with self._open() as (_, store):
            self.library = libraries.chosen(store, self._person)

    def choose(self, library: Library | None) -> None:
        """Ask the next questions in this library, None for all sources."""
        with self._open() as (_, store):
            libraries.choose(store, self._person, library.id if library else None)
        self.library = library

    def put_library(self, name: str, sources: Sequence[int]) -> Library:
        with self._open() as (_, store):
            made = libraries.put(store, name, sources)
        if self.library and self.library.id == made.id:
            self.library = made
        return made

    def rename_library(self, library: Library, name: str) -> None:
        with self._open() as (_, store):
            made = libraries.rename(store, library.id, name)
        if self.library and self.library.id == library.id:
            self.library = made

    def drop_library(self, library: Library) -> None:
        with self._open() as (_, store):
            libraries.drop(store, library.id)
        if self.library and self.library.id == library.id:
            self.library = None

    def known(self) -> list[tuple[int, str, str]]:
        """The number, the text and the time of everything that the person knows."""
        with self._open() as (_, store):
            return trail.known(store, self._person)

    def forget(self, node: int) -> None:
        with self._open() as (_, store):
            trail.know(store, self._person, node, False)

    def show_known(self, node: int) -> str:
        """Open the source of a passage that the person knows."""
        with self._open() as (_, store):
            place, title = trail.place_of(store, node)
        return self.show(place, title)

    def check(self) -> list[tuple[str, str]]:
        """Try the two servers. Return the name of each, and what is wrong with it or ""."""

        def rank() -> None:
            with self._one_at_a_time:
                server = self._reranker()
            servers.attempt(jobs.RERANK, server)

        def find() -> None:
            dim = self._embed(["a"], patient=False).shape[1]
            about = self._settings.map.with_suffix(".par.json")
            if about.is_file() and json.loads(about.read_text(encoding="utf-8"))["dim"] != dim:
                raise ValueError("this is not the model that your library was embedded with")

        found = []
        tried = [("search", find), ("reranker", rank)]
        if self._far:
            tried.append((f"library on {self._far.host}", self._far.reach))
        for name, attempt in tried:
            try:
                attempt()
                found.append((name, ""))
            except Exception as error:
                found.append((name, servers.why(error)))
        return found

    def show(self, place: Place, title: str) -> str:
        """Open a source at a place, and return a line for the person."""
        if far.is_far(place.page // source.PAGES):
            if self._far is None:
                raise ValueError(
                    "it is in the library of another computer, which is not set any more"
                )
            at = self._far.position(place, self._settings.fetched)
        else:
            at = link.position(place, self._settings.sources)
        if link.show(at):
            return f"Opened {title}."
        return f"Opened the file at its start, go to {at}."

    @contextmanager
    def _open(self) -> Iterator[tuple[Joined, Store]]:
        file = self._settings.map
        if not self._settings.has_library:
            raise ValueError("no source is read yet")
        # Opened each time: SQLite wants a connection to stay in its thread.
        here = Map(file) if file.is_file() else None
        with (
            Joined(here, self._far, self._settings.figures) as map,
            Store(self._settings.state, file.stem) as store,
        ):
            yield map, store

    def cards(self) -> dict[int, tuple[source.Card, int | None]]:
        """The card of every source that can be searched, those of the other computer last, each
        with its number of passages when it is known. One that does not answer has none.
        """
        found: dict[int, tuple[source.Card, int | None]] = {}
        for number, card in intake.Shelf(self._settings.sources).cards.items():
            found[number] = card, None
        if self._far:
            try:
                found |= self._far.cards()
            except far.Away:
                pass
        return found

    @property
    def there(self) -> Far | None:
        """The library on another computer."""
        return self._far

    def _embed(
        self, texts: list[str], prefix: str = "", patient: bool = True
    ) -> NDArray[numpy.float32]:
        with self._one_at_a_time:
            some = self._finder()
        return embedding.many(
            texts, url=some.url, model=some.model, prefix=prefix, key=some.key, patient=patient
        )

    def _figures(self, search: Search, map: Joined) -> list[figures.Figure]:
        """The figures that fit the question, none when that cannot be told."""
        texts = [text for text in (search.full or search.question, search.other) if text]
        vectors = self._embed(texts, map.query_prefix)
        some = map.near_figures(vectors, _CANDIDATES // 2, search.sources)
        try:
            with self._one_at_a_time:
                server = self._reranker()
            scores = rerank.scores(texts[0], [figure.text for figure in some], server)
        except (rerank.NoAnswer, RuntimeError, OSError):
            return []
        best: dict[Place, figures.Figure] = {}  # one for each page, because a page is opened
        for i in sorted(range(len(some)), key=lambda i: -scores[i]):
            if scores[i] >= _FITS:
                best.setdefault(some[i].place, some[i])
        return list(best.values())

    def _worker(self, map: Joined, store: Store, report: Report) -> Searcher:
        if self._ask is None:
            raise ValueError(
                "no model is set. Set the one that should read with "
                "`epistegraph set read_model provider:model`"
            )

        def find(
            search: Search, asked: Sequence[str], wanted: Sequence[Sentence]
        ) -> Iterator[Passage]:
            """Passages near to any of the texts, sorted by how well they answer the question and
            how well they fit the sentence that they fit best.
            """
            texts = [*asked, *(text for pair in wanted for text in pair if text)]
            vectors = self._embed(texts, map.query_prefix)

            def near(most: int) -> tuple[list[Passage], bool]:
                nearest = [map.near(vector, most, search.sources) for vector in vectors]
                rows = [[some.place for some in row] for row in nearest]
                places = list(dict.fromkeys(p for row in zip(*rows, strict=False) for p in row))
                found = map.passages(places)
                is_all = all(len(row) < most for row in rows)
                return _different([found[p] for p in places if p in found]), is_all

            def sort(some: list[Passage]) -> list[Passage]:
                try:
                    with self._one_at_a_time:
                        server = self._reranker()
                    read = [_headed(passage) for passage in some]
                    answers = [rerank.scores(text, read, server) for text in asked]
                    fits = [rerank.scores(sentence, read, server) for sentence, _ in wanted]
                except (rerank.NoAnswer, RuntimeError, OSError) as error:
                    search.note = f"The passages were not sorted by the reranker: {error}"
                    return some
                score = [
                    _worth(passage, [row[i] for row in answers], [row[i] for row in fits])
                    for i, passage in enumerate(some)
                ]
                return [some[i] for i in sorted(range(len(some)), key=lambda i: -score[i])]

            return in_steps(near, sort)

        def keep(search: Search) -> None:
            trail.save(store, search, self._person)
            report(search, "")

        def around(place: Place, words: str) -> list[Passage]:
            return _different([*map.named(place, words, _NAMED), *map.around(place, *_AROUND)])

        def known(place: Place) -> bool:
            return trail.is_known(store, map, self._person, place)

        most = self._settings.most_calls
        return Searcher(self._ask, find, around, known, report, keep, self._room, most)


def _tell_away(search: Search, map: Joined) -> None:
    """Say with a search that only a part of the sources was searched."""
    if map.away and map.away not in search.note:
        missed = f"Only the sources on this computer were searched: {map.away}"
        search.note = " ".join(filter(None, (search.note, missed)))


def in_steps(
    near: Callable[[int], tuple[list[Passage], bool]],
    sort: Callable[[list[Passage]], list[Passage]],
) -> Iterator[Passage]:
    """All passages, the best first, as far as somebody takes them. `near` gives those nearest in
    meaning, for so many places, and whether that is all there is. `sort` puts a part of them in
    order. That takes time, so each part is only sorted when the one before is used up.
    """
    most, given = 4 * _CANDIDATES, set[Place]()
    some, is_all = near(most)
    while True:
        new = [passage for passage in some if passage.place not in given]
        if len(new) < _CANDIDATES and not is_all:  # many can be headings and other short lines
            most *= 10
            some, is_all = near(most)
            continue
        if not new:
            return
        given |= {passage.place for passage in new[:_CANDIDATES]}
        yield from sort(new[:_CANDIDATES])


def _headed(passage: Passage) -> str:
    """The passage below its source and its heading, which often say what it is about."""
    source = passage.title.rpartition(", ")[0] or passage.title
    return f"{source} > {passage.place.section}\n{passage.text}"


def _worth(passage: Passage, answers: Sequence[float], fits: Sequence[float]) -> float:
    """Put the scores of a passage together. As log-odds, since most scores are near to 0 or 1."""

    def odds(score: float) -> float:
        score = min(max(score, 1e-6), 1 - 1e-6)
        return math.log(score / (1 - score))

    parts = []
    if answers:
        parts.append(sum(map(odds, answers)) / len(answers))
    if fits:
        parts.append(max(map(odds, fits)))
    less = _CAPTION if passage.kind in ("caption", "footnote") else 0.0
    return sum(parts) / len(parts) - less


def _different(passages: Sequence[Passage]) -> list[Passage]:
    """Leave out short lines, and passages with the same words as an earlier one."""
    seen: dict[str, Passage] = {}
    for passage in passages:
        if len(passage.text) > 40:
            seen.setdefault("".join(filter(str.isalnum, passage.text)).lower(), passage)
    return list(seen.values())


@contextmanager
def at_desk(settings: config.Settings, person: str) -> Iterator[Desk]:
    """Give the searches of a person, with the models of the settings."""
    with (
        jobs.reach(settings, jobs.SEARCH) as finder,
        jobs.reach(settings, jobs.RERANK) as reranker,
    ):
        there = far.of(settings)
        try:
            yield Desk(settings, person, finder, reranker, reading.reader(settings), there)
        finally:
            if there:
                there.close()
