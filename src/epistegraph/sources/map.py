"""The map: every passage of every source, with one vector for each. Read only."""

import json
import re
import sqlite3
from collections.abc import Collection, Iterable, Iterator
from os import PathLike
from pathlib import Path
from typing import Self

import numpy

from .passage import Near, Passage, Place, Vector
from .source import PAGES, PARAS, QUERY_PREFIX, signs_file, stale

CANDIDATES = 2000  # by their signs, at least; of these the vectors are compared
CHUNK = 500  # ids per query, well under SQLite's limit on variables
_KINDS = (
    "Theorem|Lemma|Proposition|Corollary|Definition|Example|Axiom|Section|Chapter"
    "|Satz|Hilfssatz|Korollar|Folgerung|Beispiel|Abschnitt|Kapitel"
)
_NAMED = re.compile(rf"(?:\b({_KINDS})\s+)?\(?(\d+(?:\.\d+)*)")


def _open_set(path: Path, dim: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The ids and the vectors of the map at `path`."""
    file = path.with_suffix(".par.ids")
    # `numpy.fromfile` drops the bytes of an incomplete id without a word.
    if file.stat().st_size % 8:
        raise ValueError(f"{file} has {file.stat().st_size} bytes, which is no multiple of 8")
    ids = numpy.fromfile(file, dtype=numpy.int64)

    file = path.with_suffix(".par.f32")
    expected = len(ids) * dim * 4
    if file.stat().st_size != expected:
        raise ValueError(
            f"{file} has {file.stat().st_size} bytes, expected {expected} "
            f"({len(ids)} rows of {dim} numbers)"
        )
    if not len(ids):  # an empty file cannot be mapped
        return ids, numpy.empty((0, dim), dtype=numpy.float32)
    return ids, numpy.memmap(file, dtype=numpy.float32, mode="r", shape=(len(ids), dim))


def _best_rows(
    vectors: numpy.ndarray, vector: Vector, k: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The `k` rows of `vectors` closest to `vector`, best first, and their scores.

    Equal scores: smaller row first. `k` is at least 1 and at most the number of rows.
    """
    scores = vectors @ vector
    # Every row as good as the k-th best stays, so equal scores at the cut are settled by row.
    kth_best = numpy.partition(scores, -k)[-k]
    rows = numpy.flatnonzero(scores >= kth_best)
    # The ids are ascending, so a stable sort leaves equal scores in order of id.
    best = rows[numpy.argsort(-scores[rows], kind="stable")][:k]
    return best, scores[best]


def _nearest_signs(signs: numpy.ndarray, vector: Vector, k: int) -> numpy.ndarray:
    """The `k` rows whose signs differ least from those of `vector`, ascending.

    `signs` has 64 of them in each number.
    """
    asked = numpy.packbits(vector > 0).view(numpy.uint64)
    apart = numpy.empty(len(signs), dtype=numpy.uint16)
    for start in range(0, len(signs), 100_000):  # so that the steps in between stay small
        some = signs[start : start + 100_000]
        apart[start : start + 100_000] = numpy.bitwise_count(some ^ asked).sum(1, numpy.uint16)
    return numpy.sort(numpy.argpartition(apart, k - 1)[:k])


def _title(place: Place, title: str, wiki: str) -> str:
    """The title of a passage. In a wiki that is its article, as the parts have no meaning."""
    return f"{place.section.partition(' / ')[0]}, {wiki}" if wiki else title


class Map:
    """The map file `X.sqlite` and the vector files next to it. Read only.

    `source.build` writes the file and `source.vectors` the vectors.

    - `name`: the file name without ".sqlite". A store belongs to the map of this name.
    - `db`: the SQLite connection. The tables are those of `source.SCHEMA`.
    - `ids`: the id of each stored passage vector, ascending.
    - `vectors`: one row for each entry of `ids`, each of length 1.
    - `rows`: how many vectors there are.
    - `dim`: how many numbers each vector has.
    - `query_prefix`: what goes in front of a question before it is embedded.
    """

    def __init__(self, path: str | PathLike[str]) -> None:
        """Open `X.sqlite` with `X.par.ids`, `X.par.f32` and `X.par.json`.

        Raises FileNotFoundError when one of the vector files is missing or still has vectors of
        texts that are not in the map any more, and ValueError when their sizes do not fit together.
        """
        path = Path(path).resolve()
        self.name: str = path.name.removesuffix(".sqlite")
        file = path.with_suffix(".par.json")
        if not file.exists():
            raise FileNotFoundError(
                f"{path} has no vectors: {file} is missing. Run `epistegraph build`."
            )
        self.db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        try:
            if stale(self.db):
                raise FileNotFoundError(f"{path} was changed halfway. Run `epistegraph build`.")
            info = json.loads(file.read_text(encoding="utf-8"))
            self.dim: int = info["dim"]
            self.query_prefix: str = info.get("query_prefix", QUERY_PREFIX)
            self.ids, self.vectors = _open_set(path, self.dim)
        except BaseException:
            self.db.close()
            raise
        self.rows = len(self.ids)
        self._signs: numpy.ndarray | None = None
        if file := signs_file(path, self.rows, self.dim):
            shape = (self.rows, self.dim // 64)
            self._signs = numpy.memmap(file, dtype=numpy.uint64, mode="r", shape=shape)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _select_in(self, sql: str, ids: Iterable[int]) -> Iterator[tuple]:
        """The rows of `sql`, where `{ids}` in it stands for the list of ids.

        Runs the query once per chunk of distinct ids, so any number of ids works. An ORDER BY or a
        DISTINCT in `sql` holds only inside one chunk.
        """
        distinct = sorted({int(i) for i in ids})
        for start in range(0, len(distinct), CHUNK):
            chunk = distinct[start : start + CHUNK]
            yield from self.db.execute(sql.replace("{ids}", ",".join("?" * len(chunk))), chunk)

    def near(self, vector: Vector, n: int, sources: Collection[int] = ()) -> tuple[Near, ...]:
        """Return the `n` passages closest in meaning to `vector`, best first.

        The score is the dot product with the stored vector of the passage. Equal scores: the
        smaller passage id first. With fewer than `n` stored vectors all are returned. `n <= 0`
        gives `()`. With `sources` only passages of the sources with these ids are taken.

        In a large map the candidates are those whose vectors have the most signs in common with
        `vector`. Their number is so large that next to none of the closest is missing.
        """
        parts = [(0, self.rows)]
        if sources:
            width = PAGES * PARAS
            ends = [(id * width, (id + 1) * width) for id in sorted(set(sources))]
            parts = []
            for end in ends:
                start, stop = numpy.searchsorted(self.ids, end).tolist()
                if parts and parts[-1][1] == start:  # one search for sources in a row, as of a wiki
                    start = parts.pop()[0]
                parts.append((start, stop))
        found: list[tuple[float, int]] = []
        for start, end in parts:
            if (most := min(n, end - start)) > 0:
                many = max(CANDIDATES, 20 * most)
                if self._signs is not None and end - start > 10 * many:
                    rows = _nearest_signs(self._signs[start:end], vector, many)
                    at, scores = _best_rows(self.vectors[start:end][rows], vector, most)
                    best = rows[at]
                else:
                    best, scores = _best_rows(self.vectors[start:end], vector, most)
                ids = self.ids[start:end][best].tolist()
                found += zip((-scores).tolist(), ids, strict=True)
        if not found:
            return ()
        found = sorted(found)[:n]
        ids = [id for _, id in found]
        scores = [-score for score, _ in found]
        places = {
            i: Place(page, section, para)
            for i, page, section, para in self._select_in(
                "SELECT id, page, section, para FROM passage WHERE id IN ({ids})", ids
            )
        }
        # A stored vector without a row in `passage` is a broken map: the lookup raises KeyError.
        return tuple(Near(places[i], float(score)) for i, score in zip(ids, scores, strict=True))

    def after(self, places: Iterable[Place], n: int) -> tuple[Place, ...]:
        """Return the `n` passages that follow each place in its source, in the order of the map.

        They can be on later pages. No place comes twice, and the given places are left out. A place
        that the map does not have gives nothing.
        """
        given = set(places)
        found: set[tuple[int, Place]] = set()
        for place in given:
            rows = self.db.execute(
                "SELECT id, page, section, para FROM passage WHERE id > ? AND id < ?"
                " ORDER BY id LIMIT ?",
                (
                    place.page * PARAS + place.para,
                    (place.page // PAGES + 1) * PAGES * PARAS,
                    max(n, 0),
                ),
            )
            found |= {(id, Place(page, section, para)) for id, page, section, para in rows}
        return tuple(place for _, place in sorted(found) if place not in given)

    def closeness(self, vector: Vector, places: Iterable[Place]) -> dict[Place, float]:
        """Return the score of each place, as `near` gives it. One without a vector is missing."""
        by_id = {place.page * PARAS + place.para: place for place in places}
        rows = numpy.searchsorted(self.ids, list(by_id))
        return {
            place: float(self.vectors[row] @ vector)
            for (id, place), row in zip(by_id.items(), rows, strict=True)
            if row < self.rows and self.ids[row] == id
        }

    def stretches(self, places: Iterable[Place]) -> tuple[tuple[Place, ...], ...]:
        """Return the stretch of each place: the passages that are read together with it.

        A stretch holds the places of all passages of one section of one page, in reading order.
        Each stretch comes once, in the order in which `places` first names them. A place whose page
        and section have no passage in the map gives nothing.
        """
        # One entry per page and section, in the order of first naming.
        by_section: dict[tuple[int, str], list[Place]] = {
            (place.page, place.section): [] for place in places
        }
        rows = self._select_in(
            "SELECT page, section, para FROM passage WHERE page IN ({ids}) ORDER BY id",
            (page for page, _ in by_section),
        )
        # A page is never split over two chunks, so the order of its rows holds.
        for page, section, para in rows:
            if (page, section) in by_section:
                by_section[page, section].append(Place(page, section, para))
        return tuple(tuple(stretch) for stretch in by_section.values() if stretch)

    def spans(self, places: Collection[Place]) -> dict[Place, tuple[int, int]]:
        """Return the first and the last block of each passage in the file of its source."""
        rows = self._select_in(
            "SELECT page, section, para, first, last FROM passage WHERE page IN ({ids})",
            (place.page for place in places),
        )
        found = {Place(page, section, para): span for page, section, para, *span in rows}
        return {place: tuple(found[place]) for place in places if place in found}

    def around(self, place: Place, before: int, after: int) -> list[Passage]:
        """Return the passages that stand before and after one in its source, in their order."""
        first = place.page // PAGES * PAGES
        at = (place.page, place.para)
        rows = self.db.execute(
            "SELECT page, section, para FROM passage WHERE page BETWEEN ? AND ?"
            " AND (page, para) < (?, ?) ORDER BY page DESC, para DESC LIMIT ?",
            (first, place.page, *at, before),
        ).fetchall()[::-1]
        rows += self.db.execute(
            "SELECT page, section, para FROM passage WHERE page BETWEEN ? AND ?"
            " AND (page, para) > (?, ?) ORDER BY page, para LIMIT ?",
            (place.page, first + PAGES - 1, *at, after),
        ).fetchall()
        places = [Place(*row) for row in rows]
        found = self.passages(places)
        return [found[some] for some in places]

    def named(self, place: Place, words: str, n: int) -> list[Passage]:
        """Return the first passages of the source of `place` that have a number named in `words`.

        "Eq. 7.36" finds "(7.36)" and what begins with "Eq. 7.36", "Theorem 5" what begins with it.
        """
        first = place.page // PAGES * PAGES
        places: dict[Place, None] = {}
        for kind, number in _NAMED.findall(words):
            if not kind and "." not in number:
                continue
            begins, holds = f"{kind} {number}".strip(), f"({number})"
            rows = self.db.execute(
                "SELECT page, section, para FROM passage WHERE page BETWEEN ? AND ?"
                " AND (substr(text, 1, ?) = ? OR (? AND instr(text, ?)))"
                " ORDER BY substr(text, 1, ?) = ? DESC, page, para LIMIT ?",
                (first, first + PAGES - 1, len(begins), begins, "." in number, holds)
                + (len(begins), begins, n),
            )
            places.update((Place(*row), None) for row in rows)
        places.pop(place, None)
        found = self.passages(places)
        return [found[some] for some in places]

    def passages(self, places: Iterable[Place]) -> dict[Place, Passage]:
        """Return the passage at each place, with its text and the title of its page or article.

        A place that the map does not have is missing from the result.
        """
        texts: dict[Place, tuple[str, str] | None] = {place: None for place in places}
        pages = {place.page for place in texts}

        titles = {}
        for id, title, kind, wiki in self._select_in(
            "SELECT page.id, page.title, source.kind, source.title FROM page"
            " JOIN source ON source.id = page.source WHERE page.id IN ({ids})",
            pages,
        ):
            titles[id] = title, wiki if kind == "wiki" else ""
        for page, section, para, text, kind in self._select_in(
            "SELECT page, section, para, text, kind FROM passage WHERE page IN ({ids})", pages
        ):
            if (place := Place(page, section, para)) in texts:
                texts[place] = text, kind

        # A page with passages but without a row in `page` is a broken map: KeyError.
        return {
            place: Passage(place, _title(place, *titles[place.page]), *found)
            for place, found in texts.items()
            if found is not None
        }
