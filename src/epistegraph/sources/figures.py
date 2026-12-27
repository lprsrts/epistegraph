"""The figures of the sources: found by their captions, and else by what a model says of them.

A model that looks at figures names their subject well and gets details wrong. So its words only
serve to find a figure. They are never a reason in a search, and are shown as those of a model.
"""

import http.client
import json
import sqlite3
import subprocess
import urllib.request
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING

import numpy
from numpy.typing import NDArray

from ..models.embed import headers
from . import mend, source
from .passage import Place

if TYPE_CHECKING:
    from ..models.jobs import Server

_SCHEMA = """
CREATE TABLE IF NOT EXISTS done(source INTEGER PRIMARY KEY, read TEXT);
CREATE TABLE IF NOT EXISTS figure(id INTEGER PRIMARY KEY AUTOINCREMENT, source INTEGER, n INTEGER,
                                  page INTEGER, title TEXT, caption TEXT, said TEXT, vector BLOB,
                                  UNIQUE(source, n));
"""
_CAPTION = 40  # characters from which a caption is enough
_SMALL = 0.02  # of the page: smaller pictures are left out
_REPEATED = 3  # a picture at the same spot of more pages than this is a logo
_AT_ONCE = 32  # texts for one call of the embeddings server
_TIMEOUT = 300  # seconds
_PROMPT = """\
This figure is from "{title}", page {page}.
Its caption: {caption}
Text beside it:
{near}

Say in 1 to 3 sentences what kind of figure it is, what it is about, and which parts and labels can
be seen. Use the text only to name things rightly. Say nothing about directions, connections or
values, and nothing that is not in the figure itself."""


class NoAnswer(RuntimeError):
    """The model that looks at figures cannot be reached, or its answer cannot be read."""


@dataclass(frozen=True, slots=True)
class Figure:
    """A figure. `title` names its source and page. `said` is what a model said of it, or ""."""

    id: int
    place: Place
    title: str
    caption: str
    said: str

    @property
    def text(self) -> str:
        return f"{self.caption} {self.said}".strip()


@dataclass(frozen=True, slots=True)
class _Found:
    """A figure in the blocks of a source. `n` is the position of its block."""

    n: int
    page: int
    box: tuple[float, float, float, float]
    caption: str
    near: str


@contextmanager
def _open(file: Path) -> Iterator[sqlite3.Connection]:
    db = sqlite3.connect(file)
    try:
        db.executescript(_SCHEMA)
        yield db
    finally:
        db.close()


def find(blocks: Sequence[source.Block]) -> list[_Found]:
    """Return the figures among the blocks of a source, without logos and small pictures."""
    pictures = [(n, some) for n, some in enumerate(blocks) if some.kind == "picture" and some.box]
    spots = Counter(_spot(some.box) for _, some in pictures)
    found = []
    for n, some in pictures:
        left, top, right, bottom = some.box
        if (right - left) * (bottom - top) < _SMALL or spots[_spot(some.box)] > _REPEATED:
            continue
        beside = blocks[max(0, n - 1) : n] + blocks[n + 1 : n + 2]
        captions = [b.text for b in beside if b.kind == "caption" and b.page == some.page]
        near = [
            b.text[:500]
            for b in blocks[max(0, n - 4) : n + 5]
            if b.kind in ("text", "list", "heading") and abs(b.page - some.page) < 2
        ]
        text = " ".join(captions[0].split()) if captions else ""
        found.append(_Found(n, some.page, some.box, text, "\n".join(near)[:2500]))
    return found


def _spot(box: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(round(edge, 2) for edge in box)


def update(
    file: Path,
    folders: Sequence[Path],
    embed: Callable[[list[str]], NDArray[numpy.float32]],
    look: Callable[[str, str], str],
    python: Path,
    say: Callable[[str], None],
) -> int:
    """Bring the figures up to date with the sources. Return how many still need the model.

    `look` gives a prompt and a picture in base64 to the model, and `python` runs `readers/crop.py`.
    When the model cannot be reached, the figures with a good caption are taken all the same, and a
    later call does the rest. A stopped call goes on where it was.
    """
    left, reachable = 0, True
    with _open(file) as db:
        known = dict(db.execute("SELECT source, read FROM done"))
        cards = {folder: source.card(folder) for folder in folders}
        for number in known.keys() - {card.id for card in cards.values()}:
            _drop(db, number)
        _mend(db, cards, known, embed)
        for folder, card in cards.items():
            if card.kind not in ("pdf", "image") or known.get(card.id) == card.read:
                continue
            found = find(source.load(folder).blocks)
            begun = f"{card.read} begun"
            if known.get(card.id) != begun:
                _drop(db, card.id)
                with db:
                    db.execute("INSERT INTO done VALUES (?, ?)", (card.id, begun))
            have = {n for (n,) in db.execute("SELECT n FROM figure WHERE source = ?", (card.id,))}
            new = [some for some in found if some.n not in have]
            name = card.name
            _write(db, card, [(s, "") for s in new if len(s.caption) >= _CAPTION], embed)
            rest = [some for some in new if len(some.caption) < _CAPTION]
            missed = 0
            if rest and reachable:
                say(f"{name}: looking at {len(rest)} figures")
                try:
                    pages = replace(card, file=str(source.printed(folder, card) or card.file))
                    missed = _look_at(db, pages, rest, embed, look, python)
                except NoAnswer as error:
                    reachable = False
                    say(f"the figures without a caption have to wait: {error}")
            if rest and not reachable:
                (now,) = db.execute(
                    "SELECT count(*) FROM figure WHERE source = ?", (card.id,)
                ).fetchone()
                left += len(found) - now
                continue
            if missed:
                say(f"{name}: {missed} figures could not be cut out")
            with db:
                db.execute("UPDATE done SET read = ? WHERE source = ?", (card.read, card.id))
    return left


def _mend(
    db: sqlite3.Connection,
    cards: Mapping[Path, source.Card],
    known: Mapping[int, str],
    embed: Callable[[list[str]], NDArray[numpy.float32]],
) -> None:
    """Give the figures the captions that `mend` makes now, when they are from other rules."""
    (version,) = db.execute("PRAGMA user_version").fetchone()
    if version == int(mend.VERSION):
        return
    changes = []
    for folder, card in cards.items():
        if known.get(card.id) not in (card.read, f"{card.read} begun"):
            continue
        captions = {some.n: some.caption for some in find(source.load(folder).blocks)}
        for id, n, caption, said in db.execute(
            "SELECT id, n, caption, said FROM figure WHERE source = ?", (card.id,)
        ):
            if captions.get(n, caption) != caption:
                changes.append((id, captions[n], said))
    made = []
    for some in batched(changes, _AT_ONCE, strict=False):
        vectors = embed([_words(caption, said) for _, caption, said in some])
        made += [
            (caption, vector.astype(numpy.float32).tobytes(), id)
            for (id, caption, _), vector in zip(some, vectors, strict=True)
        ]
    with db:
        db.executemany("UPDATE figure SET caption = ?, vector = ? WHERE id = ?", made)
    db.execute(f"PRAGMA user_version = {int(mend.VERSION)}")
    db.commit()


def _look_at(
    db: sqlite3.Connection,
    card: source.Card,
    figures: Sequence[_Found],
    embed: Callable[[list[str]], NDArray[numpy.float32]],
    look: Callable[[str, str], str],
    python: Path,
) -> int:
    """Let the model say what is in the figures. Return how many could not be cut out."""
    program = Path(__file__).resolve().parent / "readers" / "crop.py"
    missed, said = 0, []
    with subprocess.Popen(
        [str(python), "-I", str(program), card.file],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
    ) as cutter:
        try:
            for some in figures:
                try:
                    print(json.dumps([some.page, some.box]), file=cutter.stdin, flush=True)
                    picture = cutter.stdout.readline().strip()
                except OSError:
                    picture = ""
                if not picture:
                    missed += 1
                    continue
                prompt = _PROMPT.format(
                    title=card.name,
                    page=some.page,
                    caption=some.caption or "none",
                    near=some.near,
                )
                said.append((some, look(prompt, picture)))
                if len(said) == _AT_ONCE:
                    _write(db, card, said, embed)
                    said = []
        finally:
            cutter.terminate()
            _write(db, card, said, embed)
    return missed


def _write(
    db: sqlite3.Connection,
    card: source.Card,
    figures: Sequence[tuple[_Found, str]],
    embed: Callable[[list[str]], NDArray[numpy.float32]],
) -> None:
    for at in range(0, len(figures), _AT_ONCE):
        some = figures[at : at + _AT_ONCE]
        vectors = embed([_words(found.caption, said) for found, said in some])
        with db:
            db.executemany(
                "INSERT INTO figure(source, n, page, title, caption, said, vector)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (card.id, found.n, found.page)
                    + (f"{card.name}, {source.spot(card, found.page)}",)
                    + (found.caption, said, vector.astype(numpy.float32).tobytes())
                    for (found, said), vector in zip(some, vectors, strict=True)
                ],
            )


def _words(caption: str, said: str) -> str:
    """What is embedded of a figure."""
    return f"{caption} {said}".strip()[:2000]


def embed_anew(
    file: Path, embed: Callable[[list[str]], NDArray[numpy.float32]]
) -> list[tuple[bytes, int]]:
    """Make the vectors of all figures with another model. `put_vectors` takes the result."""
    if not file.is_file():
        return []
    with _open(file) as db:
        rows = db.execute("SELECT id, caption, said FROM figure ORDER BY id").fetchall()
    made = []
    for some in batched(rows, 32, strict=False):
        vectors = embed([_words(caption, said) for _, caption, said in some])
        made += [
            (vector.astype(numpy.float32).tobytes(), id)
            for (id, _, _), vector in zip(some, vectors, strict=True)
        ]
    return made


def put_vectors(file: Path, made: Sequence[tuple[bytes, int]]) -> None:
    if made:
        with _open(file) as db, db:
            db.executemany("UPDATE figure SET vector = ? WHERE id = ?", made)


def waiting(file: Path) -> int:
    """Return in how many sources there are figures that nothing has looked at yet."""
    if not file.is_file():
        return 0
    with _open(file) as db:
        return db.execute("SELECT count(*) FROM done WHERE read LIKE '% begun'").fetchone()[0]


def _drop(db: sqlite3.Connection, number: int) -> None:
    with db:
        db.execute("DELETE FROM figure WHERE source = ?", (number,))
        db.execute("DELETE FROM done WHERE source = ?", (number,))


def drop(file: Path, numbers: Sequence[int]) -> None:
    """Remove the figures of sources."""
    if file.is_file():
        with _open(file) as db:
            for number in numbers:
                _drop(db, number)


def near(
    file: Path, vectors: NDArray[numpy.float32], most: int, sources: Collection[int] = ()
) -> list[Figure]:
    """Return the figures nearest to any of the vectors, the nearest of each in turn.

    With `sources` only figures of these are taken.
    """
    if not file.is_file():
        return []
    with _open(file) as db:
        rows = [
            (id, vector)
            for id, number, vector in db.execute("SELECT id, source, vector FROM figure")
            if len(vector) == vectors[0].nbytes and (not sources or number in sources)
        ]
        if not rows:
            return []
        scores = numpy.frombuffer(b"".join(row[1] for row in rows), numpy.float32)
        scores = scores.reshape(len(rows), -1) @ vectors.T
        best = numpy.argsort(-scores, axis=0)[:most]
        return _get(db, list(dict.fromkeys(rows[i][0] for i in best.flatten())))


def get(file: Path, ids: Sequence[int]) -> list[Figure]:
    """Return the figures with these numbers, without those that are gone."""
    if not file.is_file():
        return []
    with _open(file) as db:
        return _get(db, ids)


def spots(file: Path, ids: Sequence[int]) -> dict[int, tuple[int, int, str]]:
    """Where figures stand: the source, the position of the block, and when the source was read."""
    if not file.is_file():
        return {}
    sql = "SELECT source, n, read FROM figure JOIN done USING (source) WHERE id = ?"
    with _open(file) as db:
        rows = {id: db.execute(sql, (id,)).fetchone() for id in ids}
    return {id: (row[0], row[1], row[2].removesuffix(" begun")) for id, row in rows.items() if row}


def _get(db: sqlite3.Connection, ids: Sequence[int]) -> list[Figure]:
    found = []
    for id in ids:
        row = db.execute(
            "SELECT source, page, title, caption, said FROM figure WHERE id = ?", (id,)
        ).fetchone()
        if row:
            number, page, title, caption, said = row
            place = Place(number * source.PAGES + page, "", 0)
            found.append(Figure(id, place, title, caption, said))
    return found


def add_to(figure: Figure, sources: int) -> Figure:
    """The figure with this added to its number and to that of its source."""
    place = replace(figure.place, page=figure.place.page + sources * source.PAGES)
    return replace(figure, id=figure.id + sources, place=place)


def look(prompt: str, picture: str, server: "Server") -> str:
    """Ask the model about a picture. Raises NoAnswer."""
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture}"}},
        {"type": "text", "text": prompt},
    ]
    messages = [{"role": "user", "content": content}]
    body = {
        "model": server.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 300,
    }
    request = urllib.request.Request(
        server.url, json.dumps(body).encode(), headers(server), method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
            answer = json.load(response)["choices"][0]["message"]["content"]
        return " ".join(answer.split())
    except (OSError, http.client.HTTPException) as error:
        raise NoAnswer(str(error) or type(error).__name__) from error
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise NoAnswer("its answer cannot be read") from error
