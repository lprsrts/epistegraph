"""The sources, and the map that is made from them.

A reader program turns one file (a book, a paper, a web page) into a folder with two files. That
folder is a source. Its form is the same for every kind of file.

    <folder>/card.json     what the source is: one JSON object
    <folder>/blocks.jsonl  its text as blocks in reading order, one JSON object a line

The keys of `card.json`. Only `id` and `name` must be there, and other keys are ignored:
- `id`: an integer from 1.
- `name`: the file name without its ending.
- `title`, `author`, `language`.
- `year`: an integer or null.
- `file`: the file that was read. `kind`: its kind, for example "pdf". `pages`: how many it has.
- `sha256`: the checksum of the file.
- `reader`: the program that read it. `read`: when it did, as ISO time.
- `folder`: the folder that was added when the file was found in it. For a part of a wiki it is the
  export.
- `site`: the address of a wiki, to which the name of an article is added.

A file with lines instead of pages, such as code, has the line where a piece starts as the page of
that piece. So `pages` is then its number of lines, and `kind` is one of `LINED`. Slides and
sheets are pages. A file with neither, such as a web page, is cut into parts that are read together.

The keys of a line of `blocks.jsonl`. The last four are optional, and other keys are ignored:
- `page`: the page of the file, an integer from 1. It never goes down from line to line.
- `kind`: one of `BLOCK_KINDS`.
- `text`: the text of the block.
- `level`: the level of a heading.
- `latex`: the LaTeX of a formula that was read from its picture.
- `box`: where the block is on its page, `[left, top, right, bottom]` as fractions of the page from
  its top-left corner.
- `line`: the line of the file where the block starts, for a file with lines.

Most kinds of a block say what they are. An `index` is a table of contents or an index: it only
points to other places. `header` and `footer` are the running head and the page number of a page.

`load` reads a source, `paragraphs` gives its passages, `build` writes the map, `extend` adds
sources to it, `replace` and `remove` change those that are in it, and `vectors` makes one vector
for every passage.
"""

import hashlib
import json
import math
import os
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import asdict, astuple, dataclass
from dataclasses import replace as with_other
from datetime import UTC, datetime
from itertools import batched
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO

import numpy
from numpy.typing import NDArray

from .. import config
from ..models import embed as embedding
from . import boxes, layout, mend
from .passage import Place

BLOCK_KINDS = (
    "heading",
    "text",
    "list",
    "formula",
    "code",
    "table",
    "index",
    "caption",
    "footnote",
    "picture",
    "header",
    "footer",
)
"""The kinds of a block."""

# By which a source is split into passages, with those of `mend` and `boxes`. A map made with others
# gets its passages anew. Kinds that are not here never had others.
RULES = {"pdf": "2", "wiki": "3", "markdown": "3"}
GAP = "[…]"  # stands in a passage for a formula that could not be read

PASSAGE_KINDS = ("text", "list", "formula", "code", "table", "caption", "footnote")
"""The kinds of a passage: the kinds of a block that can start one."""

LINED = ("text", "markdown", "code")
"""The kinds of files that have lines and no pages."""

_UNITS = dict.fromkeys(LINED, "line") | {
    "slides": "slide",
    "sheet": "sheet",
    "document": "part",
    "wiki": "part",
}
_NAMED = (*LINED, "slides", "sheet")  # kinds whose passages need their file to be understood

# Goes in front of every question before it is embedded.
QUERY_PREFIX = (
    "Instruct: Given a question or a description, retrieve the passage that it is about\nQuery: "
)

MAX_CHARS = 4000  # of a passage, for its vector
MIN_CHARS = 500  # a refused text is not cut below this
PAGES = 100_000  # page id = source id * PAGES + page number
LARGE = 400_000  # vectors: a larger map is searched by their signs first
PARAS = 1_000  # passage id = page id * PARAS + number of the passage on its page
ROWS = 4096  # rows of vectors that are in memory at a time

SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE source(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
                    author TEXT NOT NULL, year INTEGER, language TEXT NOT NULL, file TEXT NOT NULL,
                    kind TEXT NOT NULL, pages INTEGER NOT NULL, sha256 TEXT NOT NULL,
                    reader TEXT NOT NULL, read TEXT NOT NULL, blocks INTEGER NOT NULL,
                    passages INTEGER NOT NULL);
CREATE TABLE page(id INTEGER PRIMARY KEY, source INTEGER NOT NULL, number INTEGER NOT NULL,
                  title TEXT NOT NULL);
CREATE TABLE passage(id INTEGER PRIMARY KEY, page INTEGER NOT NULL, section TEXT NOT NULL,
                     para INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
                     first INTEGER NOT NULL, last INTEGER NOT NULL);
"""

INDEXES = """
CREATE INDEX page_source ON page(source, number);
CREATE INDEX passage_page ON passage(page, section, para);
"""

_ENDINGS = ("ids", "f32", "json")  # of the vector files, after ".par."


@dataclass(frozen=True, slots=True)
class Card:
    """What a source is.

    `name` is the file name without its ending. `file` is the file that was read, `kind` its kind,
    `pages` its number of pages and `sha256` its checksum. `reader` is the program that read it, and
    `read` the time when it did, as ISO text. `folder` is the folder in which the file was found,
    "" when the file was added alone. `site` is the address of a wiki.
    """

    id: int
    name: str
    title: str = ""
    author: str = ""
    year: int | None = None
    language: str = ""
    file: str = ""
    kind: str = ""
    pages: int = 0
    sha256: str = ""
    reader: str = ""
    read: str = ""
    folder: str = ""
    site: str = ""


@dataclass(frozen=True, slots=True)
class Block:
    """One piece of a page, as the reader program found it.

    `kind` is one of `BLOCK_KINDS`. `level` is the level of a heading, 0 when not given. `latex` is
    the LaTeX of a formula that was read from its picture, else "". `box` is where the block is on
    the page: left, top, right, bottom as fractions of the page from its top-left corner. `line` is
    where the block starts in a file with lines, else 0.
    """

    page: int
    kind: str
    text: str
    level: int = 0
    latex: str = ""
    box: tuple[float, float, float, float] | None = None
    line: int = 0


@dataclass(frozen=True, slots=True)
class Source:
    """One source: its card, and its blocks in reading order."""

    card: Card
    blocks: tuple[Block, ...]


@dataclass(frozen=True, slots=True)
class Paragraph:
    """One passage of a source.

    `page` is the page of the file, `section` the heading the passage stands under, and `para` its
    number on that page, from 1. `kind` is one of `PASSAGE_KINDS`. `first` and `last` are the
    positions of its first and its last block among the blocks of the source, from 0, as
    `layout.in_order` puts them.
    """

    page: int
    section: str
    para: int
    kind: str
    text: str
    first: int
    last: int


@dataclass(frozen=True, slots=True)
class Built:
    """How many sources, pages and passages a map holds, or how many were added to it."""

    sources: int
    pages: int
    passages: int


def card(folder: str | PathLike[str]) -> Card:
    """Read only the card of a source.

    Fields that the card does not have get the defaults of `Card`. Raises FileNotFoundError when
    `card.json` is missing, and ValueError, which names the file, when it does not have the
    described form.
    """
    path = Path(folder) / "card.json"
    try:
        return _card(_json_object(path.read_bytes()))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def checksum(file: str | PathLike[str]) -> str:
    """Return the SHA-256 of the file as hex, as the reader program writes it into the card."""
    with open(file, "rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def write(folder: str | PathLike[str], source: Source) -> None:
    """Write the two files of a source into the folder, which must be there. The card goes last."""
    lines = []
    for block in source.blocks:
        values = {"page": block.page, "kind": block.kind, "text": block.text}
        values |= {k: v for k in ("level", "latex", "box", "line") if (v := getattr(block, k))}
        lines.append(json.dumps(values, ensure_ascii=False) + "\n")
    about = json.dumps(asdict(source.card), ensure_ascii=False, indent=1) + "\n"
    for name, text in (("blocks.jsonl", "".join(lines)), ("card.json", about)):
        _write_whole(Path(folder) / name, text.encode("utf-8", errors="backslashreplace"))


def note(at: str | PathLike[str], **changes: str | int) -> None:
    """Write new values into the card of the source in the folder `at`.

    For example `file`, when its file was moved. The other keys of the card stay as they are. The
    card is written whole or not at all. Raises the errors of `card`.
    """
    card(at)
    path = Path(at) / "card.json"
    values = _json_object(path.read_bytes()) | changes
    text = json.dumps(values, ensure_ascii=False, indent=1) + "\n"
    # UTF-8 cannot hold half of a character pair. This writes it as JSON does, as \udXXX.
    _write_whole(path, text.encode("utf-8", errors="backslashreplace"))


def load(folder: str | PathLike[str]) -> Source:
    """Read the folder of a source: its card, and its blocks in the order of the file.

    The module docstring describes the two files. The texts of a PDF file are repaired as
    `mend` says, in its code only the umlauts, and the boxes of a wiki as `boxes` says. Fields
    that the card does not have get the defaults of `Card`.

    Raises FileNotFoundError when one of the files is missing, and ValueError when a file does not
    have the described form. The message names the file, and for a block the number of its line.
    """
    about = card(folder)
    path = Path(folder) / "blocks.jsonl"
    blocks: list[Block] = []
    # Split as bytes, so that a line that is not UTF-8 is still reported with its number.
    for number, line in enumerate(path.read_bytes().split(b"\n"), start=1):
        try:
            if not line.decode("utf-8").strip():
                continue
            block = _block(_json_object(line))
            if blocks and block.page < blocks[-1].page:
                raise ValueError(f"page {block.page} comes after page {blocks[-1].page}")
        except ValueError as error:
            raise ValueError(f"{path}, line {number}: {error}") from error
        blocks.append(block)
    if about.kind == "pdf":
        prose = iter(mend.texts([block.text for block in blocks if block.kind != "code"]))
        for n, block in enumerate(blocks):
            text = mend.umlauts(block.text) if block.kind == "code" else next(prose)
            if text != block.text:
                blocks[n] = with_other(block, text=text)
    elif about.kind == "wiki":
        for n, block in enumerate(blocks):
            if block.kind == "table" and (text := boxes.readable(block.text)) != block.text:
                blocks[n] = with_other(block, text=text)
    return Source(about, tuple(blocks))


def _json_object(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"))
    except RecursionError as error:
        raise ValueError("the JSON is nested too deeply") from error
    if not isinstance(value, dict):
        raise ValueError("not a JSON object")
    return value


def _card(values: dict[str, Any]) -> Card:
    """The card that these values give. Raises ValueError when a value does not fit."""
    card = Card(
        id=_integer(values, "id", least=1),
        name=_string(values, "name"),
        title=_string(values, "title", ""),
        author=_string(values, "author", ""),
        year=None if values.get("year") is None else _integer(values, "year"),
        language=_string(values, "language", ""),
        file=_string(values, "file", ""),
        kind=_string(values, "kind", ""),
        pages=_integer(values, "pages", 0, least=0),
        sha256=_string(values, "sha256", ""),
        reader=_string(values, "reader", ""),
        read=_string(values, "read", ""),
        folder=_string(values, "folder", ""),
        site=_string(values, "site", ""),
    )
    if not card.name:
        raise ValueError("`name` is empty")
    return card


def _block(values: dict[str, Any]) -> Block:
    """The block that these values give. Raises ValueError when a value does not fit."""
    kind = _string(values, "kind")
    if kind not in BLOCK_KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    return Block(
        page=_integer(values, "page", least=1),
        kind=kind,
        text=_string(values, "text"),
        level=_integer(values, "level", 0),
        latex=_string(values, "latex", ""),
        box=_box(values["box"]) if "box" in values else None,
        line=_integer(values, "line", 0, least=0),
    )


def _string(values: dict[str, Any], key: str, default: str | None = None) -> str:
    """The string at `key`. Without a default the key must be there."""
    value = values.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"`{key}` must be a string")
    return value


def _integer(
    values: dict[str, Any], key: str, default: int | None = None, *, least: int | None = None
) -> int:
    """The integer at `key`, not below `least`. Without a default the key must be there."""
    value = values.get(key, default)
    # Not `isinstance`: True and False are instances of int.
    if type(value) is not int:
        raise ValueError(f"`{key}` must be an integer")
    if least is not None and value < least:
        raise ValueError(f"`{key}` must be at least {least}")
    return value


def _box(value: Any) -> tuple[float, float, float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(type(number) not in (int, float) for number in value)
    ):
        raise ValueError("`box` must be a list of four numbers")
    try:
        left, top, right, bottom = map(float, value)
    except OverflowError as error:
        raise ValueError("a number of `box` is too large") from error
    if not all(map(math.isfinite, (left, top, right, bottom))):
        raise ValueError("the numbers of `box` must be finite")
    return left, top, right, bottom


_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)
# Control characters, the replacement character and the private use areas.
_SAYS_NOTHING = re.compile(
    "[\\x00-\\x08\\x0e-\\x1f\\x7f-\\x9f\\ue000-\\uf8ff\\ufffd"
    "\\U000f0000-\\U000ffffd\\U00100000-\\U0010fffd]"
)
# Kinds of blocks that give no passage, and kinds that are skipped inside a table or an index.
_SKIPPED = ("header", "footer", "picture", "index")
_SKIPPED_INSIDE = ("text", "list", "code", "formula")
# For a kind of block that can join: the kinds of the passages it joins.
_JOINS = {"list": ("list",), "formula": ("text", "list", "formula")}


def _clean(text: str) -> str:
    """The text without ligatures, unreadable characters and extra whitespace, in form NFC."""
    text = _SAYS_NOTHING.sub(" ", text.translate(_LIGATURES))
    return unicodedata.normalize("NFC", " ".join(text.split()))


def _laid_out(text: str) -> str:
    """The text with its lines and spaces, but without unreadable characters."""
    return _SAYS_NOTHING.sub(" ", text).strip("\n").rstrip()


def _has_letter(text: str) -> bool:
    return any(map(str.isalpha, text))


def _is_inside(block: Block, boxes: Iterable[tuple[float, float, float, float]]) -> bool:
    """Whether the middle of the block lies in one of the boxes. The edges count as inside."""
    if block.box is None:
        return False
    left, top, right, bottom = block.box
    x, y = (left + right) / 2, (top + bottom) / 2
    return any(
        min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1)
        for x0, y0, x1, y1 in boxes
    )


@dataclass(slots=True)
class _Growing:
    """A passage while `paragraphs` still joins blocks to it. `texts`: one of each block."""

    page: int
    section: str
    kind: str
    texts: list[str]
    first: int
    last: int


def paragraphs(blocks: Iterable[Block], kind: str) -> tuple[Paragraph, ...]:
    """Return the passages of a source of this kind, the author's paragraphs, in reading order.

    - A heading gives no passage. It is the section of the passages after it.
    - Page headers, page footers, pictures and indexes are left out, and so are the lines inside the
      box of a table or an index. A passage without any letter is left out too.
    - A displayed formula stands inside a paragraph, so it is joined with the text before and after
      it. List items that follow each other are one passage.
    - Nothing is joined over a heading or over the end of a page.
    - Blocks that the reader put out of place are taken where they stand, as `layout.in_order` says.
      A formula that is still further up than the block before it is not joined to it.
    - For a formula without a text stands `GAP`, also when only its number is there.

    The texts are cleaned: plain letters for ligatures, single spaces, Unicode form NFC. A formula
    gives its LaTeX when it has one. Code and tables that are not from a printed page
    keep their lines, and so does all of Markdown, where they part the items of a list. Raises
    ValueError for a block of an unknown kind.
    """
    in_lines = kind == "markdown"
    blocks = layout.in_order(blocks)
    holders = defaultdict(list)  # page: the boxes of its tables and indexes
    for position, block in enumerate(blocks):
        if block.kind not in BLOCK_KINDS:
            raise ValueError(f"block {position}: unknown kind {block.kind!r}")
        if block.kind in ("table", "index") and block.box is not None:
            holders[block.page].append(block.box)

    grown: list[_Growing] = []
    section = ""
    before: _Growing | None = None  # the passage before the block, None after a heading
    last_kind = ""  # the kind that the last block of `before` counts as
    pages = defaultdict(list)
    for block in blocks:
        pages[block.page].append(block)
    for position, block in enumerate(blocks):
        if block.kind in _SKIPPED:
            continue
        reads = block.kind == "formula" and not layout.is_number(block)
        text = _clean(block.latex) if reads else ""
        if (block.line or block.box is None) and block.kind in ("code", "table"):
            text = _laid_out(block.text)
        elif in_lines and block.kind != "heading":
            text = unicodedata.normalize("NFC", _laid_out(block.text))
        text = text or _clean(block.text)
        if block.kind in _SKIPPED_INSIDE and _is_inside(block, holders.get(block.page, ())):
            continue
        if not text:
            # It joins no text after it, because nobody knows whether the sentence goes on.
            if (
                block.kind == "formula"
                and before is not None
                and before.page == block.page
                and before.kind in _JOINS["formula"]
                and not layout.goes_back(block, blocks[before.last])
            ):
                before.texts.append(GAP)
                before.last = position
            continue
        if layout.is_number(block) and layout.room_of(block, pages[block.page]):
            text = f"{GAP} {text}"
        if block.kind == "heading":
            section = text
            before = None
            continue

        # A text without a letter is a piece of a formula.
        kind = "formula" if block.kind == "text" and not _has_letter(text) else block.kind
        if before is None or before.page != block.page:
            joins = False
        elif kind == "text":
            joins = last_kind == "formula"
        else:
            joins = before.kind in _JOINS.get(kind, ())
        if kind == "formula" and joins and layout.goes_back(block, blocks[before.last]):
            joins = False
        if joins:
            before.texts.append(text)
            before.last = position
        else:
            before = _Growing(block.page, section, block.kind, [text], position, position)
            grown.append(before)
        last_kind = kind

    found: list[Paragraph] = []
    on_page: Counter[int] = Counter()  # how many passages each page has so far
    for one in grown:
        text = ("\n\n" if in_lines else " ").join(one.texts)
        if not _has_letter(text):
            continue
        on_page[one.page] += 1
        para = on_page[one.page]
        found.append(Paragraph(one.page, one.section, para, one.kind, text, one.first, one.last))
    return tuple(found)


def build(sources: Iterable[Source], path: str | PathLike[str], *, now: str | None = None) -> Built:
    """Write the map `path` from the sources, and return how much it holds.

    The tables are those of `SCHEMA`. The vectors are not made here, see `vectors`. `now` is the
    time of building that is written into the map, by default the time now in UTC. The folder of
    `path` is created when it is missing. The file gets its name only when it is complete, so a
    build that stops leaves no map.

    Raises FileExistsError when `path` exists. Raises ValueError when two sources have the same id
    or the same name, when a passage is on a page above 99,999, and when a page has more than 999
    passages.
    """
    if now is None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists already")
    tmp = path.with_name(path.name + ".tmp")
    try:
        ordered = sorted(sources, key=lambda source: source.card.id)
        _check_unique("id", [source.card.id for source in ordered])
        _check_unique("name", [source.card.name for source in ordered])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.unlink(missing_ok=True)
        with closing(sqlite3.connect(tmp)) as db:
            # A failed build is removed whole, so SQLite needs no journal to undo it.
            db.execute("PRAGMA journal_mode = OFF")
            db.executescript(SCHEMA)
            built = _write_sources(db, ordered)
            _write_meta(db, {"built": now, **asdict(built)})
            db.commit()
            db.executescript(INDEXES)
        tmp.rename(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return built


def known(path: str | PathLike[str]) -> dict[int, tuple[str, int]]:
    """Return for the id of every source in the map when it was read and how many passages it has.

    Raises FileNotFoundError when the map is missing.
    """
    with closing(_open(path)) as db:
        rows = db.execute("SELECT id, read, passages FROM source ORDER BY id")
        return {id: (read, passages) for id, read, passages in rows}


def split_before(path: str | PathLike[str]) -> frozenset[int]:
    """Return the ids of the sources in the map that were split by other rules than `RULES`."""
    with closing(_open(path)) as db:
        kinds = db.execute("SELECT id, kind FROM source").fetchall()
        return frozenset(id for id, kind in kinds if kind in RULES and not is_split_now(db, id))


def is_split_now(db: sqlite3.Connection, number: int) -> bool:
    """Say whether a source in the map was split by the rules as they are now."""
    row = db.execute(
        "SELECT kind, value FROM source LEFT JOIN meta ON key = ? WHERE id = ?",
        (_rules_key(number), number),
    ).fetchone()
    return row is not None and row[1] == RULES.get(row[0], "2")


def _rules_key(number: int) -> str:
    return f"rules of {number}"


def extend(
    sources: Iterable[Source], path: str | PathLike[str], *, now: str | None = None
) -> Built:
    """Add the sources that the map `path` does not have yet, and return how much was added.

    A source whose id is in the map is skipped, also when it was read again. The rows that are there
    stay as they are, and the new ones get their ids as in `build`. All are written or none. When
    there is nothing new, nothing is written. The vectors are not made here, see `vectors`.

    In `meta`, `sources`, `pages` and `passages` become the new totals, and `extended` gets `now`,
    by default the time now in UTC. `built` stays, because the vector files name it.

    Raises FileNotFoundError when the map is missing. Raises ValueError when a new source has the
    name of a source in the map, when two new sources have the same id or the same name, and for the
    limits of `build`.
    """
    if now is None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
    ordered = sorted(sources, key=lambda source: source.card.id)
    # `with db` commits, or takes everything back after an error.
    with closing(_open(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        there = dict(db.execute("SELECT id, name FROM source"))
        new = [source for source in ordered if source.card.id not in there]
        if not new:
            return Built(0, 0, 0)
        names = [source.card.name for source in new]
        _check_unique("id", [source.card.id for source in new])
        _check_unique("name", names)
        if taken := set(names) & set(there.values()):
            raise ValueError(f"the map has another source with the name {min(taken)!r}")
        added = _write_sources(db, new)
        _write_totals(db, now)
    return added


def changed(source: Source, path: str | PathLike[str]) -> frozenset[Place]:
    """Return the places in the map `path` where this source, read again, has another text.

    A section on a page is read as one, so when one of its passages is another one, is new or is
    gone, all its places in the map are in the result.
    """
    number = source.card.id
    new = defaultdict(set)
    for p in paragraphs(source.blocks, source.card.kind):
        new[number * PAGES + p.page, p.section].add((p.para, p.text))
    old = defaultdict(set)
    with closing(_open(path)) as db:
        for page, section, para, text in db.execute(
            "SELECT page, section, para, text FROM passage WHERE id BETWEEN ? AND ?", _span(number)
        ):
            old[page, section].add((para, text))
    return frozenset(
        Place(page, section, para)
        for (page, section), passages in old.items()
        if passages != new.get((page, section))
        for para, _ in passages
    )


def replace(
    sources: Iterable[Source],
    path: str | PathLike[str],
    *,
    now: str | None = None,
    drop: bool = True,
) -> Built:
    """Put sources into the map `path` in place of those with their ids. Return how much they have.

    The vectors of passages whose text is another one now, or which are gone, are removed. Those of
    the new texts are not made here, see `vectors`. Without `drop` they are only marked, and the
    next `vectors` removes them. It writes the files anew, which takes long for a large map.

    Raises FileNotFoundError when the map is missing, and ValueError for the limits of `build`.
    """
    with closing(_open(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        sources = list(sources)
        old = {id: text for some in sources for id, text in _take_out(db, some.card.id).items()}
        written = _write_sources(db, sources)
        new = {id: text for some in sources for id, text in _texts(db, some.card.id).items()}
        _mark_stale(db, [id for id, text in old.items() if new.get(id) != text])
        _write_totals(db, now)
    if drop:
        _drop_stale(Path(path).resolve())
    return written


def remove(numbers: Iterable[int], path: str | PathLike[str], *, now: str | None = None) -> None:
    """Take the sources with these ids out of the map `path`, with their vectors.

    An id that the map does not have changes nothing. Raises FileNotFoundError when the map is
    missing.
    """
    with closing(_open(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _mark_stale(db, [id for number in numbers for id in _take_out(db, number)])
        _write_totals(db, now)
    _drop_stale(Path(path).resolve())


def _span(number: int) -> tuple[int, int]:
    """The smallest and the largest passage id that a source can have."""
    return number * PAGES * PARAS, (number + 1) * PAGES * PARAS - 1


def _texts(db: sqlite3.Connection, number: int) -> dict[int, str]:
    """The section and the text of each passage of a source, as one text, by its id."""
    return dict(
        db.execute(
            "SELECT id, section || char(10) || text FROM passage WHERE id BETWEEN ? AND ?",
            _span(number),
        )
    )


def _take_out(db: sqlite3.Connection, number: int) -> dict[int, str]:
    """Remove the rows of a source, and return what `_texts` said before."""
    texts = _texts(db, number)
    db.execute("DELETE FROM passage WHERE id BETWEEN ? AND ?", _span(number))
    db.execute("DELETE FROM page WHERE source = ?", (number,))
    db.execute("DELETE FROM source WHERE id = ?", (number,))
    db.execute("DELETE FROM meta WHERE key = ?", (_rules_key(number),))
    return texts


def _write_totals(db: sqlite3.Connection, now: str | None) -> None:
    """Write into `meta` how much the map holds, and that it was changed `now`."""
    totals = {
        f"{table}s": db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("source", "page", "passage")
    }
    now = now or datetime.now(UTC).isoformat(timespec="seconds")
    _write_meta(db, {"extended": now, **totals})


def wordings(path: str | PathLike[str], number: int) -> dict[int, tuple[str, str]]:
    """Return the section and the text of every passage of a source in the map, by its id."""
    with closing(_open(path)) as db:
        rows = db.execute(
            "SELECT id, section, text FROM passage WHERE id BETWEEN ? AND ?", _span(number)
        )
        return {id: (section, text) for id, section, text in rows}


def stale(db: sqlite3.Connection) -> set[int]:
    """The ids whose stored vector does not belong to the text in the map.

    They are in the map only between a change of its rows and that of the vector files. So a stop
    in between is seen, and the next `vectors` does the rest.
    """
    row = db.execute("SELECT value FROM meta WHERE key = 'stale'").fetchone()
    return set(json.loads(row[0])) if row else set()


def _mark_stale(db: sqlite3.Connection, ids: Iterable[int]) -> None:
    if marked := stale(db) | set(ids):
        _write_meta(db, {"stale": json.dumps(sorted(marked))})


def _open(path: str | PathLike[str]) -> sqlite3.Connection:
    """Open a map that is there. Raises FileNotFoundError when it is not."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"there is no map {path}")
    # Not read only: after a power cut in `extend`, SQLite has to undo what was half written.
    return sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)


def _check_unique(what: str, values: list[Any]) -> None:
    twice = [value for value, count in Counter(values).items() if count > 1]
    if twice:
        raise ValueError(f"two sources have the same {what}: {twice[0]!r}")


def _write_sources(db: sqlite3.Connection, sources: list[Source]) -> Built:
    """Write the rows of the sources, and return how much was written. The caller commits them."""
    pages = passages = 0
    for source in sources:
        found = paragraphs(source.blocks, source.card.kind)
        pages += _write_source(db, source, found)
        passages += len(found)
    return Built(len(sources), pages, passages)


def _write_meta(db: sqlite3.Connection, meta: dict[str, Any]) -> None:
    db.executemany("REPLACE INTO meta VALUES (?,?)", [(k, str(v)) for k, v in meta.items()])


def unit(kind: str) -> str:
    """Return what the pages of a file of this kind are: "page", "line", "slide", "part" …"""
    return _UNITS.get(kind, "page")


def spot(card: Card, page: int) -> str:
    """Return how a page of this source is named, such as "p. 12" or "line 12"."""
    return f"{_UNITS.get(card.kind, 'p.')} {page}"


def printed(folder: Path, card: Card) -> Path | None:
    """Return the PDF file with the pages of a source as they are printed, if it has one.

    For a picture the reader program has made it, in the folder of the source.
    """
    file = folder / "pages.pdf" if card.kind == "image" else Path(card.file)
    return file if file.suffix.lower() == ".pdf" and file.is_file() else None


def _write_source(db: sqlite3.Connection, source: Source, found: tuple[Paragraph, ...]) -> int:
    """Write the rows of one source, and return how many of its pages have a passage."""
    card = source.card
    on_page = Counter(p.page for p in found)
    for number, count in on_page.items():
        if number >= PAGES:
            raise ValueError(f"{card.name}: page {number} is above {PAGES - 1}")
        if count >= PARAS:
            raise ValueError(
                f"{card.name}, {spot(card, number)}: {count} passages, "
                f"more than {PARAS - 1} on one page"
            )

    first_id = card.id * PAGES
    # The fields of `Card` before `folder` and the first columns of the table have the same order.
    values = (*astuple(card)[:-2], len(source.blocks), len(found))
    db.execute(f"INSERT INTO source VALUES ({','.join('?' * len(values))})", values)
    _write_meta(db, {_rules_key(card.id): RULES.get(card.kind, "2")})
    db.executemany(
        "INSERT INTO page VALUES (?,?,?,?)",
        [
            (first_id + number, card.id, number, f"{card.name}, {spot(card, number)}")
            for number in on_page
        ],
    )
    db.executemany(
        "INSERT INTO passage VALUES (?,?,?,?,?,?,?,?)",
        [
            (
                (first_id + p.page) * PARAS + p.para,
                first_id + p.page,
                p.section,
                p.para,
                p.kind,
                p.text,
                p.first,
                p.last,
            )
            for p in found
        ],
    )
    return len(on_page)


def vectors(
    path: str | PathLike[str],
    embed: Callable[[list[str]], NDArray[numpy.float32]] = embedding.many,
    *,
    batch: int = 32,
    model: str = config.EMBED_MODEL,
    query_prefix: str = QUERY_PREFIX,
    report: Callable[[int, int], None] | None = None,
) -> int:
    """Make one vector for every passage of the map `path`. Return how many this call made.

    `embed` turns a list of texts into one row for each. It gets at most `batch` texts at a time.
    `model` and `query_prefix` are only written down, so `model` must name the model that `embed`
    asks. `report(done, total)` is called after each list is written.

    A passage of a book is embedded as its text alone. In front of a passage of a file with lines, a
    slide or a sheet stand its section and its file, because it often does not say what it belongs
    to, and in front of one of a wiki its article and section. All are cut
    to `MAX_CHARS` characters. When `embed` raises
    `embed.Refused` for a single text, the text is cut further and sent again.

    Three files are written next to the map `X.sqlite`:
    - `X.par.ids`: the ids of all passages, ascending, as int64.
    - `X.par.f32`: one float32 row for each id, in the same order.
    - `X.par.json`: one JSON object with `map` (the file name of the map), `map_built` (when it was
      built), `rows`, `dim`, `dtype`, `model`, `query_prefix`, `passage` (what was embedded),
      `shortened` (the ids of the passages that were cut further) and `finished` (the time).

    When these files are there and the map has more passages, only the passages without a vector are
    embedded, and the files are written anew. The old rows stay the same, byte for byte. When every
    passage has a vector, nothing is done and the result is 0. In `report`, `done` is how many
    passages have a vector and `total` how many the map has.

    For a map with at least `LARGE` passages there is also `X.par.signs`, see `_write_signs`.

    Until every row is there, the finished files stay as they are, and none are there in a first
    run. The new rows are kept in three other files:
    - `X.par.ids.part`: the ids of the passages without a finished vector, in the order in which
      they are embedded. Passages that come into the map later are added at the end.
    - `X.par.f32.part`: the rows that are made so far, in that order.
    - `X.par.json.part`: as `X.par.json`, without `finished`.

    A run that stopped leaves these files, and the next call goes on after the last complete row. At
    the end the rows are put in order in `X.par.f32.tmp`. Then `X.par.f32`, `X.par.ids` and
    `X.par.json` are replaced, in this order, and the unfinished files are removed. After a stop
    in between, `Map` can refuse the files because of their sizes, and the next call does the rest
    without embedding anything again.

    Raises ValueError when `batch` is below 1, when the map has no passages, and when files are
    there that do not fit the map, the model or the prefix. The message says which files to remove.
    Raises RuntimeError when `embed` returns a wrong number of rows or rows of another length, and
    when a text is still refused and would have to be cut below `MIN_CHARS` characters.
    """
    if batch < 1:
        raise ValueError(f"`batch` is {batch}, it must be at least 1")
    # Resolved as in `Map`, so that both look for the files in the same folder.
    path = Path(path).resolve()
    _drop_stale(path)
    files = ids_file, f32_file, json_file = [path.with_suffix(f".par.{e}") for e in _ENDINGS]
    parts = ids_part, f32_part, json_part = [f.with_name(f.name + ".part") for f in files]
    misfit = f"the passage vectors of {path} do not fit this call: remove {_names(files)}"
    part_misfit = (
        f"the unfinished passage vectors of {path} do not fit this call: remove {_names(parts)}"
    )

    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        ids = _passage_ids(db)
        total = len(ids)
        if not total:
            raise ValueError(f"{path} has no passages")
        built = db.execute("SELECT value FROM meta WHERE key = 'built'").fetchone()
        info = {
            "map": path.name,
            "map_built": built[0] if built else None,
            "rows": total,
            "dtype": "float32, unit length",
            "model": model,
            "query_prefix": query_prefix,
            "passage": f"the text of the passage, at most {MAX_CHARS} characters",
        }

        # The finished set. `held` are its ids, and `size` is how many bytes its rows have.
        old = _read_fitting(json_file, info, misfit)
        held = _read_ids(ids_file, misfit)
        size = _size(f32_file) or 0
        if (
            old
            and old.get("rows") == len(held)
            and size == len(held) * old["dim"] * 4
            and numpy.array_equal(held, ids)
        ):
            _remove_parts(path)
            _write_signs(path, len(ids), old["dim"])
            return 0

        # The unfinished set. `planned` are the ids of its rows, those that are still to come too.
        new = _read_fitting(json_part, info, part_misfit)
        if new is None:
            unexplained = [f for f in ((f32_part,) if old else (*files, f32_part)) if f.exists()]
            if unexplained:
                raise ValueError(
                    f"files without a JSON file next to {path}: remove {_names(unexplained)}"
                )
            planned = ids[:0]
        elif ids_part.exists():
            planned = _read_ids(ids_part, part_misfit)
        # An earlier version wrote no `X.par.ids.part`: the rows were those of the whole map.
        elif old is None and new.get("rows") == total:
            planned = ids
        else:
            raise ValueError(part_misfit)
        if not old and not f32_file.exists():
            held = ids[:0]  # the earlier version wrote the ids before the rows

        dims = {found["dim"] for found in (old, new) if found}
        both = numpy.union1d(held, planned)
        if len(dims) > 1 or len(numpy.intersect1d(planned, ids)) != len(planned):
            raise ValueError(part_misfit)
        if not numpy.array_equal(numpy.intersect1d(held, ids), held):
            raise ValueError(misfit)
        dim = dims.pop() if dims else None
        width = (dim or 0) * 4  # bytes of a row
        shortened = {passage for found in (old, new) if found for passage in found["shortened"]}

        # A run that was stopped while it replaced the files: the rows are in place already.
        if new and len(planned) and size == len(both) * width:
            _finish(path, both, info | {"dim": dim}, shortened)
            return vectors(  # the map can have got more passages since then
                path, embed, batch=batch, model=model, query_prefix=query_prefix, report=report
            )
        if size != len(held) * width:
            raise ValueError(misfit)
        if len(both) != len(held) + len(planned):
            raise ValueError(part_misfit)

        done = (_size(f32_part) or 0) // width if new else 0
        if done > len(planned):
            raise ValueError(
                f"{f32_part} has {done} rows, but only {len(planned)} are to be made: "
                f"remove {_names(parts)}"
            )
        if f32_part.exists():
            os.truncate(f32_part, done * width)

        before = done
        missing = numpy.setdiff1d(ids, both)
        planned = numpy.concatenate([planned, missing])
        listed = ids_part.exists() and new is not None and not len(missing)
        for passages in batched(texts(db, planned[done:]), batch, strict=False):
            rows, cut = _embed_list(embed, passages, dim)
            # In this order: a row is never there without its id and the JSON file.
            if not listed:
                _write_whole(ids_part, planned.tobytes())
                listed = True
            if new is None or cut:
                dim = rows.shape[1]
                shortened.update(cut)
                new = info | {"dim": dim, "shortened": sorted(shortened)}
                _write_json(json_part, new)
            with f32_part.open("ab") as file:
                file.write(rows.tobytes())
                _sync(file)
            done += len(passages)
            if report is not None:
                report(len(held) + done, total)

    _merge(f32_file, held, f32_part, planned, dim)
    _finish(path, ids, info | {"dim": dim}, shortened)
    _write_signs(path, len(ids), dim)
    return done - before


def signs_file(path: Path, rows: int, dim: int) -> Path | None:
    """Return the file with the signs of the vectors of a map, None when it does not fit them."""
    file, vectors = path.with_suffix(".par.signs"), path.with_suffix(".par.f32")
    fits = _size(file) == rows * (dim // 8) and file.stat().st_mtime >= vectors.stat().st_mtime
    return file if fits else None


def _write_signs(path: Path, rows: int, dim: int) -> None:
    """Write one bit for each number of the vectors of a large map: whether it is above 0.

    The vectors of a large map do not fit into the memory, and to read them all from the disk takes
    seconds. Their signs are 32 times smaller. `Map.near` finds candidates with them.
    """
    file = path.with_suffix(".par.signs")
    if rows < LARGE or dim % 64:
        file.unlink(missing_ok=True)
        return
    if signs_file(path, rows, dim):
        return
    vectors = _open_rows(path.with_suffix(".par.f32"), dim)
    tmp = file.with_name(file.name + ".tmp")
    with tmp.open("wb") as out:
        for start in range(0, rows, ROWS):
            out.write(numpy.packbits(vectors[start : start + ROWS] > 0, axis=1).tobytes())
        _sync(out)
    os.replace(tmp, file)


def _drop_stale(path: Path) -> None:
    """Remove the vectors of the ids that `stale` names, and then that list.

    After a stop at any point the next call does the rest. Raises ValueError when the vector files
    do not fit together.
    """
    with closing(_open(path)) as db:
        gone = stale(db)
        if not gone:
            return
        ids_file, f32_file, json_file = (path.with_suffix(f".par.{e}") for e in _ENDINGS)
        ids_part, json_part = (path.with_suffix(f".par.{e}.part") for e in ("ids", "json"))
        misfit = f"the passage vectors of {path} do not fit together: remove " + _names(
            [ids_file, f32_file, json_file]
        )
        held, planned = _read_ids(ids_file, misfit), _read_ids(ids_part, misfit)
        if len(planned) and json_part.exists():
            # `vectors` was stopped while it replaced the files: the rows are in place already.
            both = numpy.union1d(held, planned)
            info = _json_object(json_part.read_bytes())
            if _size(f32_file) == len(both) * info["dim"] * 4:
                old = _json_object(json_file.read_bytes()) if json_file.exists() else {}
                _finish(path, both, info, {*info["shortened"], *old.get("shortened", ())})
                held, planned = both, planned[:0]
        if gone.intersection(planned.tolist()):
            _remove_parts(path)
        if json_file.exists():
            info = _json_object(json_file.read_bytes())
            dim = info["dim"]
            keep = ~numpy.isin(held, list(gone))
            size = _size(f32_file)
            if size == len(held) * dim * 4:
                if not keep.all():
                    _keep_rows(f32_file, numpy.flatnonzero(keep), dim)
            elif size != int(keep.sum()) * dim * 4:  # else a stopped call did it already
                raise ValueError(misfit)
            _write_whole(ids_file, held[keep].tobytes())
            shortened = [passage for passage in info["shortened"] if passage not in gone]
            _write_json(json_file, info | {"rows": int(keep.sum()), "shortened": shortened})
        with db:
            db.execute("DELETE FROM meta WHERE key = 'stale'")


def _keep_rows(file: Path, rows: NDArray[numpy.int64], dim: int) -> None:
    """Replace `file` by these of its rows."""
    old = _open_rows(file, dim)
    tmp = file.with_name(file.name + ".tmp")
    with tmp.open("wb") as out:
        for start in range(0, len(rows), ROWS):
            out.write(old[rows[start : start + ROWS]].tobytes())
        _sync(out)
    os.replace(tmp, file)


def _names(files: Iterable[Path]) -> str:
    """The names of the files as a list in words."""
    *first, last = [file.name for file in files]
    return f"{', '.join(first)} and {last}" if first else last


def _merge(
    file: Path,
    held: NDArray[numpy.int64],
    part: Path,
    planned: NDArray[numpy.int64],
    dim: int,
) -> None:
    """Replace `file` by its rows and those of `part`, in ascending order of id.

    `held` are the ids of the rows of `file`, ascending, and `planned` those of `part`.
    """
    old, new = _open_rows(file, dim), _open_rows(part, dim)
    ids = numpy.concatenate([held, planned])
    order = numpy.argsort(ids)  # positions: first the rows of `old`, then those of `new`
    tmp = file.with_name(file.name + ".tmp")
    with tmp.open("wb") as out:
        for start in range(0, len(order), ROWS):
            at = order[start : start + ROWS]
            is_old = at < len(held)
            rows = numpy.empty((len(at), dim), dtype=numpy.float32)
            rows[is_old] = old[at[is_old]]
            rows[~is_old] = new[at[~is_old] - len(held)]
            out.write(rows.tobytes())
        _sync(out)
    os.replace(tmp, file)


def _open_rows(file: Path, dim: int) -> NDArray[numpy.float32]:
    """The rows of the file as a memory map. A file that is missing or empty has none."""
    if not _size(file):  # an empty file cannot be mapped
        return numpy.empty((0, dim), dtype=numpy.float32)
    return numpy.memmap(file, dtype=numpy.float32, mode="r").reshape(-1, dim)


def _finish(
    path: Path, ids: NDArray[numpy.int64], info: dict[str, Any], shortened: set[int]
) -> None:
    """Write the ids and the JSON file of a set whose rows are in place, and remove the parts."""
    ids_file, _, json_file = (path.with_suffix(f".par.{e}") for e in _ENDINGS)
    _write_whole(ids_file, ids.tobytes())
    finished = datetime.now(UTC).isoformat(timespec="seconds")
    about = {"rows": len(ids), "shortened": sorted(shortened), "finished": finished}
    _write_json(json_file, info | about)
    _remove_parts(path)


def _remove_parts(path: Path) -> None:
    """Remove the unfinished files. The rows go first: without the others they say nothing."""
    for ending in ("f32", "json", "ids"):
        path.with_suffix(f".par.{ending}.part").unlink(missing_ok=True)


def _passage_ids(db: sqlite3.Connection) -> NDArray[numpy.int64]:
    """The ids of all passages, ascending."""
    rows = db.execute("SELECT id FROM passage ORDER BY id")
    return numpy.fromiter((passage for (passage,) in rows), dtype=numpy.int64)


def texts(db: sqlite3.Connection, ids: NDArray[numpy.int64]) -> Iterator[tuple[int, str]]:
    """The id and the text to embed of each of these passages, in their order."""
    kinds = {id: (name, k) for id, name, k in db.execute("SELECT id, name, kind FROM source")}
    for passage in ids.tolist():
        section, text = db.execute(
            "SELECT section, text FROM passage WHERE id = ?", (passage,)
        ).fetchone()
        name, kind = kinds[passage // (PAGES * PARAS)]
        if kind in _NAMED:
            text = f"{section} in the file {name}:\n{text}"
        elif kind == "wiki":
            text = f"{section}:\n{text}"
        yield passage, text[:MAX_CHARS]


def _read_ids(file: Path, misfit: str) -> NDArray[numpy.int64]:
    """The ids in the file. A file that is missing has none.

    Raises ValueError with the message `misfit` when the last id is not complete.
    """
    data = file.read_bytes() if file.exists() else b""
    if len(data) % 8:
        raise ValueError(misfit)
    return numpy.frombuffer(data, dtype=numpy.int64)


def _read_fitting(file: Path, info: dict[str, Any], misfit: str) -> dict[str, Any] | None:
    """The JSON object in the file, or None when there is no file.

    Raises ValueError with the message `misfit` when it cannot be read or does not fit `info`.
    """
    if not file.exists():
        return None
    try:
        found = _json_object(file.read_bytes())
    except (OSError, ValueError) as error:
        raise ValueError(misfit) from error
    dim, shortened = found.get("dim"), found.get("shortened")
    # Not `isinstance`: True and False are instances of int.
    fits = (
        all(found.get(k) == info[k] for k in ("map_built", "passage", "model", "query_prefix"))
        and type(dim) is int
        and dim > 0
        and isinstance(shortened, list)
        and all(type(passage) is int for passage in shortened)
    )
    if not fits:
        raise ValueError(misfit)
    return found


def _size(file: Path) -> int | None:
    """How many bytes the file has, None when it is not there."""
    return file.stat().st_size if file.exists() else None


def _sync(file: BinaryIO) -> None:
    file.flush()
    os.fsync(file.fileno())


def _write_whole(file: Path, data: bytes) -> None:
    """Write the file whole or not at all."""
    tmp = file.with_name(file.name + ".tmp")
    with tmp.open("wb") as out:
        out.write(data)
        _sync(out)
    os.replace(tmp, file)


def _write_json(file: Path, values: dict[str, Any]) -> None:
    _write_whole(file, json.dumps(values, indent=2).encode("utf-8"))


def _embed_list(
    embed: Callable[[list[str]], NDArray[numpy.float32]],
    passages: tuple[tuple[int, str], ...],
    dim: int | None,
) -> tuple[NDArray[numpy.float32], list[int]]:
    """One row for each passage (id, text), and the ids of those whose text had to be cut further.

    Every row must have the length `dim`. When it is None, the first row gives it.
    """
    answers = []
    cut = []
    if len(passages) > 1:
        try:
            answers.append(embed([text for _, text in passages]))
        except embedding.Refused:
            pass  # answered below, one text at a time
    if not answers:
        for passage, text in passages:
            answer, was_cut = _embed_one(embed, passage, text)
            answers.append(answer)
            if was_cut:
                cut.append(passage)

    if dim is None:
        dim = answers[0].shape[1]
    for answer in answers:
        if answer.shape[1] != dim:
            raise RuntimeError(f"`embed` returned {answer.shape[1]} numbers, expected {dim}")
    rows = numpy.concatenate(answers).astype(numpy.float32)
    if len(rows) != len(passages):
        raise RuntimeError(f"`embed` returned {len(rows)} rows for {len(passages)} texts")
    return rows, cut


def _embed_one(
    embed: Callable[[list[str]], NDArray[numpy.float32]], passage: int, text: str
) -> tuple[NDArray[numpy.float32], bool]:
    """The row of one passage, and whether its text had to be cut for it."""
    was_cut = False
    while True:
        try:
            return embed([text]), was_cut
        except embedding.Refused as error:
            length = len(text) * 3 // 4
            if length < MIN_CHARS:
                raise RuntimeError(
                    f"passage {passage}: its text is refused at {len(text)} characters, "
                    f"and it is not cut below {MIN_CHARS}"
                ) from error
            text = text[:length]
            was_cut = True
