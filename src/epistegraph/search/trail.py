"""Keeps searches in the store, so that later ones can go on from them.

A passage is kept once. The phrases that it needs belong to a search, because another question can
need others of them, or none.

The sources can change after a search. When a passage has a corrected or a longer text, what was
kept of it goes over to that text. When another passage took its place, it is put aside: it keeps
its text and all that rests on it, and gets a number on its page below 0, where no source has one.
"""

import json
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from ..sources import boxes, libraries, mend
from ..sources.passage import Passage, Place
from ..sources.source import PAGES, PARAS
from ..store import Store
from .backward import Beside, Link, Need, Node, Reasoning, Search
from .compute import Answer, Computation

if TYPE_CHECKING:
    from ..sources.far import Joined

_KEPT = 0.9  # the part of a kept text that a corrected one still has, at least
_CUT = 60  # letters in a row that a correction takes away at most, as those of a page header
_RUN = 5  # letters that stand together in both texts, at least, to count as the same ones
_SHORT = 30  # letters; a shorter text says too little to be found again with other letters


@dataclass(frozen=True, slots=True)
class Kept:
    """A search in the list. `depth` counts the searches above it, `library` names its library."""

    id: int
    question: str
    at: str
    depth: int
    library: str = ""


@dataclass(frozen=True, slots=True)
class Open:
    """Something in a search that is left to do.

    It is a phrase without a passage, by its number `need`, with the title of the passage it is in,
    or without a number the reasoning that the person did not write yet.
    """

    search: int
    question: str
    need: int | None = None
    words: str = ""
    title: str = ""
    looked: bool = False


def save(store: Store, search: Search, person: str) -> None:
    """Write what is new in the search, and put the new numbers into it."""
    now = datetime.now(UTC).isoformat()
    ids: list[tuple[Node | Need | Search | Reasoning, int]] = []  # given only when all is written
    with store.db as db:
        number = search.id
        if number is None:
            number = db.execute(
                "INSERT INTO search(person, question, parent, under, at) VALUES (?, ?, ?, ?, ?)",
                (person, search.question, search.parent, search.under, now),
            ).lastrowid
            ids.append((search, number))
            db.execute(
                "INSERT INTO search_words VALUES (?, ?, ?)", (number, search.full, search.other)
            )
        elif not db.execute("SELECT 1 FROM search WHERE id = ?", (number,)).fetchone():
            raise ValueError("this question was removed")
        shared = _is_shared(store, number)
        numbers = [0]
        pieces = _pieces(search)
        brought: list[Node] = []  # that have the text of the source now, which the store had not
        ahead: dict[int, str] = {}  # texts that another search has brought since this was read
        for i, node in enumerate(search.nodes[1:], 1):
            if node.id is None:
                made = _row_for(db, node, i in pieces)
                if node.role:  # it can have come without one, beside a reasoning
                    db.execute(
                        "UPDATE node SET role = ? WHERE id = ? AND role = ''", (node.role, made)
                    )
                ids.append((node, made))
                numbers.append(made)
                continue
            numbers.append(node.id)
            text, para = db.execute(
                "SELECT text, para FROM node WHERE id = ?", (node.id,)
            ).fetchone()
            if text == node.text:
                continue
            if text == node.kept and para >= 0:
                _give(db, node.id, node.place, text, node.text)
                brought.append(node)
            else:
                ahead[i] = text

        def said(node: int, part: str) -> str:
            """A part of a passage as it stands in the store."""
            there = ahead.get(node)
            return _followed(part, search.nodes[node].text, there) if there else part

        for i, node in enumerate(search.nodes):
            owner = (number, numbers[i])
            if shared:
                owner = (None, numbers[i]) if i else (number, None)
            for n, need in enumerate(node.needs):
                id = need.id
                if id is None:
                    id = db.execute(
                        "INSERT INTO need(search, node, n, words, search_for, other, looked)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (*owner, n) + (said(i, need.words), need.search, need.other, need.looked),
                    ).lastrowid
                    ids.append((need, id))
                else:
                    db.execute("UPDATE need SET looked = ? WHERE id = ?", (need.looked, id))
                # What was removed on another screen does not come back.
                db.executemany(
                    "INSERT OR IGNORE INTO link SELECT id, ?, ?, ? FROM need WHERE id = ?"
                    " AND NOT EXISTS (SELECT 1 FROM refused WHERE need = need.id AND node = ?)",
                    [
                        (numbers[link.node], k, said(link.node, link.quote), id)
                        + (numbers[link.node],)
                        for k, link in enumerate(need.links)
                    ],
                )
        db.executemany(
            "INSERT OR IGNORE INTO search_figure VALUES (?, ?, ?)",
            [(number, n, figure.id) for n, figure in enumerate(search.figures)],
        )
        if search.library is not None:
            db.execute(
                "INSERT OR IGNORE INTO search_library VALUES (?, ?)", (number, search.library.id)
            )
        for some in search.reasonings:
            if not some.at:
                made = db.execute(
                    "INSERT INTO reasoning(person, search, node, text, at, read_with)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (person, number, numbers[some.node] or None)
                    + (some.text, now, _packed(search, some, numbers, said)),
                ).lastrowid
                ids.append((some, made))
    for some, id in ids:
        some.id = id
    for some in brought:
        some.kept = some.text
    for some in search.reasonings:
        some.at = some.at or now


def _pieces(search: Search) -> set[int]:
    """Return the nodes that can be only a piece of their passage: `_put_beside` had no more."""
    return {
        piece.node
        for some in search.reasonings
        if some.at
        for piece in some.beside
        if piece.node and search.nodes[piece.node].text == piece.quote
    }


def _row_for(db: sqlite3.Connection, node: Node, piece: bool) -> int:
    """Return the number of the row for a passage that has none yet, and write it when needed.

    What other searches kept at the same place stays with them.
    """
    place = node.place
    at = (place.page, place.section, place.para)
    known = db.execute(
        "SELECT id, text FROM node WHERE page = ? AND section = ? AND para = ?", at
    ).fetchone()
    if known:
        id, text = known
        # A piece says nothing about the rest of its passage.
        if text == node.text or (node.text in text if node.gone else piece):
            return id
        if not node.gone:
            if _likeness(text, node.text):
                _give(db, id, place, text, node.text)
                return id
            db.execute("UPDATE node SET para = ? WHERE id = ?", (-id, id))
            _name(db, place, id, text)
    before = db.execute(
        "SELECT id FROM node WHERE page = ? AND section = ? AND para < 0 AND text = ?",
        (*at[:2], node.text),
    ).fetchone()
    aside = bool(known) and node.gone
    if before:
        if not aside:  # it stands in the source again
            db.execute("UPDATE node SET para = ? WHERE id = ?", (place.para, before[0]))
        return before[0]
    id = db.execute(
        "INSERT INTO node(page, section, para, title, text, role) VALUES (?, ?, ?, ?, ?, ?)",
        (*at[:2], None if aside else place.para, node.title, node.text, node.role),
    ).lastrowid
    if aside:
        db.execute("UPDATE node SET para = ? WHERE id = ?", (-id, id))
        _name(db, place, id, node.text)
    return id


def _give(db: sqlite3.Connection, node: int, place: Place, old: str, new: str) -> None:
    """Give a kept passage its new text, with all that was kept of the old one."""
    db.execute("UPDATE node SET text = ? WHERE id = ?", (new, node))
    _carry(db, node, old, new)
    _name(db, place, node, old, new)


def _carry(db: sqlite3.Connection, node: int, old: str, new: str) -> None:
    """Give the phrases in a passage, and the quotes from it, the words of its new text."""
    for need, words in db.execute("SELECT id, words FROM need WHERE node = ?", (node,)).fetchall():
        db.execute("UPDATE need SET words = ? WHERE id = ?", (_followed(words, old, new), need))
    for need, quote in db.execute(
        "SELECT need, quote FROM link WHERE node = ?", (node,)
    ).fetchall():
        db.execute(
            "UPDATE link SET quote = ? WHERE need = ? AND node = ?",
            (_followed(quote, old, new), need, node),
        )


def _name(db: sqlite3.Connection, place: Place, node: int, old: str, new: str = "") -> None:
    """Have every reasoning name a passage by its number, since its place says it no longer.

    `old` is the text that it was kept with. With `new` the quotes go over to that text.
    """

    def change(row: dict) -> None:
        if row.get("node") is None and row["place"] == asdict(place) and row["quote"] in old:
            row["node"] = node
        if new and row.get("node") == node:
            row["quote"] = _followed(row["quote"], old, new)

    _change_reasonings(db, change)


def _change_reasonings(db: sqlite3.Connection, change: Callable[[dict], None]) -> None:
    """Change what is kept about the passages beside each reasoning, one after the other."""
    for number, packed in db.execute("SELECT id, read_with FROM reasoning").fetchall():
        whole = json.loads(packed)
        for row in whole["beside"] + whole["untouched"]:
            if row["place"]:
                change(row)
        now = json.dumps(whole, ensure_ascii=False)
        if now != packed:
            db.execute("UPDATE reasoning SET read_with = ? WHERE id = ?", (now, number))


def _followed(part: str, old: str, new: str) -> str:
    """Return a part of the text `old` as it stands in `new`, or as it was when it was removed."""
    if part in new:
        return part
    if part == old:
        return new
    changed = mend.follow(part, old, new)
    # Where a sentence was removed or replaced, only some letters of other words are left.
    alike = SequenceMatcher(None, part, changed, autojunk=False).ratio() > 0.5
    return changed if alike else part


def _is_shared(store: Store, number: int) -> bool:
    """Say whether a search is from the time when a phrase belonged to all searches.

    Those phrases have no search, and those of the question no node. Now the question is node 0.
    """
    return bool(
        store.db.execute(
            "SELECT 1 FROM need WHERE search = ? AND node IS NULL", (number,)
        ).fetchone()
    )


def load(store: Store, map: "Joined", person: str, number: int) -> Search:
    """Return a kept search with its graph. Raises ValueError when there is none."""
    row = store.db.execute(
        "SELECT question, parent, under, full, other FROM search"
        " JOIN search_words ON search_words.search = search.id WHERE id = ? AND person = ?",
        (number, person),
    ).fetchone()
    if row is None:
        raise ValueError(f"there is no search {number}")
    question, parent, under, full, other = row
    search = Search(question, full=full, other=other, parent=parent, under=under, id=number)
    search.library = libraries.of(store, number)
    search.nodes[0].needs = []
    _fill(store, map, person, search)
    if parent is not None:
        search.given, search.about = way(store, parent, under)
        search.thread = thread(store, parent)
    rows = store.db.execute(
        "SELECT node, text, at, read_with, id FROM reasoning WHERE search = ? ORDER BY id",
        (number,),
    ).fetchall()
    _put_beside(store, map, person, search, rows)
    _check(map, search)
    by_id = {node.id: i for i, node in enumerate(search.nodes) if node.id is not None}
    for further, asked, node in store.db.execute(
        "SELECT id, question, under FROM search WHERE parent = ? ORDER BY id", (number,)
    ):
        search.further.setdefault(by_id.get(node, 0), []).append((further, asked))
    for some, (node, *_, id) in zip(search.reasonings, rows, strict=True):
        some.node, some.id = by_id.get(node, 0), id
    search.computed = computations(store, person, number)
    return search


def is_known(store: Store, map: "Joined", person: str, place: Place) -> bool:
    """Say whether the person knows a passage, as it stands in the source now."""
    row = store.db.execute(
        "SELECT text FROM node JOIN known_node ON known_node.node = node.id"
        " WHERE page = ? AND section = ? AND para = ? AND person = ?",
        (place.page, place.section, place.para, person),
    ).fetchone()
    passage = map.passages([place]).get(place)
    return row is not None and passage is not None and passage.text == row[0]


def _fill(store: Store, map: "Joined", person: str, search: Search) -> None:
    """Read the passages of a kept search into it, from the question on.

    Passages from other sources than those of the search are left out.
    """
    position: dict[int, int] = {}
    todo = [(0, 0)]  # positions in the search, with the numbers of the passages in the store
    shared = _is_shared(store, search.id)

    def put(id: int) -> int:
        if id not in position:
            position[id] = len(search.nodes)
            search.nodes.append(_kept_node(store, person, "id = ?", (id,)))
            todo.append((position[id], id))
        return position[id]

    while todo:
        at, id = todo.pop(0)
        if not shared:
            where, values = "search = ? AND node = ?", (search.id, id)
        elif id:
            where, values = "search IS NULL AND node = ?", (id,)
        else:
            where, values = "search = ? AND node IS NULL", (search.id,)
        for need, words, wanted, other, looked in store.db.execute(
            f"SELECT id, words, search_for, other, looked FROM need WHERE {where} ORDER BY n, id",
            values,
        ).fetchall():
            made = Need(words, wanted, other, looked=bool(looked), id=need)
            made.refused = [
                Place(*place)
                for place in store.db.execute(
                    "SELECT page, section, para FROM refused JOIN node ON node.id = refused.node"
                    " WHERE need = ?",
                    (need,),
                )
            ]
            left_out = False
            for node, quote, page in store.db.execute(
                "SELECT node, quote, page FROM link JOIN node ON node.id = link.node"
                " WHERE need = ? ORDER BY link.n",
                (need,),
            ).fetchall():
                if search.sources and page // PAGES not in search.sources:
                    left_out = True
                    continue
                made.links.append(Link(put(node), quote))
            if left_out and not made.links:
                made.looked = False  # it was found, but not in this library
            search.nodes[at].needs.append(made)


def _kept_node(store: Store, person: str, where: str, values: tuple) -> Node | None:
    row = store.db.execute(
        "SELECT id, page, section, para, title, text, role, known_node.at FROM node"
        " LEFT JOIN known_node ON known_node.node = node.id AND known_node.person = ?"
        f" WHERE {where}",
        (person, *values),
    ).fetchone()
    if row is None:
        return None
    id, page, section, para, title, text, role, knows = row
    return Node(text, title, Place(page, section, para), role, known=bool(knows), id=id, kept=text)


def _put_beside(
    store: Store, map: "Joined", person: str, search: Search, rows: Sequence[tuple]
) -> None:
    """Read what the person wrote into a search, with the passages beside it as nodes.

    A reasoning names a passage by its number, and one from an earlier version by its place. A
    passage from the time when they were not kept is taken from the map, and when it is not there
    any more, the piece that was shown is all that is left of it.
    """
    read = [(json.loads(packed), text, at) for _, text, at, packed, _ in rows]
    pieces = [some for data, _, _ in read for some in data["beside"] + data["untouched"]]
    pieces = [(Place(**some["place"]), some) for some in pieces if some["place"]]
    numbers = {some["node"] for _, some in pieces if some.get("node") is not None}
    named = {id: _kept_node(store, person, "id = ?", (id,)) for id in numbers}
    kept: dict[Place, Node | None] = {}
    for place, some in pieces:
        if place not in kept and named.get(some.get("node")) is None:
            where = "page = ? AND section = ? AND para = ?"
            values = (place.page, place.section, place.para)
            kept[place] = _kept_node(store, person, where, values)
    missing = {
        place: None
        for place, some in pieces
        if named.get(some.get("node")) is None and not _has(kept[place], some["quote"])
    }  # asked for at once, because they can be on another computer
    found = map.passages(missing) if missing else {}

    def put(some: dict) -> int | None:
        if not some["place"]:
            return None
        place, quote = Place(**some["place"]), some["quote"]
        known = named.get(some.get("node"))
        for i, node in enumerate(search.nodes):
            if node.id == known.id if known else node.place == place and _has(node, quote):
                return i
        if known:
            node = known
        elif _has(kept[place], quote):
            node = kept[place]
        elif _has(found.get(place), quote):
            node = Node(found[place].text, some["title"], place, kind=found[place].kind)
        else:
            gone = kept[place] is not None or not map.unsure(place)
            node = Node(quote, some["title"], place, gone=gone)
        search.nodes.append(node)
        return len(search.nodes) - 1

    for data, text, at in read:
        made = Reasoning(0, text, at)
        made.beside = [Beside(some["words"], put(some), some["quote"]) for some in data["beside"]]
        made.untouched = [put(some) for some in data["untouched"]]
        search.reasonings.append(made)


def _has(some: Node | Passage | None, quote: str) -> bool:
    return some is not None and quote in some.text


def _check(map: "Joined", search: Search) -> None:
    """Mark each passage that does not stand at its place any more.

    One that has a corrected or a longer text there now takes that text, and what the search says
    of it goes with it. The store gets it with the next save.
    """
    nodes = search.nodes[1:]
    found = map.passages([node.place for node in nodes if node.place.para >= 0])
    for i, node in enumerate(nodes, 1):
        if node.place.para < 0:  # another passage took its place
            node.gone = True
            continue
        passage = found.get(node.place)
        if passage is None:
            node.gone = node.gone or not map.unsure(node.place)
            continue
        node.gone = not _likeness(node.text, passage.text)
        if node.gone:
            continue
        node.kind = passage.kind
        old, node.text = node.text, passage.text
        if old == node.text:
            continue
        for need in node.needs:
            need.words = _followed(need.words, old, node.text)
        links = [link for some in search.nodes for need in some.needs for link in need.links]
        for some in [*links, *(piece for made in search.reasonings for piece in made.beside)]:
            if some.node == i:
                some.quote = _followed(some.quote, old, node.text)


def _letters(text: str) -> str:
    """The letters and digits of a text alone, since most errors of reading are between them."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKD", text)).casefold()


def _likeness(old: str, new: str) -> float:
    """Return how much of its text a kept passage has in common with one that stands in the
    source now, and 0 when they are two passages.

    The same passage has nearly all of the kept text, with more around it perhaps, and no other
    numbers. Neighbours are often alike, such as two exercises, and to take one for the other
    would lose a text. So in doubt they are two.
    """
    if old == new:
        return 1.0
    if (table := boxes.readable(old)) != old and (part := _likeness(table, new)):
        return part
    a, b = _letters(old), _letters(new)
    if a and (a == b or old in new):
        return len(a) / len(b)
    signs, now = len("".join(old.split())), len("".join(new.split()))
    if len(a) < _SHORT or len(b) < _KEPT * len(a) or now < _KEPT * signs:
        return 0.0
    shared = end = more = 0  # `end` is that of the last run of letters in `a` that counts
    for what, start, stop, first, last in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if what == "equal" and stop - start >= _RUN:
            if start - end > _CUT:
                return 0.0
            shared, end = shared + stop - start, stop
        elif (
            what == "replace"
            and re.search(r"\d", a[start:stop])
            and re.search(r"\d", b[first:last])
        ):
            return 0.0  # another number
        elif 0 < start and stop < len(a):
            more += last - first
    # What came in between is spread over a longer text when only the same words are in it.
    if shared < _KEPT * len(a) or len(a) - end > _CUT or more > len(a) / 2:
        return 0.0
    return shared / max(len(a), len(b))


def _moved(id: int, text: str, new: Mapping[int, tuple[str, str]]) -> tuple[int, float] | None:
    """Return the passage of the same page that has this text now, or else the most of it, and
    how much that is.
    """
    first = id // PARAS * PARAS
    there = [some for some in (id, *range(first, first + PARAS)) if some in new]
    for some in there:
        if new[some][1] == text:
            return some, 1.0
    best, most = None, 0.0
    for some in there:
        if (part := _likeness(text, new[some][1])) > most:
            best, most = some, part
    return None if best is None else (best, most)


def follow(
    store: Store, old: Mapping[int, tuple[str, str]], new: Mapping[int, tuple[str, str]]
) -> None:
    """Give the kept passages the texts that the map has now, after a repair of its texts.

    `old` and `new` are what `source.wordings` said before and after it. A passage that did not
    stand in the map as it was kept stays as it is, and so does one that is not there any more. It
    is put aside when another one gets its place. What the person wrote stays too.
    """
    with store.db as db:
        rows = {
            node: (Place(*place), text)
            for node, *place, text in db.execute(
                "SELECT id, page, section, para, text FROM node WHERE para >= 0"
            )
        }
        # All moves first, because one passage often gets the place that another one leaves.
        claims: dict[int, tuple[float, int]] = {}  # the best passage for each id, by likeness
        for node, (place, text) in rows.items():
            id = place.page * PARAS + place.para
            if new.get(id) == (place.section, text):
                claim = id, 2.0  # nothing takes a place from the one that stands there already
            elif old.get(id) != (place.section, text) or (claim := _moved(id, text, new)) is None:
                continue
            at, part = claim
            claims[at] = max(claims.get(at, (0.0, 0)), (part, node))
        moves = {
            node: Place(at // PARAS, new[at][0], at % PARAS) for at, (_, node) in claims.items()
        }
        wanted = set(moves.values())
        aside = {node for node, (place, _) in rows.items() if node not in moves and place in wanted}
        changed: dict[int, tuple[Place, str]] = {}
        for node, place in moves.items():
            now = place, new[place.page * PARAS + place.para][1]
            if now != rows[node]:
                changed[node] = now
        for node in aside | changed.keys():
            db.execute("UPDATE node SET para = ? WHERE id = ?", (-node, node))
        for node, (place, text) in changed.items():
            db.execute(
                "UPDATE node SET section = ?, para = ?, text = ? WHERE id = ?",
                (place.section, place.para, text, node),
            )
            _carry(db, node, rows[node][1], text)
        at_place = {rows[node][0]: node for node in aside | changed.keys()}

        def change(row: dict) -> None:
            place = Place(**row["place"])
            if row.get("node") is None:
                node = at_place.get(place)
                if node is not None and row["quote"] in rows[node][1]:
                    row["node"] = node
            if (node := row.get("node")) is not None:
                if node not in changed:
                    return
                text, (now, wording) = rows[node][1], changed[node]
            else:
                id = place.page * PARAS + place.para
                if id not in old or old[id][0] != place.section:
                    return
                text = old[id][1]
                if (found := _moved(id, text, new)) is None:
                    return
                section, wording = new[found[0]]
                now = Place(place.page, section, found[0] % PARAS)
            row["quote"] = _followed(row["quote"], text, wording)
            row["place"] = asdict(now)

        _change_reasonings(db, change)


def way(store: Store, parent: int | None, under: int | None) -> tuple[list[str], str]:
    """Return the questions on the way down to a passage, the nearest first, and its text."""
    questions: list[str] = []
    row = store.db.execute("SELECT text FROM node WHERE id = ?", (under,)).fetchone()
    first = parent
    while parent is not None:
        found = store.db.execute(
            "SELECT question, full, parent FROM search"
            " JOIN search_words ON search_words.search = search.id WHERE id = ?",
            (parent,),
        ).fetchone()
        if found is None:
            break
        questions.append(found[1] or found[0])
        parent = found[2]
    if row is None and first is not None:
        row = store.db.execute("SELECT question FROM search WHERE id = ?", (first,)).fetchone()
    return questions, row[0] if row else ""


def thread(store: Store, parent: int | None) -> list[tuple[int, str]]:
    """Return the number and the question of each search above one, the first one first."""
    found: list[tuple[int, str]] = []
    while parent is not None:
        row = store.db.execute(
            "SELECT question, parent FROM search WHERE id = ?", (parent,)
        ).fetchone()
        if row is None:
            break
        found.insert(0, (parent, row[0]))
        parent = row[1]
    return found


def keep_computation(store: Store, person: str, search: int | None, done: Computation) -> None:
    """Keep a computation, with the search that it was made in when there is one."""
    packed = {key: some for key, some in asdict(done).items() if key != "id"}
    with store.db as db:
        done.id = db.execute(
            "INSERT INTO computation(person, search, done, at) VALUES (?, ?, ?, ?)",
            (person, search, json.dumps(packed), datetime.now(UTC).isoformat()),
        ).lastrowid


def computations(
    store: Store, person: str, search: int | None, most: int = 50
) -> list[Computation]:
    """Return the last computations of a search, or those without one, the oldest first."""
    rows = store.db.execute(
        "SELECT done, id FROM computation WHERE person = ? AND search IS ?"
        " ORDER BY id DESC LIMIT ?",
        (person, search, most),
    ).fetchall()
    kept = [json.loads(done) | {"id": id} for done, id in reversed(rows)]
    return [Computation(**{**some, "shown": Answer(**some["shown"])}) for some in kept]


def figures_of(store: Store, number: int) -> list[int]:
    """Return the numbers of the figures of a search."""
    sql = "SELECT figure FROM search_figure WHERE search = ? ORDER BY n"
    return [id for (id,) in store.db.execute(sql, (number,))]


def kept(store: Store, person: str, library: int | None = None) -> list[Kept]:
    """Return the searches of a person: the newest first, each with those asked from it below.

    With `library` only those that were asked in it.
    """
    rows = store.db.execute(
        "SELECT search.id, question, at, parent, library.name, library.id FROM search"
        " JOIN search_words ON search_words.search = search.id"
        " LEFT JOIN search_library ON search_library.search = search.id"
        " LEFT JOIN library ON library.id = search_library.library"
        " WHERE person = ? ORDER BY search.id",
        (person,),
    ).fetchall()
    rows = [row[:5] for row in rows if library in (None, row[5])]
    there = {row[0] for row in rows}
    rows = [
        (id, question, at, parent if parent in there else None, name or "")
        for id, question, at, parent, name in rows
    ]
    below: dict[int | None, list[tuple[int, str, str, str]]] = {}
    last: dict[int, int] = {}  # the newest search under each one, by its own number
    parents = {id: parent for id, _, _, parent, _ in rows}
    for id, question, at, parent, name in rows:
        below.setdefault(parent, []).append((id, question, at, name))
        above: int | None = id
        while above is not None:
            last[above] = id
            above = parents.get(above)
    found: list[Kept] = []

    def add(parent: int | None, depth: int) -> None:
        some = below.get(parent, [])
        if parent is None:
            some = sorted(some, key=lambda row: -last[row[0]])
        for id, question, at, name in some:
            found.append(Kept(id, question, at, depth, name))
            add(id, depth + 1)

    add(None, 0)
    return found


def left(store: Store, person: str, library: int | None = None) -> list[Open]:
    """Return what is left to do in the searches of a person, the newest search first.

    A phrase that several searches have is named once. Phrases of known passages are left out. All
    is read at once, because to load each search takes long when there are many.
    """
    db = store.db
    titles = {0: "the question"} | dict(db.execute("SELECT id, title FROM node"))
    known = {id for (id,) in db.execute("SELECT node FROM known_node WHERE person = ?", (person,))}
    written = {id for (id,) in db.execute("SELECT DISTINCT search FROM reasoning")}
    links: dict[int, list[tuple[int, int]]] = {}
    for need, node, page in db.execute(
        "SELECT need, node, page FROM link JOIN node ON node.id = link.node ORDER BY need, link.n"
    ):
        links.setdefault(need, []).append((node, page // PAGES))
    # By the search and the passage. In the older form a phrase has only one of the two.
    needs: dict[tuple[int | None, int | None], list[tuple[int, str, bool]]] = {}
    for id, search, node, words, looked in db.execute(
        "SELECT id, search, node, words, looked FROM need ORDER BY n, id"
    ):
        needs.setdefault((search, node), []).append((id, words, bool(looked)))
    found: list[Open] = []
    seen: set[int] = set()
    for some in sorted(kept(store, person, library), key=lambda some: -some.id):
        shared = (some.id, None) in needs
        within = libraries.of(store, some.id)
        sources = within.sources if within else ()
        todo, there, gaps, has_any = [0], {0}, [], False
        while todo:
            node = todo.pop(0)
            place = (some.id, node)
            if shared:
                place = (None, node) if node else (some.id, None)
            for id, words, looked in needs.get(place, []):
                every = links.get(id, [])
                here = [to for to, source in every if not sources or source in sources]
                has_any = has_any or (not node and bool(here))
                if not here:
                    gaps.append((id, words, looked and not every, node))
                todo += [to for to in dict.fromkeys(here) if to not in there]
                there.update(here)
        if has_any and some.id not in written:
            found.append(Open(some.id, some.question))
        for id, words, looked, node in gaps:
            if id not in seen and node not in known:
                seen.add(id)
                found.append(Open(some.id, some.question, id, words, titles[node], looked))
    return found


def know(store: Store, person: str, node: int, yes: bool) -> None:
    """Note that a person knows a passage, or take it back. Raises ValueError for another number."""
    with store.db as db:
        if yes:
            now = datetime.now(UTC).isoformat()
            db.execute("INSERT OR IGNORE INTO known_node VALUES (?, ?, ?)", (person, node, now))
        elif not db.execute(
            "DELETE FROM known_node WHERE person = ? AND node = ?", (person, node)
        ).rowcount:
            raise ValueError(f"there is nothing known with the number {node}")


def known(store: Store, person: str) -> list[tuple[int, str, str]]:
    """Return the number, the text and the time of every passage a person knows, newest first."""
    return store.db.execute(
        "SELECT node.id, node.title || ': ' || node.text, known_node.at FROM known_node"
        " JOIN node ON node.id = known_node.node WHERE known_node.person = ?"
        " ORDER BY known_node.at DESC",
        (person,),
    ).fetchall()


def place_of(store: Store, node: int) -> tuple[Place, str]:
    """Return the place and the title of a kept passage."""
    page, section, para, title = store.db.execute(
        "SELECT page, section, para, title FROM node WHERE id = ?", (node,)
    ).fetchone()
    return Place(page, section, para), title


def _packed(
    search: Search, some: Reasoning, numbers: Sequence[int], said: Callable[[int, str], str]
) -> str:
    """Write down the passages beside a reasoning, by their numbers and with the words that they
    have in the store.
    """

    def row(words: str, node: int | None, quote: str) -> dict:
        there = search.nodes[node] if node is not None else None
        return {
            "words": words,
            "title": there.title if there else "",
            "quote": said(node, quote) if there else quote,
            "place": asdict(there.place) if there else None,
            "node": numbers[node] if there else None,
        }

    beside = [row(piece.words, piece.node, piece.quote) for piece in some.beside]
    untouched = [row("", node, search.nodes[node].text) for node in some.untouched]
    return json.dumps({"beside": beside, "untouched": untouched}, ensure_ascii=False)
