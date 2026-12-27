"""Keeps searches in the store, so that later ones can go on from them.

A passage is kept once. The phrases that it needs belong to a search, because another question can
need others of them, or none.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from ..sources import libraries, mend
from ..sources.passage import Passage, Place
from ..sources.source import PAGES, PARAS
from ..store import Store
from .backward import Beside, Link, Need, Node, Reasoning, Search
from .compute import Answer, Computation

if TYPE_CHECKING:
    from ..sources.far import Joined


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
    ids: list[tuple[Node | Need | Search, int]] = []  # given only when all is written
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
        shared = _is_shared(store, number)
        numbers = [0]
        for node in search.nodes[1:]:
            if node.id is None:
                place = node.place
                known = db.execute(
                    "SELECT id, text FROM node WHERE page = ? AND section = ? AND para = ?",
                    (place.page, place.section, place.para),
                ).fetchone()
                if known and known[1] != node.text and not node.gone:
                    # Its phrases stood in the old text.
                    db.execute("UPDATE node SET text = ? WHERE id = ?", (node.text, known[0]))
                    db.execute("DELETE FROM need WHERE node = ?", (known[0],))
                made = (
                    known[0]
                    if known
                    else db.execute(
                        "INSERT INTO node(page, section, para, title, text, role)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (place.page, place.section, place.para, node.title, node.text, node.role),
                    ).lastrowid
                )
                if node.role:  # it can have come without one, beside a reasoning
                    db.execute(
                        "UPDATE node SET role = ? WHERE id = ? AND role = ''", (node.role, made)
                    )
                ids.append((node, made))
                numbers.append(made)
            else:
                numbers.append(node.id)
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
                        (*owner, n) + (need.words, need.search, need.other, need.looked),
                    ).lastrowid
                    ids.append((need, id))
                else:
                    db.execute("UPDATE need SET looked = ? WHERE id = ?", (need.looked, id))
                db.executemany(
                    "INSERT OR IGNORE INTO link VALUES (?, ?, ?, ?)",
                    [(id, numbers[link.node], k, link.quote) for k, link in enumerate(need.links)],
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
                db.execute(
                    "INSERT INTO reasoning(person, search, node, text, at, read_with)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (person, number, numbers[some.node] or None)
                    + (some.text, now, _packed(search, some)),
                )
    for some, id in ids:
        some.id = id
    for some in search.reasonings:
        some.at = some.at or now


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
        "SELECT node, text, at, read_with FROM reasoning WHERE search = ? ORDER BY id", (number,)
    ).fetchall()
    _put_beside(store, map, person, search, rows)
    _check(map, search.nodes[1:])
    by_id = {node.id: i for i, node in enumerate(search.nodes) if node.id is not None}
    for further, asked, node in store.db.execute(
        "SELECT id, question, under FROM search WHERE parent = ? ORDER BY id", (number,)
    ):
        search.further.setdefault(by_id.get(node, 0), []).append((further, asked))
    for some, (node, *_) in zip(search.reasonings, rows, strict=True):
        some.node = by_id.get(node, 0)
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
    return Node(text, title, Place(page, section, para), role, known=bool(knows), id=id)


def _put_beside(
    store: Store, map: "Joined", person: str, search: Search, rows: Sequence[tuple]
) -> None:
    """Read what the person wrote into a search, with the passages beside it as nodes.

    A reasoning names a passage by its place, which is also the key of the kept passages. One from
    the time when they were not kept is taken from the map, and when it is not there any more, the
    piece that was shown is all that is left of it.
    """
    read = [(json.loads(packed), text, at) for _, text, at, packed in rows]
    pieces = [some for data, _, _ in read for some in data["beside"] + data["untouched"]]
    pieces = [(Place(**some["place"]), some) for some in pieces if some["place"]]
    kept: dict[Place, Node | None] = {}
    for place, _ in pieces:
        if place not in kept:
            where = "page = ? AND section = ? AND para = ?"
            values = (place.page, place.section, place.para)
            kept[place] = _kept_node(store, person, where, values)
    missing = {
        place: None for place, some in pieces if not _has(kept[place], some["quote"])
    }  # asked for at once, because they can be on another computer
    found = map.passages(missing) if missing else {}

    def put(some: dict) -> int | None:
        if not some["place"]:
            return None
        place, quote = Place(**some["place"]), some["quote"]
        for i, node in enumerate(search.nodes):
            if node.place == place and _has(node, quote):
                return i
        if _has(kept[place], quote):
            node = kept[place]
        elif _has(found.get(place), quote):
            node = Node(found[place].text, some["title"], place)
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


def _check(map: "Joined", nodes: Sequence[Node]) -> None:
    """Mark each passage that does not stand at its place any more.

    One that has more text there now, and still all that was kept, takes that text.
    """
    found = map.passages([node.place for node in nodes if node.place])
    for node in nodes:
        passage = found.get(node.place)
        if passage is not None or not map.unsure(node.place):
            node.gone = passage is None or node.text not in passage.text
            if not node.gone:
                node.text = passage.text


def _moved(id: int, text: str, new: Mapping[int, tuple[str, str]]) -> int | None:
    """Return the passage of the same page that has this text now, or the most of it."""
    if id in new and new[id][1] == text:
        return id
    first = id // PARAS * PARAS
    likeness = SequenceMatcher(None, b=text, autojunk=False)
    best, most = None, 0.5  # below that it is another passage
    for some in range(first, first + PARAS):
        if some in new:
            likeness.set_seq1(new[some][1])
            shared = sum(block.size for block in likeness.get_matching_blocks())
            if (part := shared / max(min(len(text), len(new[some][1])), 1)) > most and (
                shared > len(text) / 3
            ):
                best, most = some, part
    return best


def follow(
    store: Store, old: Mapping[int, tuple[str, str]], new: Mapping[int, tuple[str, str]]
) -> None:
    """Give the kept passages the texts that the map has now, after a repair of its texts.

    `old` and `new` are what `source.wordings` said before and after it. A passage that did not
    stand in the map as it was kept stays as it is. What the person wrote stays too.
    """
    with store.db as db:
        for node, page, section, para, text in db.execute(
            "SELECT id, page, section, para, text FROM node"
        ).fetchall():
            id = page * PARAS + para
            if old.get(id) != (section, text) or (at := _moved(id, text, new)) is None:
                continue
            now = new[at]
            if (at, now) == (id, (section, text)):
                continue
            taken = db.execute(
                "SELECT 1 FROM node WHERE page = ? AND section = ? AND para = ? AND id != ?",
                (page, now[0], at % PARAS, node),
            ).fetchone()
            if taken:
                continue
            db.execute(
                "UPDATE node SET section = ?, para = ?, text = ? WHERE id = ?",
                (now[0], at % PARAS, now[1], node),
            )
            for need, words in db.execute(
                "SELECT id, words FROM need WHERE node = ?", (node,)
            ).fetchall():
                changed = mend.follow(words, text, now[1])
                db.execute("UPDATE need SET words = ? WHERE id = ?", (changed, need))
            for need, quote in db.execute(
                "SELECT need, quote FROM link WHERE node = ?", (node,)
            ).fetchall():
                changed = mend.follow(quote, text, now[1])
                db.execute(
                    "UPDATE link SET quote = ? WHERE need = ? AND node = ?", (changed, need, node)
                )
        for number, packed in db.execute("SELECT id, read_with FROM reasoning").fetchall():
            whole = json.loads(packed)
            for row in whole["beside"] + whole["untouched"]:
                if not (place := row["place"]):
                    continue
                id = place["page"] * PARAS + place["para"]
                if id not in old or old[id][0] != place["section"]:
                    continue
                if (at := _moved(id, old[id][1], new)) is not None:
                    row["quote"] = mend.follow(row["quote"], old[id][1], new[at][1])
                    place["section"], place["para"] = new[at][0], at % PARAS
            db.execute(
                "UPDATE reasoning SET read_with = ? WHERE id = ?",
                (json.dumps(whole, ensure_ascii=False), number),
            )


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
    with store.db as db:
        db.execute(
            "INSERT INTO computation(person, search, done, at) VALUES (?, ?, ?, ?)",
            (person, search, json.dumps(asdict(done)), datetime.now(UTC).isoformat()),
        )


def computations(
    store: Store, person: str, search: int | None, most: int = 50
) -> list[Computation]:
    """Return the last computations of a search, or those without one, the oldest first."""
    rows = store.db.execute(
        "SELECT done FROM computation WHERE person = ? AND search IS ? ORDER BY id DESC LIMIT ?",
        (person, search, most),
    ).fetchall()
    kept = [json.loads(row[0]) for row in reversed(rows)]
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


def left(store: Store, map: "Joined", person: str, library: int | None = None) -> list[Open]:
    """Return what is left to do in the searches of a person, the newest search first.

    A phrase that several searches have is named once. Phrases of known passages are left out.
    """
    found: list[Open] = []
    seen: set[int] = set()
    for some in sorted(kept(store, person, library), key=lambda some: -some.id):
        search = load(store, map, person, some.id)
        if search.found and not search.reasonings:
            found.append(Open(some.id, some.question))
        for node, need in search.open():
            if need.id not in seen and not search.nodes[node].known:
                seen.add(need.id)
                title = search.nodes[node].title or "the question"
                found.append(Open(some.id, some.question, need.id, need.words, title, need.looked))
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


def _packed(search: Search, some: Reasoning) -> str:
    """Write down the passages beside a reasoning, by their places."""

    def row(words: str, node: int | None, quote: str) -> dict:
        there = search.nodes[node] if node is not None else None
        return {
            "words": words,
            "title": there.title if there else "",
            "quote": quote,
            "place": asdict(there.place) if there else None,
        }

    beside = [row(piece.words, piece.node, piece.quote) for piece in some.beside]
    untouched = [row("", node, search.nodes[node].text) for node in some.untouched]
    return json.dumps({"beside": beside, "untouched": untouched}, ensure_ascii=False)
