"""Takes a part out of the kept searches, with what hangs only below it, and brings it back.

Only the search that the part is in loses it. The passages themselves stay in the store, because
other searches can have them, and so does what the person knows. Numbers are never given twice, so
what was removed can come back under its own.
"""

import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from ..store import Store
from ..wording import count


@dataclass(frozen=True, slots=True)
class Part:
    """What to remove from the search with the number `search`, None for a computation without one.

    `kind` says what `id` is the number of: "question" needs none, "passage" has the phrase that
    leads to the passage `node`, "beside" and "unused" the reasoning that the `n`th passage stands
    beside, or is named in as not used, and "reasoning", "computation" and "figure" have their own.
    "figures" are all of the search.
    """

    kind: str
    search: int | None
    id: int | None = None
    node: int | None = None
    n: int = 0


@dataclass(slots=True)
class Removed:
    """What went, and all that it takes to bring it back.

    `searches` are the numbers of the searches that went, and `touched` those that lost something.
    `questions`, `reasonings` and `computations` count what went besides the part itself.
    """

    part: Part
    searches: list[int] = field(default_factory=list)
    touched: list[int] = field(default_factory=list)
    questions: int = 0
    reasonings: int = 0
    computations: int = 0
    rows: list[tuple[str, tuple]] = field(default_factory=list)  # each with its table
    before: list[tuple[str, tuple]] = field(default_factory=list)  # SQL that sets old values
    figures: list[tuple] | None = None  # all rows of the search, when some went

    @property
    def with_it(self) -> str:
        """What went besides the part, as " with 2 questions and 1 reasoning", or ""."""
        some = [
            count(n, what)
            for n, what in (
                (self.questions, "question"),
                (self.reasonings, "reasoning"),
                (self.computations, "computation"),
            )
            if n
        ]
        listed = " and ".join(filter(None, (", ".join(some[:-1]), *some[-1:])))
        return f" with {listed} below it" if some else ""


def remove(store: Store, person: str, part: Part, only_look: bool = False) -> Removed:
    """Remove a part. With `only_look` nothing changes, and it says what would go.

    Raises ValueError when the person has no such part.
    """
    db = store.db
    gone = Removed(part)
    try:
        _remove(db, person, part, gone)
    except BaseException:
        db.rollback()
        raise
    db.rollback() if only_look else db.commit()
    return gone


def restore(store: Store, gone: Removed) -> None:
    """Bring back what was removed. What was added since then stays.

    Raises ValueError when the search that it was in is not there any more.
    """
    part = gone.part
    with store.db as db:
        if part.kind != "question" and part.search is not None and not _is_there(db, part.search):
            raise ValueError("the question that it belonged to is not there any more")
        for table, values in gone.rows:
            marks = ",".join("?" * len(values))
            db.execute(f"INSERT OR IGNORE INTO {table} VALUES ({marks})", values)
        for sql, values in gone.before:
            db.execute(sql, values)
        if gone.figures is not None:
            db.execute("DELETE FROM search_figure WHERE search = ?", (part.search,))
            db.executemany("INSERT INTO search_figure VALUES (?, ?, ?)", gone.figures)


def _remove(db: sqlite3.Connection, person: str, part: Part, gone: Removed) -> None:
    number = part.search
    if part.kind == "computation":
        if not _take(db, gone, "computation", "id = ? AND person = ?", (part.id, person)):
            raise ValueError("this computation is not there any more")
        gone.touched = [number] if number is not None else []
        return
    if not _is_there(db, number, person):
        raise ValueError(f"there is no search {number}")
    if part.kind == "question":
        (parent,) = db.execute("SELECT parent FROM search WHERE id = ?", (number,)).fetchone()
        gone.touched = [parent] if parent is not None and _is_there(db, parent) else []
        _take_search(db, gone, number)
        gone.questions -= 1
        return
    gone.touched = [number]
    if part.kind in ("figure", "figures"):
        _take_figures(db, gone, part)
        return
    own = _make_own(db, number)
    firm, loose = _edges(db, number)
    core = _reached(firm)
    # A passage that is named only as not used stays with that. For others it is no reason to stay.
    before = _reached(firm + [some for some in loose if some[1] not in core])
    match part.kind:
        case "passage":
            _take_link(db, gone, own.get(part.id, part.id), part.node)
        case "beside" | "unused":
            _take_piece(db, gone, part)
        case "reasoning":
            if not _take(db, gone, "reasoning", "id = ? AND search = ?", (part.id, number)):
                raise ValueError("this reasoning is not there any more")
        case _:
            raise ValueError(f"nothing can remove a {part.kind}")
    firm, loose = _edges(db, number)
    after = _reached(firm + [some for some in loose if some[1] not in core])
    _take_lost(db, gone, number, before - after)


def _is_there(db: sqlite3.Connection, number: int | None, person: str | None = None) -> bool:
    row = db.execute("SELECT person FROM search WHERE id = ?", (number,)).fetchone()
    return row is not None and person in (None, row[0])


def _take(db: sqlite3.Connection, gone: Removed, table: str, where: str, values: Sequence) -> int:
    """Delete rows and note them. Return how many."""
    rows = db.execute(f"SELECT * FROM {table} WHERE {where}", values).fetchall()
    gone.rows += [(table, row) for row in rows]
    db.execute(f"DELETE FROM {table} WHERE {where}", values)
    return len(rows)


def _take_needs(db: sqlite3.Connection, gone: Removed, where: str, values: Sequence) -> None:
    for (need,) in db.execute(f"SELECT id FROM need WHERE {where}", values).fetchall():
        _take(db, gone, "link", "need = ?", (need,))
        _take(db, gone, "refused", "need = ?", (need,))
    _take(db, gone, "need", where, values)


def _take_search(db: sqlite3.Connection, gone: Removed, number: int) -> None:
    """Take a search with all that was asked from it, to any depth."""
    todo = [number]
    while todo:
        number = todo.pop()
        todo += [id for (id,) in db.execute("SELECT id FROM search WHERE parent = ?", (number,))]
        _take_needs(db, gone, "search = ?", (number,))
        for table in ("search_words", "search_library", "search_figure"):
            _take(db, gone, table, "search = ?", (number,))
        gone.reasonings += _take(db, gone, "reasoning", "search = ?", (number,))
        gone.computations += _take(db, gone, "computation", "search = ?", (number,))
        gone.questions += _take(db, gone, "search", "id = ?", (number,))
        gone.searches.append(number)


def _take_figures(db: sqlite3.Connection, gone: Removed, part: Part) -> None:
    sql = "SELECT * FROM search_figure WHERE search = ? ORDER BY n"
    gone.figures = db.execute(sql, (part.search,)).fetchall()
    left = [row[2] for row in gone.figures if part.kind == "figure" and row[2] != part.id]
    db.execute("DELETE FROM search_figure WHERE search = ?", (part.search,))
    # Counted anew, because a search numbers its figures from 0 when it is saved.
    db.executemany(
        "INSERT INTO search_figure VALUES (?, ?, ?)",
        [(part.search, n, figure) for n, figure in enumerate(left)],
    )


def _take_link(db: sqlite3.Connection, gone: Removed, need: int, node: int) -> None:
    """Take a passage from a phrase, which is open again when it has no other one."""
    if not _take(db, gone, "link", "need = ? AND node = ?", (need, node)):
        raise ValueError("this passage is not there any more")
    db.execute("INSERT OR IGNORE INTO refused VALUES (?, ?)", (need, node))
    gone.before.append(("DELETE FROM refused WHERE need = ? AND node = ?", (need, node)))
    if not db.execute("SELECT 1 FROM link WHERE need = ?", (need,)).fetchone():
        (looked,) = db.execute("SELECT looked FROM need WHERE id = ?", (need,)).fetchone()
        db.execute("UPDATE need SET looked = 0 WHERE id = ?", (need,))
        gone.before.append(("UPDATE need SET looked = ? WHERE id = ?", (looked, need)))


def _take_piece(db: sqlite3.Connection, gone: Removed, part: Part) -> None:
    """Take a passage away that stands beside a reasoning. What the person wrote stays whole."""
    row = db.execute(
        "SELECT read_with FROM reasoning WHERE id = ? AND search = ?", (part.id, part.search)
    ).fetchone()
    whole = json.loads(row[0]) if row else {}
    pieces = whole.get("untouched" if part.kind == "unused" else "beside", [])
    if part.n >= len(pieces):
        raise ValueError("this passage is not there any more")
    del pieces[part.n]
    _put_pieces(db, gone, part.id, row[0], whole)


def _put_pieces(
    db: sqlite3.Connection, gone: Removed, reasoning: int, old: str, whole: dict
) -> None:
    sql = "UPDATE reasoning SET read_with = ? WHERE id = ?"
    db.execute(sql, (json.dumps(whole, ensure_ascii=False), reasoning))
    gone.before.insert(0, (sql, (old, reasoning)))  # the first state is put back last


def _take_lost(db: sqlite3.Connection, gone: Removed, number: int, lost: Iterable[int]) -> None:
    """Take all that a search has of passages that nothing leads to any more."""
    lost = set(lost)
    for node in sorted(lost):
        _take_needs(db, gone, "search = ? AND node = ?", (number, node))
        gone.reasonings += _take(db, gone, "reasoning", "search = ? AND node = ?", (number, node))
        for (id,) in db.execute(
            "SELECT id FROM search WHERE parent = ? AND under = ?", (number, node)
        ).fetchall():
            _take_search(db, gone, id)
    for id, packed in db.execute(
        "SELECT id, read_with FROM reasoning WHERE search = ?", (number,)
    ).fetchall():
        whole = json.loads(packed)
        left = [some for some in whole["untouched"] if _node_of(db, some) not in lost]
        if len(left) != len(whole["untouched"]):
            _put_pieces(db, gone, id, packed, whole | {"untouched": left})


def _node_of(db: sqlite3.Connection, piece: dict) -> int | None:
    """The number of a passage beside a reasoning. Earlier versions kept only its place."""
    if piece.get("node") is not None or not piece["place"]:
        return piece.get("node")
    place = piece["place"]
    row = db.execute(
        "SELECT id FROM node WHERE page = ? AND section = ? AND para = ?",
        (place["page"], place["section"], place["para"]),
    ).fetchone()
    return row[0] if row else None


type _Edges = list[tuple[int, int]]


def _edges(db: sqlite3.Connection, number: int) -> tuple[_Edges, _Edges]:
    """What leads from each passage of a search to another, the question being 0: first the phrases
    and what stands beside a reasoning, and then what a reasoning names as not used.
    """
    firm = db.execute(
        "SELECT need.node, link.node FROM need JOIN link ON link.need = need.id"
        " WHERE need.search = ?",
        (number,),
    ).fetchall()
    loose: _Edges = []
    for node, packed in db.execute(
        "SELECT node, read_with FROM reasoning WHERE search = ?", (number,)
    ).fetchall():
        whole = json.loads(packed)
        for key, edges in (("beside", firm), ("untouched", loose)):
            there = [_node_of(db, some) for some in whole[key]]
            edges += [(node or 0, some) for some in there if some is not None]
    return firm, loose


def _reached(edges: _Edges) -> set[int]:
    leads: dict[int, list[int]] = {}
    for a, b in edges:
        leads.setdefault(a, []).append(b)
    seen, todo = {0}, [0]
    while todo:
        for there in leads.get(todo.pop(), ()):
            if there not in seen:
                seen.add(there)
                todo.append(there)
    return seen


def _make_own(db: sqlite3.Connection, number: int) -> dict[int, int]:
    """Give a search phrases of its own, when it is from the time when all searches shared them, so
    that the others keep theirs. Return the new number of each phrase by the old one.
    """
    if not db.execute("SELECT 1 FROM need WHERE search = ? AND node IS NULL", (number,)).fetchone():
        return {}
    db.execute("UPDATE need SET node = 0 WHERE search = ? AND node IS NULL", (number,))
    firm, loose = _edges(db, number)
    todo = [there for _, there in firm + loose]
    todo += [
        node
        for (node,) in db.execute(
            "SELECT node FROM reasoning WHERE search = ? AND node IS NOT NULL", (number,)
        )
    ]
    seen: set[int] = set()
    own: dict[int, int] = {}
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        for old, *rest in db.execute(
            "SELECT id, node, n, words, search_for, other, looked FROM need"
            " WHERE search IS NULL AND node = ?",
            (node,),
        ).fetchall():
            own[old] = db.execute(
                "INSERT INTO need(search, node, n, words, search_for, other, looked)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (number, *rest),
            ).lastrowid
            db.execute(
                "INSERT INTO link SELECT ?, node, n, quote FROM link WHERE need = ?",
                (own[old], old),
            )
            todo += [to for (to,) in db.execute("SELECT node FROM link WHERE need = ?", (old,))]
    return own
