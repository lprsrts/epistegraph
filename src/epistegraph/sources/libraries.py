"""Libraries: choices of sources with a name, so that a search can stay within them.

A source can be in several libraries. The map is one for all of them. Each search remembers the
library that it was asked in.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from ..store import Store


@dataclass(frozen=True, slots=True)
class Library:
    id: int
    name: str
    sources: tuple[int, ...]


def every(store: Store) -> list[Library]:
    """Return the libraries by name."""
    rows = store.db.execute("SELECT id, name FROM library ORDER BY name COLLATE NOCASE").fetchall()
    return [Library(id, name, _sources(store, id)) for id, name in rows]


def get(store: Store, id: int | None) -> Library | None:
    row = store.db.execute("SELECT name FROM library WHERE id = ?", (id,)).fetchone()
    return Library(id, row[0], _sources(store, id)) if row else None


def named(store: Store, name: str) -> Library:
    """Return the library with this name. Raises ValueError when there is none."""
    for some in every(store):
        if some.name.casefold() == name.strip().casefold():
            return some
    raise ValueError(f"there is no library {name!r}, `epistegraph libraries` lists them")


def put(store: Store, name: str, sources: Iterable[int]) -> Library:
    """Make a library, or give the one with this name other sources. Raises ValueError."""
    name, sources = " ".join(name.split()), sorted(set(sources))
    if not name:
        raise ValueError("a library needs a name")
    if not sources:
        raise ValueError("a library needs at least one source")
    try:
        id = named(store, name).id
    except ValueError:
        id = None
    with store.db as db:
        if id is None:
            id = db.execute("INSERT INTO library(name) VALUES (?)", (name,)).lastrowid
        db.execute("DELETE FROM library_source WHERE library = ?", (id,))
        db.executemany("INSERT INTO library_source VALUES (?, ?)", [(id, n) for n in sources])
    return get(store, id)


def rename(store: Store, id: int, name: str) -> Library:
    """Give a library another name. Raises ValueError when it is empty or taken."""
    if not (name := " ".join(name.split())):
        raise ValueError("a library needs a name")
    if any(some.name.casefold() == name.casefold() and some.id != id for some in every(store)):
        raise ValueError(f"there is a library {name} already")
    with store.db as db:
        db.execute("UPDATE library SET name = ? WHERE id = ?", (name, id))
    return get(store, id)


def drop(store: Store, id: int) -> None:
    """Remove a library. Its sources and searches stay."""
    with store.db as db:
        db.execute("DELETE FROM library WHERE id = ?", (id,))
        db.execute("DELETE FROM library_source WHERE library = ?", (id,))
        db.execute("DELETE FROM search_library WHERE library = ?", (id,))
        db.execute("DELETE FROM meta WHERE key LIKE 'library:%' AND value = ?", (str(id),))


def leave_out(store: Store, sources: Iterable[int]) -> None:
    """Take sources that are removed out of every library."""
    with store.db as db:
        db.executemany("DELETE FROM library_source WHERE source = ?", [(n,) for n in sources])


def of(store: Store, search: int) -> Library | None:
    """Return the library in which a search was asked."""
    row = store.db.execute(
        "SELECT library FROM search_library WHERE search = ?", (search,)
    ).fetchone()
    return get(store, row[0]) if row else None


def chosen(store: Store, person: str) -> Library | None:
    """Return the library that the person chose last, None for all sources."""
    row = store.db.execute(
        "SELECT value FROM meta WHERE key = ?", (f"library:{person}",)
    ).fetchone()
    return get(store, int(row[0])) if row else None


def choose(store: Store, person: str, id: int | None) -> None:
    with store.db as db:
        db.execute("DELETE FROM meta WHERE key = ?", (f"library:{person}",))
        if id is not None:
            db.execute("INSERT INTO meta VALUES (?, ?)", (f"library:{person}", str(id)))


def _sources(store: Store, id: int) -> tuple[int, ...]:
    sql = "SELECT source FROM library_source WHERE library = ? ORDER BY source"
    return tuple(source for (source,) in store.db.execute(sql, (id,)))
