"""The store: the searches, and what the person wrote and knows, in one SQLite file."""

import sqlite3
from os import PathLike
from pathlib import Path
from typing import Self

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS search(id INTEGER PRIMARY KEY AUTOINCREMENT, person TEXT, question TEXT,
                                  parent INTEGER, under INTEGER, at TEXT);
CREATE TABLE IF NOT EXISTS search_figure(search INTEGER, n INTEGER, figure INTEGER,
                                         PRIMARY KEY(search, n));
CREATE TABLE IF NOT EXISTS library(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT);
CREATE TABLE IF NOT EXISTS library_source(library INTEGER, source INTEGER,
                                          PRIMARY KEY(library, source));
CREATE TABLE IF NOT EXISTS search_library(search INTEGER PRIMARY KEY, library INTEGER);
CREATE TABLE IF NOT EXISTS search_words(search INTEGER PRIMARY KEY, full TEXT, other TEXT);
CREATE TABLE IF NOT EXISTS node(id INTEGER PRIMARY KEY AUTOINCREMENT, page INTEGER, section TEXT,
                                para INTEGER, title TEXT, text TEXT, role TEXT,
                                UNIQUE(page, section, para));
CREATE TABLE IF NOT EXISTS need(id INTEGER PRIMARY KEY AUTOINCREMENT, search INTEGER, node INTEGER,
                                n INTEGER, words TEXT, search_for TEXT, other TEXT, looked INTEGER);
CREATE TABLE IF NOT EXISTS link(need INTEGER, node INTEGER, n INTEGER, quote TEXT,
                                PRIMARY KEY(need, node));
CREATE TABLE IF NOT EXISTS refused(need INTEGER, node INTEGER, PRIMARY KEY(need, node));
CREATE TABLE IF NOT EXISTS known_node(person TEXT, node INTEGER, at TEXT,
                                      PRIMARY KEY(person, node));
CREATE TABLE IF NOT EXISTS reasoning(id INTEGER PRIMARY KEY AUTOINCREMENT, person TEXT,
                                     search INTEGER, node INTEGER, text TEXT, at TEXT,
                                     read_with TEXT);
CREATE TABLE IF NOT EXISTS computation(id INTEGER PRIMARY KEY AUTOINCREMENT, person TEXT,
                                       search INTEGER, done TEXT, at TEXT);
CREATE INDEX IF NOT EXISTS need_node ON need(node);
CREATE INDEX IF NOT EXISTS need_search ON need(search);
CREATE INDEX IF NOT EXISTS reasoning_search ON reasoning(search);
CREATE INDEX IF NOT EXISTS search_parent ON search(parent);
"""


class Store:
    """The SQLite file with what a person did: searches, libraries, reasoning and computations.

    `db` is the open connection. One file belongs to one map, because it names passages by their
    place there. `search/trail.py`, `search/removal.py` and `sources/libraries.py` read and write
    the tables. A file of an earlier version has more tables, which are left as they are.
    """

    def __init__(self, path: str | PathLike[str], map: str) -> None:
        """Open the file. Create it, and the folders above it, when it is missing.

        `map` is the name of the map (`Map.name`). The first opening writes it into the file.
        Raises ValueError when the file belongs to a map with another name.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('map', ?)", (map,))
        (owner,) = self.db.execute("SELECT value FROM meta WHERE key = 'map'").fetchone()
        if owner != map:
            self.close()
            raise ValueError(f"{path} belongs to the map {owner!r}, and the map {map!r} is open")

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
