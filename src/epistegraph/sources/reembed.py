"""Change the model that finds passages. Vectors of two models cannot be compared."""

import json
import os
import shutil
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing

import numpy
from numpy.typing import NDArray

from .. import config
from ..models import embed
from . import figures, source
from .map import Map

_SOME = 32  # passages that are embedded to compare two models
_SAME = 0.97  # the cosine from which two vectors are of one model, in another precision or build
_LONGEST = 1500  # characters, so that no server refuses the passages that are compared

type Embed = Callable[[list[str]], NDArray[numpy.float32]]


def compare(settings: config.Settings, make: Embed) -> tuple[bool, int, float]:
    """Embed some passages of the library with a server.

    Return whether it has the model of the library, how many passages there are, and about how many
    seconds all of them would take.
    """
    with Map(settings.map) as map:
        step = max(1, map.rows // (4 * _SOME))
        rows = numpy.arange(map.rows)[::step]
        texts = dict(source.texts(map.db, map.ids[rows]))
        some = [int(row) for row in rows if 200 < len(texts[int(map.ids[row])]) < _LONGEST][:_SOME]
        some = some or [int(row) for row in rows[:_SOME]]
        chosen = [texts[int(map.ids[row])][:_LONGEST] for row in some]
        make(chosen[:1])  # so that the loading of the model is not measured
        began = time.monotonic()
        found = make(chosen)
        spent = time.monotonic() - began
        old = numpy.asarray(map.vectors[some])
        same = found.shape == old.shape and float((found * old).sum(axis=1).min()) > _SAME
        return same, map.rows, spent / len(chosen) * map.rows


def name_of(settings: config.Settings) -> str:
    """The name under which the vectors of the library were made."""
    return json.loads(settings.map.with_suffix(".par.json").read_text(encoding="utf-8"))["model"]


def rename(settings: config.Settings, name: str) -> None:
    """Write down another name for the model of the library, when it is the same model."""
    file = settings.map.with_suffix(".par.json")
    if file.with_name(file.name + ".part").exists():
        raise RuntimeError("the library is not complete, run `epistegraph build` first")
    new = file.with_name(file.name + ".new")
    new.write_text(
        json.dumps(json.loads(file.read_text(encoding="utf-8")) | {"model": name}, indent=2),
        encoding="utf-8",
    )
    os.replace(new, file)


def anew(
    settings: config.Settings, make: Embed, name: str, report: Callable[[int, int], None]
) -> None:
    """Embed the whole library and its figures with another model.

    The old vectors are used until all the new ones are there. A stopped call goes on where it was,
    as long as the library is the same. Raises RuntimeError when the library changed meanwhile.
    """
    folder = settings.home / "embedding"
    copy, about = folder / settings.map.name, folder / "about.json"
    now = [name, settings.map.stat().st_mtime_ns]
    if not about.is_file() or json.loads(about.read_text(encoding="utf-8")) != now:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir()
        with (
            closing(sqlite3.connect(f"{settings.map.resolve().as_uri()}?mode=ro", uri=True)) as old,
            closing(sqlite3.connect(copy)) as new,
        ):
            old.backup(new)
        about.write_text(json.dumps(now), encoding="utf-8")
    source.vectors(copy, make, model=name, report=report)
    pictures = figures.embed_anew(settings.figures, make)
    if settings.map.stat().st_mtime_ns != now[1]:
        raise RuntimeError("the library changed meanwhile, so the work has to start anew")
    target = settings.map.resolve()
    # Copied first and then put in place at once, so that a stop leaves one of the two sets whole.
    moves = []
    for ending in ("f32", "ids", "json"):
        file = target.with_suffix(f".par.{ending}")
        new_file = file.with_name(file.name + ".new")
        shutil.copyfile(copy.with_suffix(f".par.{ending}"), new_file)
        moves.append((new_file, file))
    for new_file, file in moves:
        os.replace(new_file, file)
    figures.put_vectors(settings.figures, pictures)
    shutil.rmtree(folder)


def embedder(server: Callable[[], object]) -> Embed:
    """The function that embeds texts with a `jobs.Server`."""

    def make(texts: list[str]) -> NDArray[numpy.float32]:
        some = server()
        return embed.many(texts, url=some.url, model=some.model, key=some.key)

    return make
