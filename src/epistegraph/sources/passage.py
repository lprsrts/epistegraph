"""A passage, its place in the map, and the vector that stands for its meaning."""

from dataclasses import dataclass

import numpy
from numpy.typing import NDArray

type Vector = NDArray[numpy.float32]
"""Numbers that stand for the meaning of a text. Shape (dim,), length 1."""


@dataclass(frozen=True, slots=True, order=True)
class Place:
    """Where a passage is in the map.

    `page`: the id of its page. `section`: the heading it stands under. `para`: its number on the
    page, from 1.
    """

    page: int
    section: str
    para: int


@dataclass(frozen=True, slots=True)
class Near:
    """A passage and how close it is to the question."""

    place: Place
    score: float


@dataclass(frozen=True, slots=True)
class Passage:
    """One paragraph of the author. `title` is the title of its page, or in a wiki its article.

    `kind` says what it is, as `source.PASSAGE_KINDS` names it.
    """

    place: Place
    title: str
    text: str
    kind: str = "text"
