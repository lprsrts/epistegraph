"""Shows passages and figures of PDF files as they are printed, in the terminal.

A terminal shows a picture where signs stand that name it: Unicode placeholders of the graphics
protocol of kitty, https://sw.kovidgoyal.net/kitty/graphics-protocol. So a picture scrolls and is
cut off like any text. Ghostty and kitty can do this.
"""

import os
import random
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from rich.console import Console, ConsoleOptions, RenderResult
from rich.measure import Measurement
from rich.segment import Segment
from rich.style import Style
from rich.text import Text

from .. import system
from ..sources import cuttings, far, source
from ..sources.cuttings import Sized, Wanted
from . import typeset

_SIGN = "\U0010eeee"
# The n-th sign says "row n" or "column n", in the order of the protocol.
_NUMBERS = [
    chr(int(number, 16))
    for number in (
        "305 30D 30E 310 312 33D 33E 33F 346 34A 34B 34C 350 351 352 357 35B 363 364 365 366 367 "
        "368 369 36A 36B 36C 36D 36E 36F 483 484 485 486 487 592 593 594 595 597 598 599 59C 59D "
        "59E 59F 5A0 5A1 5A8 5A9 5AB 5AC 5AF 5C4 610 611 612 613 614 615 616 617 657 658 659 65A "
        "65B 65D 65E 6D6 6D7 6D8 6D9 6DA 6DB 6DC 6DF 6E0 6E1 6E2 6E4 6E7 6E8 6EB 6EC 730 732 733 "
        "735 736 73A 73D 73F 740 741 743 745 747 749 74A 7EB 7EC 7ED 7EE 7EF 7F0 7F1 7F3 816 817 "
        "818 819 81B 81C 81D 81E 81F 820 821 822 823 825 826 827 829 82A 82B 82C 82D 951 953 954 "
        "F82 F83 F86 F87 135D 135E 135F 17DD 193A 1A17 1A75 1A76 1A77 1A78 1A79 1A7A 1A7B 1A7C "
        "1B6B 1B6D 1B6E 1B6F 1B70 1B71 1B72 1B73 1CD0 1CD1 1CD2 1CDA 1CDB 1CE0"
    ).split()
]


def can_show(name: str = "") -> bool:
    """Say whether the terminal shows pictures where the signs stand. `name` is what it says."""
    if name:
        return name.casefold().startswith(("ghostty", "kitty"))
    if os.environ.get("TMUX"):
        return False
    return os.environ.get("TERM_PROGRAM") == "ghostty" or os.environ.get("TERM") in (
        "xterm-ghostty",
        "xterm-kitty",
    )


@dataclass(frozen=True, slots=True)
class Original:
    """A picture of a passage, a figure or a formula, as something that Rich can print.

    `id` is its number in the terminal, `inside` says whether it can stand in a line of text, and
    `at` has the row of each mark in it, -1 for one that is not found.
    """

    id: int
    columns: int
    rows: int
    png: str
    inside: bool = False
    at: tuple[int, ...] = ()

    @property
    def _style(self) -> Style:
        return Style(color=f"#{self.id:06x}", underline=False)

    def in_line(self) -> Text:
        """The signs of the first row, to stand among words."""
        return Text(self._signs(0, self.columns), self._style)

    def _signs(self, row: int, columns: int) -> str:
        return "".join(_SIGN + _NUMBERS[row] + _NUMBERS[column] for column in range(columns))

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        wide = min(self.columns, options.max_width)
        for row in range(self.rows):
            yield Segment(self._signs(row, wide), self._style)
            yield Segment.line()

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        return Measurement(min(self.columns, options.max_width), self.columns)

    def sent(self) -> str:
        """What gives the picture to the terminal."""
        pieces = [self.png[i : i + 4096] for i in range(0, len(self.png), 4096)]
        keys = f"a=T,U=1,f=100,q=2,i={self.id},c={self.columns},r={self.rows},"
        return "".join(
            f"\x1b_G{'' if i else keys}m={int(i + 1 < len(pieces))};{piece}\x1b\\"
            for i, piece in enumerate(pieces)
        )

    def dropped(self) -> str:
        """What makes the terminal forget it."""
        return f"\x1b_Ga=d,d=I,q=2,i={self.id}\x1b\\"


@dataclass(frozen=True, slots=True)
class Formula:
    """A formula in LaTeX, with the columns that it has and its colour. With `inside` it stands in a
    line of the text when it is not too tall.
    """

    latex: str
    columns: int
    inside: bool = False
    ink: str = "#ffffff"


# What has a picture: a passage with its marks, a figure or a formula.
type Key = Wanted | Sized | Formula

_MOST = 120  # pictures that are kept. A terminal forgets them itself when they are too many


class Originals:
    """The pictures of the passages on the screen. `python` can run `readers/crop.py`, and `there`
    is the library on another computer, which cuts out its own. `cell` is the
    size of a sign, as the terminal has said it.
    """

    def __init__(
        self,
        map: Path,
        figures: Path,
        sources: Path,
        python: Path,
        there: far.Far | None,
        cell: tuple[int, int] | None = None,
    ) -> None:
        self._map, self._sources, self._python, self._far = map, sources, python, there
        self._figures = figures
        self._cell = cell
        self._made: dict[Key, Original | None] = {}  # what was used last stands last
        self._next = random.randrange(0x100000, 0xE00000)  # not the numbers of another program
        self._stamp: object = None
        self._lock = threading.Lock()  # for `_made`, which the screen reads while pictures are made

    def get(self, some: Key) -> Original | None:
        with self._lock:
            if made := self._made.get(some):
                self._made[some] = self._made.pop(some)
            return made

    def is_tried(self, some: Key) -> bool:
        """Whether it has a picture, or cannot get one."""
        return some in self._made

    def drop(self) -> str:
        """Forget all pictures. Return what makes the terminal forget them too."""
        with self._lock:
            gone = "".join(made.dropped() for made in self._made.values() if made)
            self._made = {}
        return gone

    def make(
        self, asked: Sequence[Key], ink: str, stamp: object, send: Callable[[str], None]
    ) -> bool:
        """Cut out the passages and the figures, and typeset the formulas, that have no picture
        yet. Return whether the screen has to be drawn again.

        `ink` is the colour of the letters in a figure as "#rrggbb", and `send` writes to the
        terminal. With another `stamp` than the last time all others are forgotten, because they
        have another size or another colour. A passage that has no page, or whose file is gone, gets
        none. When the other computer does not answer, its pictures are asked for again the next
        time.
        """
        new = self._stamp not in (None, stamp)
        if self._stamp != stamp:
            send(self.drop())
            self._stamp = stamp
        fresh = [some for some in dict.fromkeys(asked) if some not in self._made]
        groups: dict[object, list[Key]] = {}
        for some in fresh:
            if isinstance(some, Wanted):
                groups.setdefault(some.place.page // source.PAGES, []).append(some)
            elif isinstance(some, Formula):
                groups.setdefault("formulas", []).append(some)
            else:
                groups.setdefault(("figures", far.is_far(some[0])), []).append(some)
        for some in groups.values():
            try:
                if isinstance(some[0], Wanted):
                    made = self._cut(some)
                elif isinstance(some[0], Formula):
                    made = self._typeset(some)
                else:
                    made = self._cut_figures(some, ink)
            except far.Away:
                continue
            for picture in made.values():
                send(picture.sent())
                new = True
            with self._lock:
                self._made |= {key: made.get(key) for key in some}
        with self._lock:
            wanted = set(asked)
            old = [
                key
                for key, picture in self._made.items()
                if picture and key not in wanted and not isinstance(key, Formula)  # which are small
            ]
            for key in old[: max(len(old) + len(wanted) - _MOST, 0)]:
                send(self._made.pop(key).dropped())
        return new

    def _typeset(self, asked: list[Formula]) -> dict[Key, Original]:
        cell, made = system.cell(self._cell), {}
        for some in asked:
            room = min(some.columns, len(_NUMBERS))
            picture = typeset.picture(some.latex, cell, room, some.ink, some.inside)
            if picture and picture.rows <= len(_NUMBERS):
                made[some] = Original(
                    self._next, picture.columns, picture.rows, picture.png, picture.inside
                )
                self._next += 1
        return made

    def _cut_figures(self, asked: list[Sized], ink: str) -> dict[Sized, Original]:
        cell, cut = system.cell(self._cell), {}
        if here := [some for some in asked if not far.is_far(some[0])]:
            cut |= cuttings.cut_figures(here, self._figures, self._sources, self._python, cell, ink)
        if self._far and (there := [some for some in asked if far.is_far(some[0])]):
            cut |= self._far.cut_figures(there, cell, ink)
        made = {}
        for figure, (across, down, png, _) in cut.items():
            made[figure] = Original(self._next, across, down, png)
            self._next += 1
        return made

    def _cut(self, asked: list[Wanted]) -> dict[Wanted, Original]:
        """Cut out passages of one source."""
        cell = system.cell(self._cell)
        fitting = {replace(some, columns=min(some.columns, len(_NUMBERS))): some for some in asked}
        if far.is_far(asked[0].place.page // source.PAGES):
            cut = self._far.cut(list(fitting), cell) if self._far else {}
        else:
            cut = cuttings.cut(list(fitting), self._map, self._sources, self._python, cell)
        made = {}
        for some, (across, down, png, at) in cut.items():
            if down <= len(_NUMBERS):
                made[fitting[some]] = Original(self._next, across, down, png, at=at)
                self._next += 1
        return made
