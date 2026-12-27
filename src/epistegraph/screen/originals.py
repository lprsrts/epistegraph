"""Shows passages and figures of PDF files as they are printed, in the terminal.

A terminal shows a picture where signs stand that name it: Unicode placeholders of the graphics
protocol of kitty, https://sw.kovidgoyal.net/kitty/graphics-protocol. So a picture scrolls and is
cut off like any text. Ghostty and kitty can do this.
"""

import os
import random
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
from ..sources.cuttings import Wanted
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

    `id` is its number in the terminal, and `inside` says whether it can stand in a line of text.
    """

    id: int
    columns: int
    rows: int
    png: str
    inside: bool = False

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


# A figure: its number, and the most columns and rows that it may take.
type Sized = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Formula:
    """A formula of a passage in LaTeX, with the columns that it has. With `inside` it stands in a
    line of the text when it is not too tall.
    """

    latex: str
    columns: int
    inside: bool = False


# What has a picture: a passage or a quote, a figure, a formula, or a computed one by its LaTeX.
type Key = Wanted | Sized | Formula | str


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
        self._made: dict[Key, Original | None] = {}
        self._next = random.randrange(0x100000, 0xE00000)  # not the numbers of another program
        self._ink = ""
        self._columns = 0  # for the formulas

    def get(self, some: Key | None) -> Original | None:
        return self._made.get(some) if some else None

    def drop(self) -> str:
        """Forget all pictures. Return what makes the terminal forget them too."""
        gone = "".join(made.dropped() for made in self._made.values() if made)
        self._made = {}
        return gone

    def make(
        self,
        passages: Sequence[Wanted],
        figures: Sequence[Sized],
        formulas: Sequence[Formula | str],
        columns: int,
        ink: str,
        send: Callable[[str], None],
    ) -> bool:
        """Cut out the passages and the figures, and typeset the formulas in LaTeX, that have no
        picture yet. Return whether there are new ones.

        `columns` is the room for a computed formula,
        `ink` the colour of the letters as "#rrggbb", and `send` writes to the terminal. A passage
        that has no page, or whose file is gone, gets none. When the other computer does not answer,
        its pictures are asked for again the next time.
        """
        columns = min(columns, len(_NUMBERS))
        if (self._columns, self._ink) != (columns, ink):
            send(self.drop())
            self._columns, self._ink = columns, ink
        waiting: dict[int, list[Wanted]] = {}
        for some in dict.fromkeys(passages):
            if some not in self._made:
                waiting.setdefault(some.place.page // source.PAGES, []).append(some)
        new = False
        for some in waiting.values():
            try:
                cut = self._cut(some, ink)
            except far.Away:
                continue
            for passage in some:
                if made := cut.get(passage):
                    send(made.sent())
                    new = True
                self._made[passage] = made
        fresh = [some for some in dict.fromkeys(figures) if some not in self._made]
        here = [some for some in fresh if not far.is_far(some[0])]
        there = [some for some in fresh if far.is_far(some[0])]
        for left in filter(None, (here, there)):
            try:
                drawn = self._cut_figures(left, ink)
            except far.Away:
                continue
            for figure in left:
                if made := drawn.get(figure):
                    send(made.sent())
                    new = True
                self._made[figure] = made
        if signs := [some for some in dict.fromkeys(formulas) if some and some not in self._made]:
            cell = system.cell(self._cell)
            for some in signs:
                if isinstance(some, Formula):
                    room = min(some.columns, len(_NUMBERS))
                    made = typeset.picture(some.latex, cell, room, ink, some.inside)
                else:
                    made = typeset.picture(some, cell, columns, ink)
                if made and made.rows <= len(_NUMBERS):
                    self._made[some] = Original(
                        self._next, made.columns, made.rows, made.png, made.inside
                    )
                    self._next += 1
                    send(self._made[some].sent())
                    new = True
                else:
                    self._made[some] = None
        return new

    def _cut_figures(self, asked: list[Sized], ink: str) -> dict[Sized, Original]:
        cell, cut = system.cell(self._cell), {}
        if here := [some for some in asked if not far.is_far(some[0])]:
            cut |= cuttings.cut_figures(here, self._figures, self._sources, self._python, cell, ink)
        if self._far and (there := [some for some in asked if far.is_far(some[0])]):
            cut |= self._far.cut_figures(there, cell, ink)
        made = {}
        for figure, (across, down, png) in cut.items():
            made[figure] = Original(self._next, across, down, png)
            self._next += 1
        return made

    def _cut(self, asked: list[Wanted], ink: str) -> dict[Wanted, Original]:
        """Cut out passages of one source."""
        cell = system.cell(self._cell)
        fitting = {replace(some, columns=min(some.columns, len(_NUMBERS))): some for some in asked}
        if far.is_far(asked[0].place.page // source.PAGES):
            cut = self._far.cut(list(fitting), cell, ink) if self._far else {}
        else:
            cut = cuttings.cut(list(fitting), self._map, self._sources, self._python, cell, ink)
        made = {}
        for some, (across, down, png) in cut.items():
            if down <= len(_NUMBERS):
                made[fitting[some]] = Original(self._next, across, down, png)
                self._next += 1
        return made
