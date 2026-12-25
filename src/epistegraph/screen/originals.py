"""Shows passages of PDF files as they are printed, with their formulas, in the terminal.

A terminal shows a picture where signs stand that name it: Unicode placeholders of the graphics
protocol of kitty, https://sw.kovidgoyal.net/kitty/graphics-protocol. So a picture scrolls and is
cut off like any text. Ghostty and kitty can do this.
"""

import json
import os
import random
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rich.console import Console, ConsoleOptions, RenderResult
from rich.measure import Measurement
from rich.segment import Segment
from rich.style import Style

from .. import system
from ..sources import layout, link, readers, source
from ..sources.map import Map
from ..sources.passage import Place
from . import typeset

_LINE = 11.5  # points of a page that become one line of the terminal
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


def can_show() -> bool:
    """Say whether the terminal shows pictures where the signs stand."""
    if os.environ.get("TMUX"):
        return False
    return os.environ.get("TERM_PROGRAM") == "ghostty" or os.environ.get("TERM") in (
        "xterm-ghostty",
        "xterm-kitty",
    )


@dataclass(frozen=True, slots=True)
class Original:
    """A picture of a passage, as something that Rich can print. `id` is its number there."""

    id: int
    columns: int
    rows: int
    png: str

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        style = Style(color=f"#{self.id:06x}")
        wide = min(self.columns, options.max_width)
        for row in range(self.rows):
            signs = "".join(_SIGN + _NUMBERS[row] + _NUMBERS[column] for column in range(wide))
            yield Segment(signs, style)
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


class Originals:
    """The pictures of the passages on the screen. `python` can run `readers/crop.py`."""

    def __init__(self, map: Path, sources: Path, python: Path) -> None:
        self._map, self._sources, self._python = map, sources, python
        # A passage by its place and its room, a formula by its LaTeX.
        self._made: dict[tuple[Place, int] | str, Original | None] = {}
        self._next = random.randrange(0x100000, 0xE00000)  # not the numbers of another program
        self._ink = ""
        self._columns = 0  # for the formulas

    def get(self, some: tuple[Place, int] | str | None) -> Original | None:
        return self._made.get(some) if some else None

    def drop(self) -> str:
        """Forget all pictures. Return what makes the terminal forget them too."""
        gone = "".join(made.dropped() for made in self._made.values() if made)
        self._made = {}
        return gone

    def make(
        self,
        places: Sequence[tuple[Place, int]],
        formulas: Sequence[str],
        columns: int,
        ink: str,
        send: Callable[[str], None],
    ) -> bool:
        """Cut out the passages and typeset the formulas in LaTeX that have no picture yet, and
        return whether there are new ones.

        Each place comes with the columns that it has. `columns` is the room for a formula,
        `ink` the colour of the letters as "#rrggbb", and `send` writes to the terminal. A passage
        that has no page, or whose file is gone, gets none.
        """
        columns = min(columns, len(_NUMBERS))
        if (self._columns, self._ink) != (columns, ink):
            send(self.drop())
            self._columns, self._ink = columns, ink
        waiting: dict[int, list[tuple[Place, int]]] = {}
        for some in dict.fromkeys(places):
            if some not in self._made:
                waiting.setdefault(some[0].page // source.PAGES, []).append(some)
        new = False
        for some in waiting.values():
            cut = self._cut(some, ink)
            for place in some:
                if made := cut.get(place):
                    send(made.sent())
                    new = True
                self._made[place] = made
        if fresh := [some for some in dict.fromkeys(formulas) if some and some not in self._made]:
            cell = system.cell()
            for some in fresh:
                made = typeset.picture(some, cell, columns, ink)
                if made and made.rows <= len(_NUMBERS):
                    self._made[some] = Original(self._next, made.columns, made.rows, made.png)
                    self._next += 1
                    send(self._made[some].sent())
                    new = True
                else:
                    self._made[some] = None
        return new

    def _cut(self, places: list[tuple[Place, int]], ink: str) -> dict[tuple[Place, int], Original]:
        """Cut out passages of one source."""
        try:
            folder, card = link.source_of(places[0][0], self._sources)
            file = source.printed(folder, card)
            if not file:
                return {}
            with Map(self._map) as map:
                spans = map.spans([place for place, _ in places])
                blocks = _blocks(folder, card.read, source.is_split_now(map.db, card.id))
        except (OSError, ValueError):
            return {}
        wide, high = system.cell()
        asked, lines = [], []
        for place, columns in places:
            if place not in spans:
                continue
            columns = min(columns, len(_NUMBERS))
            if boxes := _boxes(blocks, *spans[place]):
                asked.append((place, columns))
                form = {"line": _LINE, "cell": [wide, high], "columns": columns, "ink": ink}
                page = place.page % source.PAGES
                lines.append({"page": page, "boxes": boxes, **form})
        made = zip(asked, self._run("crop.py", [str(file)], lines), strict=False)
        return {place: some for place, some in made if some}

    def _run(self, name: str, args: list[str], lines: list[dict]) -> list[Original | None]:
        """Let a program in `readers` make a picture for each line."""
        program = Path(readers.__file__).parent / name
        try:
            done = subprocess.run(
                [str(self._python), "-I", str(program), *args],
                input="\n".join(map(json.dumps, lines)),
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        made: list[Original | None] = []
        for line in done.stdout.splitlines():
            across, down, png = line.split() if line else (0, 0, "")
            fits = png and int(down) <= len(_NUMBERS)
            made.append(Original(self._next, int(across), int(down), png) if fits else None)
            self._next += 1
        return made


@lru_cache(maxsize=16)
def _blocks(folder: Path, read: str, ordered: bool) -> tuple[source.Block, ...]:
    """The blocks of a source. `read` is when it was read, so that a new reading is loaded.

    `ordered` says whether the map counts them as `layout.in_order` puts them.
    """
    blocks = source.load(folder).blocks
    return layout.in_order(blocks) if ordered else blocks


def _boxes(blocks: Sequence[source.Block], first: int, last: int) -> list[tuple]:
    """The boxes of a passage with their texts, and the formulas after it without a text.

    An equation that is drawn as shapes can be missing among the blocks, so that only its number is
    there. Then the box is the room of the equation, and the third value the box of the number.
    """
    page = [block for block in blocks if block.page == blocks[first].page]
    whole = [
        block
        for block in blocks[first : last + 1]
        if block.box and block.kind not in ("header", "footer", "picture", "index")
    ]
    for block in blocks[last + 1 :]:
        silent = block.kind == "formula" and not (block.text or block.latex)
        if not (silent and block.box and block.page == blocks[last].page):
            break
        if whole and layout.goes_back(block, whole[-1]):
            break
        whole.append(block)
    boxes: list[tuple] = []
    before: source.Block | None = None
    for block in whole:
        room = layout.room_of(block, page) if layout.is_number(block) else None
        beside = before and before.kind == block.kind == "formula"
        if room:
            boxes.append((room, "", block.box))
        elif beside and layout.share_a_line(boxes[-1][0], block.box):
            one, other = boxes[-1][0], block.box
            boxes[-1] = ((*map(min, one[:2], other[:2]), *map(max, one[2:], other[2:])), "")
        else:
            boxes.append((block.box, block.text))
        before = block
    return boxes
