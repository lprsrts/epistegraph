"""The column in which the tree is read: the texts that the person came through, the one that they
read, with a bar beside it, and in pale letters the one that its chosen words lead to.

A text stands where it is and the person moves. A step never moves a text within the column, and the
column scrolls only as far as it has to. What is long does not fill the screen: many lines are a
wheel around the chosen one, and a text that is taller than the screen leaves room for the beginning
of what its words lead to.
"""

import math
import re
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field

from rich.cells import cell_len, set_cell_size
from rich.console import Group, RenderableType
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events
from textual.message import Message
from textual.strip import Strip
from textual.timer import Timer
from textual.widget import Widget

from ..search.tree import TOP, Branch, Spot, Tree, Way
from ..sources.cuttings import Mark, Wanted
from . import looks
from .originals import _SIGN, Key, Original
from .overview import Overview
from .reader import BRIGHT, CHOSEN, WORDS, Reader

WIDE = 74  # columns of a text at most, which is as wide as most pages are printed
_PRINTS = 60  # columns that a printed passage needs to be read
_SHORT = 28  # rows of a window in which less stands around a text
_PINNED = 5  # rows at the lower edge for what the words of a tall text lead to
_FRAME = 0.028  # seconds
_PART = 0.4  # of the way that is left, in each frame

_SIGNS = {
    "question": "?",
    "passage": "¶",
    "reasoning": "✎",
    "figures": "▣",
    "figure": "▣",
    "computation": "=",
}

_ROWS = 3  # that an arrow key scrolls

_PLACE = re.compile(r", (?:p\.|line) \d+$")


def cut(text: str, room: int) -> str:
    """The beginning of a text on one line. The page or the line at the end of a title stays."""
    text = " ".join(text.split())
    if cell_len(text) <= room:
        return text
    if (place := _PLACE.search(text)) and (left := room - cell_len(place[0])) > 7:
        return f"{cut(text[: place.start()], left)}{place[0]}"
    return set_cell_size(text, max(room - 1, 0)).rstrip() + "…"


def spinner(count: int) -> str:
    return "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[count % 10]


@dataclass(slots=True)
class Block:
    """A text as it is drawn: its rows, the row of the chosen words, the lines of its branches by
    their rows, and the rows of the words that are marked in it.
    """

    rows: list[list[Segment]]
    row: int = 0
    lines: list[tuple[int, Branch]] = field(default_factory=list)
    at: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Hit:
    """Rows of the column that can be clicked."""

    first: int
    end: int
    run: Callable[[], None]


class Column(Widget):
    """`texts` is the tree, and `way` where the person is in it. `growing` are the keys of the
    branches, or the text, that work is done on. `heading` stands above the top of the tree, and
    `doing` says in the corner what goes on.

    `wants` are the pictures that the last drawing had use for, those that are seen first, and
    `ahead` those that a next step can need.
    """

    class Moved(Message):
        """The person went to another text or chose other words."""

    class Scrolled(Message):
        """The person sees another part of the text."""

    DEFAULT_CSS = "Column { height: 1fr; background: transparent; }"

    def __init__(self, tree: Tree, reader: Reader) -> None:
        super().__init__()
        self.texts, self.reader, self.way = tree, reader, Way(tree)
        self.growing: tuple[Hashable, ...] = ()
        self.waiting: list[Hashable] = []  # the branches that are looked for after it
        self.heading, self.doing = Text(), ""
        self.overview: Overview | None = None
        self.help: list[tuple[str, str]] = []
        self.wants: list[Key] = []
        self.ahead: list[Key] = []
        self.more = 0  # rows of the text that are below the edge
        self._count = 0  # for the spinner
        self._cam = self._goal = 0  # the first row of the column on the screen, now and soon
        self._sliding: Timer | None = None
        self._cache: dict[Hashable, Block] = {}
        self._as_text: set[Spot] = set()  # shown as text until the next step
        self._lost: dict[Spot, set[Hashable]] = {}  # the branches whose words the print has not
        self._rows: list[list[Segment]] = []  # of the whole column
        self._hits: list[Hit] = []
        self._pin: list[list[Segment]] = []
        self._ends: list[tuple[int, int, int]] = []  # of each text: first row, end, chosen row
        self._below: tuple[int, int] | None = None
        self._at: dict[Hashable, int] = {}  # the row of each branch of the text that is read
        self._aimed: tuple[Hashable, ...] = ()  # what the column was scrolled for
        self._lines: list[Strip] = []  # what is on the screen

    # What is drawn.

    @property
    def look(self) -> looks.Look:
        return self.reader.look

    @property
    def left(self) -> int:
        """The columns before a text."""
        return max(3, (self.size.width - WIDE - 2) // 2)

    @property
    def room(self) -> int:
        """The columns of a text."""
        return max(min(WIDE, self.size.width - self.left - 2), 16)

    @property
    def right(self) -> int:
        """The columns after a text."""
        return max(self.size.width - self.left - self.room, 0)

    @property
    def is_short(self) -> bool:
        return self.app.size.height < _SHORT

    @property
    def _top(self) -> int:
        """The rows above the column, for the question and for what grows."""
        return 2 if self.is_short else 3

    @property
    def _view(self) -> int:
        """The rows in which the column is seen."""
        return max(self.size.height - self._top - (_PINNED if self._pin else 0), 1)

    def spin(self) -> None:
        """Turn the sign of what grows."""
        self._count += 1
        if self.growing or self.doing:
            self.draw(step=False)

    def refresh_texts(self) -> None:
        """Draw again after something has changed that is not a step of the person."""
        self.way.changed()
        self._cache.clear()
        self.draw(step=False)

    def draw(self, step: bool = True) -> None:
        """Draw the column. With `step` the person did something, so it may scroll, and a print can
        take the place of a text that they read.
        """
        if not self.size.width:
            return
        if self.growing:
            self._cache.clear()
        if step:
            self._as_text.clear()
        self.wants, self.ahead = [], []
        if self.overview:
            self._lines = self._framed(self._map_rows())
            self.refresh()
            return
        if self.help:
            self._hits = []
            self._lines = self._framed(self._help_rows())
            self.refresh()
            return
        self._arrange(step)
        if step:
            self._settle()
            if self.app.animation_level == "none":
                self._cam = self._goal
            elif self._cam != self._goal and self._sliding is None:
                self._sliding = self.set_interval(_FRAME, self._slide)
        first, end, _ = self._ends[-1]
        self.more = max(0, end - (self._goal + self._view))
        self._look_ahead()
        self._frame()

    def _slide(self) -> None:
        left = self._goal - self._cam
        self._cam += (1 if left > 0 else -1) * math.ceil(abs(left) * _PART) if left else 0
        if self._cam == self._goal and self._sliding:
            self._sliding.stop()
            self._sliding = None
        self._frame()

    def _frame(self) -> None:
        """Put together the rows that are seen now."""
        rows = [*self._rows[self._cam : self._cam + self._view]]
        rows += [[]] * (self._view - len(rows))
        self._lines = self._framed(rows + self._pin)
        self.refresh()

    def _framed(self, rows: list[list[Segment]]) -> list[Strip]:
        """The rows below the line at the top, which says what is asked and what grows."""
        head: list[list[Segment]] = [[] for _ in range(self._top)]
        wide, row = self.size.width, self._top - 2
        doing = Text(
            cut(f"{spinner(self._count)} {self.doing}", wide // 2 - 2) if self.doing else ""
        )
        left = Text("")
        question = self.way.question
        if self.overview or self.help:
            pass
        elif self.way.here == TOP:
            left = self.heading
        elif question is not None and self._ends[question][0] + 1 < self._cam:
            left = Text(f"? {self.label(Branch(self.way.spots[question]))}", self.look.soft)
        used = doing.cell_len + 2 if doing else 0
        if left:
            left = left.copy()
            left.truncate(max(min(wide - self.left - used - 2, wide), 0), overflow="ellipsis")
        line = Text(" " * self.left).append_text(left)
        if doing:
            line.append(" " * max(wide - line.cell_len - doing.cell_len - 2, 1))
            line.append_text(Text(doing.plain, self.look.question))
        head[row] = self._drawn(line, wide)[0] if line.plain.strip() else []
        return [Strip(some) for some in head + rows]

    def render_line(self, y: int) -> Strip:
        style = self.rich_style
        if y >= len(self._lines):
            return Strip.blank(self.size.width, style)
        return self._lines[y].apply_style(style).adjust_cell_length(self.size.width, style)

    def on_resize(self) -> None:
        self._cache.clear()
        self.draw(step=not self._rows)

    def _drawn(self, some: RenderableType, room: int) -> list[list[Segment]]:
        options = self.app.console.options.update(width=room, height=None)
        return self.app.console.render_lines(some, options, pad=False)

    def _arrange(self, step: bool) -> None:
        """Lay out the texts of the way, and below them what the chosen words lead to."""
        self._rows, self._hits, self._ends = [], [], []
        self._pin, self._below = [], None
        spots = self.way.spots
        for n, spot in enumerate(spots):
            is_last = n == len(spots) - 1
            if spot == TOP and not is_last:  # the question says itself which one it is
                self._ends.append((0, 0, 0))
                continue
            block = self._block(spot, "at" if is_last else "up", self.way.chosen(spot), step)
            first = self._put(block)
            self._ends.append((first, first + len(block.rows), first + block.row))
            if not is_last:
                self._hits.append(Hit(first, first + len(block.rows), lambda n=n: self._back(n)))
            self._rows.append([])
        first, end, _ = self._ends[-1]
        self._at = {one.key: first + row for row, one in block.lines}
        for one in self.way.branches():
            if one.words in block.at:
                self._at.setdefault(one.key, first + block.at[one.words])
        if (branch := self.way.chosen()) is None:
            return
        if end - first > self.size.height - self._top - _PINNED:
            self._pin = self._pinned(branch)
            return
        first = len(self._rows)
        rows = self._beneath(branch, step)
        self._rows += [self._indented(row) for row in rows]
        if rows:
            self._below = first, len(self._rows)
            self._hits.append(Hit(first, len(self._rows), self._go))

    def _put(self, block: Block) -> int:
        """Add a text to the column. Return its first row."""
        first = len(self._rows)
        for row, branch in block.lines:
            self._hits.append(Hit(first + row, first + row + 1, lambda b=branch: self._take(b)))
        self._rows += block.rows
        return first

    def _indented(self, row: list[Segment], bar: bool = False) -> list[Segment]:
        if not bar:
            return [Segment(" " * self.left), *row]
        return [Segment(" " * (self.left - 2)), Segment("▌ ", self.look.question), *row]

    def _settle(self) -> None:
        """Scroll as far as it has to be, so that the text is seen and has room below it."""
        first, end, row = self._ends[-1]
        view, chosen = self._view, self.way.chosen()
        before, self._aimed = self._aimed, (self.way.here, self.size, chosen and chosen.key)
        if not self.is_tall:
            self._goal = self._settled(self._goal)
            return
        last = end + 1 - view
        is_same = self._aimed == before
        if is_same or (self._aimed[:2] == before[:2] and self._goal <= row < self._goal + view):
            self._goal = max(first, min(self._goal, last))
        else:
            self._goal = max(first, min(row - view // 2, last))

    def _settled(self, goal: int) -> int:
        """The first row for a text that fits, as near to `goal` as it can be."""
        first, end, _ = self._ends[-1]
        view = self._view
        goal = max(goal, end + (5 if self.is_short else 9) - view)
        return max(min(goal, first - 3 if end + 2 - view <= first - 3 else first), 0)

    @property
    def is_tall(self) -> bool:
        """Whether the text that is read is longer than the screen."""
        if not self._ends:  # nothing is drawn yet
            return False
        first, end, _ = self._ends[-1]
        return end - first > self._view - 2

    def _left_to(self, by: int) -> int:
        """The rows that are still to be seen above or below: of a long text its own, and else
        also those of the texts around it, as long as it stays on the screen.
        """
        first, end, _ = self._ends[-1]
        if by > 0:
            rest = end if self.is_tall else len(self._rows)
            last = rest + 1 - self._view
            return max((last if self.is_tall else min(first, last)) - self._goal, 0)
        return max(self._goal - (first if self.is_tall else self._settled(0)), 0)

    # A text.

    def _block(self, spot: Spot, mode: str, chosen: Branch | None, step: bool) -> Block:
        """A text: `mode` is "at" for the one that is read, "up" for one that led to it."""
        some = self.texts.branches(spot)
        original = self._printed(spot, mode, chosen, some, step)
        name = (spot, mode, chosen and chosen.key, original and original.id, self.room)
        if made := self._cache.get(name):
            return made
        pale, room = mode == "up", self.room
        block = Block([])
        rows: list[list[Segment]] = []
        if self.texts.title(spot):
            rows += self._head(spot, pale)
        block.row = len(rows)
        lost: list[Branch] = []  # whose words cannot be marked where they stand
        if original:
            words = self._words(some, chosen, mode)
            at = dict(zip((branch.words for branch in words), original.at, strict=False))
            block.at = {words: len(rows) + row for words, row in at.items() if row >= 0}
            if chosen and at.get(chosen.words, -1) >= 0:
                block.row += at[chosen.words]
            every = self._words(some, chosen, "at")
            if mode == "at":
                self._lost[spot] = {one.key for one in every if at.get(one.words, -1) < 0}
            lost = [one for one in some if one.key in self._lost.get(spot, ())]
            rows += self._drawn(original, room)
        elif spot != TOP:
            marks = self._marks(some, chosen, mode)
            text = self._text(spot, marks, pale, step)
            for n, row in enumerate(text):
                for seg in row:
                    if seg.style and (words := seg.style.meta.get(WORDS)):
                        block.at.setdefault(words, len(rows) + n)
            if chosen:
                block.row = block.at.get(chosen.words, block.row)
            text_of = self.texts.text(spot)
            lost = [one for one in some if one.words and one.words not in text_of]
            rows += text
        # They stay above the next text as they were, so that it does not move when it is entered.
        listed = [one for one in some if not one.words or one.above or one in lost]
        if len(some) == 1 and spot != TOP and not some[0].words and not some[0].beyond:
            if some[0].is_gap or self.texts.title(some[0].to):
                listed = []  # what it leads to stands right below, with its own first line
        if listed:
            if rows:
                rows.append([])
            self._list(block, rows, spot, listed, chosen, pale)
        if spot == TOP and not listed:
            rows = [[]]
        block.rows = [self._indented(row, bar=not pale and spot != TOP) for row in rows]
        self._cache[name] = block
        return block

    def _head(self, spot: Spot, pale: bool) -> list[list[Segment]]:
        """The source of a text, and whether the person knows it."""
        look, node = self.look, self.texts.node(spot)
        line = Text(cut(self.texts.title(spot), self.room - 4), look.soft if pale else look.text)
        if not pale:
            line.stylize("bold")
        if node and node.known:
            line.append(" ✓", look.good)
        if node and node.gone:
            line.append("  not in the source any more", look.gap)
        return self._drawn(line, self.room)

    def _text(self, spot: Spot, marks: list, pale: bool, step: bool) -> list[list[Segment]]:
        """The text itself, in letters."""
        look, room, reader = self.look, self.room, self.reader
        match spot.kind:
            case "passage":
                rows = self._drawn(reader.passage(self.texts.node(spot), room, marks, pale), room)
            case "computation":
                some = self.texts.computation(spot)
                rows = self._drawn(reader.computation(some, room, pale), room) if some else []
            case "figure":
                rows = self._figure(spot, pale, step)
            case _:
                style = {"question": look.question, "reasoning": look.own}.get(spot.kind, look.text)
                said = reader.words(self.texts.text(spot), room - 2, marks, style, pale)
                sign = _SIGNS[spot.kind]
                if spot in self.growing:
                    sign = spinner(self._count)
                rows = [
                    [Segment("  " if n else f"{sign} ", style), *row]
                    for n, row in enumerate(self._drawn(said, room - 2))
                ]
        return [self._pale(row) for row in rows] if pale else rows

    def _figure(self, spot: Spot, pale: bool, step: bool) -> list[list[Segment]]:
        figure = self.texts.figure(spot)
        # In steps, so that it is not made for each height of the window.
        most = max((self.app.size.height - 14) // 8 * 8, 8)
        wanted = figure.id, self.room, most, pale
        pieces: list[RenderableType] = []
        if original := self._get(wanted, [(figure.id, self.room, most, not pale)]):
            pieces.append(original)
        elif not figure.caption:
            pieces.append(Text("Enter opens the page of this figure.", self.look.soft))
        if figure.caption:
            pieces.append(Text(figure.caption, self.look.soft))
        return self._drawn(Group(*pieces), self.room)

    def _pale(self, row: list[Segment]) -> list[Segment]:
        """A row in pale letters, but for what is marked as bright. The colour of a picture is its
        name, so it stays.
        """
        soft = self.look.soft
        return [
            seg
            if seg.control or _SIGN in seg.text or (seg.style and BRIGHT in seg.style.meta)
            else Segment(seg.text, (seg.style or Style()) + soft)
            for seg in row
        ]

    def _words(self, some: Sequence[Branch], chosen: Branch | None, mode: str) -> list[Branch]:
        """The branches whose words are marked in a text, each words once, the chosen ones last."""
        some = [one for one in some if not one.above]
        first = chosen if chosen and chosen.words and not chosen.above else None
        if mode == "up":
            return [first] if first else []
        words = {one.words: one for one in some if one.words}
        if first:
            words.pop(first.words, None)
            words[first.words] = first
        return list(words.values())

    def _marks(
        self, some: Sequence[Branch], chosen: Branch | None, mode: str
    ) -> list[tuple[str, Style]]:
        look, marks = self.look, []
        for one in self._words(some, chosen, mode):
            # Words that lead nowhere yet have the colour of the text.
            style = look.link if not one.is_gap else look.gap if one.looked else look.text
            style += Style(underline=True)
            if chosen and one.words == chosen.words:
                style = look.came if mode == "up" else look.mark
                style += Style(underline=False, meta={CHOSEN: True, BRIGHT: True})
            marks.append((one.words, style + Style(meta={WORDS: one.words})))
        return marks

    # The print of a passage.

    def _wanted(
        self, spot: Spot, mode: str, chosen: Branch | None = None, quote: str = ""
    ) -> Wanted | None:
        """The picture of a passage: with its marks when it is read, pale with the words that led on
        above it, and pale below it, where the mark only says in which row the quote is.
        """
        node, inks = self.texts.node(spot), self.look.inks
        if not node or not node.place or node.gone or self.room < _PRINTS:
            return None
        marks: list[Mark] = []
        if mode == "down":
            marks = [(quote, inks["soft"], "", "")] if quote else []
        else:
            for one in self._words(self.texts.branches(spot), chosen, mode):
                if chosen and one.words == chosen.words:
                    on, back = ("ink", "came") if mode == "up" else ("on", "mark")
                    marks.append((one.words, inks[on], inks[back], ""))
                else:
                    ink = inks["link" if not one.is_gap else "gap" if one.looked else "soft"]
                    is_open = one.is_gap and not one.looked
                    line = f".{ink}" if is_open else ink
                    marks.append((one.words, "" if is_open else ink, "", line))
        ink = inks["ink" if mode == "at" else "soft"]
        return Wanted(node.place, self.room, "", ink, tuple(marks))

    def _get(self, wanted: Key, others: Sequence[Key | None] = ()) -> Original | None:
        """A picture, or one of the `others` that has the same size, until it is there."""
        if (originals := self.reader.originals) is None:
            return None
        self.wants.append(wanted)
        if made := originals.get(wanted):
            return made
        return next((made for some in others if some and (made := originals.get(some))), None)

    def _printed(
        self,
        spot: Spot,
        mode: str,
        chosen: Branch | None,
        some: Sequence[Branch],
        step: bool,
        quote: str = "",
    ) -> Original | None:
        """The passage as it is printed. One that is read as a text stays that until the next step,
        so that nothing moves under the eyes.
        """
        wanted = self._wanted(spot, mode, chosen, quote)
        if wanted is None:
            return None
        others: list[Wanted | None] = []
        if mode != "down":
            others = [self._wanted(spot, "at", one) for one in (chosen, *some)]
        made = self._get(wanted, others)
        if mode != "down" and self.reader.originals and (not made or spot in self._as_text):
            self._as_text.add(spot)
            return None
        return made

    def _look_ahead(self) -> None:
        """Note the pictures that the next step can need: the passage with each of its words chosen,
        and what the words around the chosen ones lead to.
        """
        here, some = self.way.here, self.way.branches()
        if self.reader.originals is None or not some:
            return
        at = self.way.at(here, some)
        near = sorted(range(len(some)), key=lambda n: abs(n - at))[:5]
        for n in near:
            one = some[n]
            wanted = [self._wanted(here, "at", one), self._wanted(here, "up", one)]
            if one.to and one.to.kind == "passage":
                wanted.append(self._wanted(one.to, "down", quote=one.quote))
                wanted.append(self._wanted(one.to, "at", self.way.chosen(one.to)))
            self.ahead += [each for each in wanted if each]

    # The lines of a text, and what stands below it.

    def label(self, branch: Branch) -> str:
        """What a line says of the text that it leads to."""
        if branch.beyond:
            asked = Spot("question", branch.search)
            looks = "looking" if asked in self.growing else "nothing found"
            more = any(one.above for one in self.texts.branches(asked))
            return f"{looks} beyond {self._stands_at(branch.beyond)}{', which rests on:' * more}"
        if branch.words:
            owner = self.texts.searches.get(branch.search)
            node = owner.nodes[branch.node] if owner else None
            return f"“{self.reader.in_line(node, branch.words)}”"
        if branch.to is None:
            return ""
        return " ".join((self.texts.title(branch.to) or self.texts.text(branch.to)).split())

    def _stands_at(self, spot: Spot, beside: Spot | None = None) -> str:
        """Where a passage stands, without its source when that is the one of `beside`."""
        title = self.texts.title(spot)
        source, _, page = title.rpartition(", ")
        same = beside is None or self.texts.title(beside).rpartition(", ")[0] == source
        return page if source and same else title

    def _about(self, branch: Branch) -> str:
        """What stands after a line."""
        if branch.unused:
            return "not used"
        if not branch.above:
            return ""
        if branch.is_gap:
            if branch.key in self.waiting:
                return "waits for its turn"
            return "not found" if branch.looked else "not looked for yet"
        return f"→ {self._stands_at(branch.to, Spot('passage', branch.search, branch.node))}"

    def sign(self, branch: Branch) -> tuple[str, Style]:
        """The sign before a line, and its colour."""
        look = self.look
        if branch.key in self.growing or branch.to in self.growing:
            return spinner(self._count), look.question
        if branch.is_gap:
            return "○", look.gap if branch.looked else look.soft
        kind = branch.to.kind
        if kind == "passage":
            return ("✓", look.good) if self.texts.is_known(branch.to) else ("¶", look.link)
        styles = {"question": look.question, "reasoning": look.own, "computation": look.good}
        return _SIGNS[kind], styles.get(kind, look.soft)

    def _list(
        self,
        block: Block,
        rows: list[list[Segment]],
        spot: Spot,
        listed: list[Branch],
        chosen: Branch | None,
        pale: bool,
    ) -> None:
        """Add the lines of the branches. Many of them are a wheel around the chosen one, which
        always has the same height, so that nothing below it moves.
        """
        look, room = self.look, self.room
        half = (2 if self.is_short else 4) if spot == TOP else (1 if self.is_short else 2)
        is_wheel = len(listed) > 2 * half + 2
        keys = [one.key for one in listed]
        at = keys.index(chosen.key) if chosen and chosen.key in keys else -1
        middle = max(at, 0)
        first, end = (middle - half, middle + half + 1) if is_wheel else (0, len(listed))
        for n in range(first, end):
            if not 0 <= n < len(listed):
                rows.append([])
                continue
            one, is_chosen = listed[n], n == at
            sign, style = self.sign(one)
            text = look.own if one.to and one.to.kind == "reasoning" else look.text
            if pale or (is_wheel and n != middle):
                style = text = look.soft
            if is_wheel and abs(n - middle) == half and n != middle:
                style = text = look.line
            line = Text(f"{sign} ", style)
            about = self._about(one)
            about = f"  {cut(about, room // 2)}" if about else ""
            count = f"  {n + 1} / {len(listed)}" if is_wheel and is_chosen and not pale else ""
            label = cut(self.label(one), room - 2 - len(about) - max(len(count), 10 * is_wheel))
            line.append(label, (look.came if pale else look.mark) if is_chosen else text)
            line.append(about, look.soft)
            if count:
                line.append(" " * (room - line.cell_len - len(count)))
                line.append(count, look.soft)
            if is_chosen:
                block.row = len(rows)
            block.lines.append((len(rows), one))
            rows.append(self._drawn(line, room)[0])

    def _said_of(self, branch: Branch) -> Text | None:
        """What stands below words that lead to no other text, or back up to one."""
        look = self.look
        if branch.is_gap:
            if branch.key in self.growing:
                return Text(f"{spinner(self._count)} looking", look.question)
            if branch.beyond or branch.above:
                return None  # its line says it
            if branch.key in self.waiting:
                return Text("○ waits for its turn", look.question)
            if branch.looked:
                return Text("○ not in your sources", look.gap)
            return Text("○ not looked for yet", look.soft)
        if self.way.position(branch.to) is not None:
            return Text(cut(f"↑ {self.label(Branch(branch.to))}", self.room), look.soft)
        return None

    def _beneath(self, branch: Branch, step: bool) -> list[list[Segment]]:
        """In pale letters what the chosen words lead to. What its line says already is left out."""
        if said := self._said_of(branch):
            return self._drawn(said, self.room)
        if branch.is_gap:
            return []
        spot = branch.to
        if spot.kind in ("question", "reasoning", "figures") and not branch.words:
            if cell_len(self.label(branch)) <= self.room - 12:
                return []
        original = None
        if spot.kind == "passage":
            original = self._printed(spot, "down", None, (), step, branch.quote)
        name = (spot, "down", branch.quote, original and original.id, self.room)
        if made := self._cache.get(name):
            return made.rows
        rows = self._head(spot, True) if self.texts.title(spot) else []
        if original:
            rows += self._drawn(original, self.room)
        else:
            # The quote looks like the rest: what is pale is not read yet, and that is all it says.
            found = Style(meta={CHOSEN: True})
            rows += self._text(spot, [(branch.quote, found)], True, step)
        self._cache[name] = Block(rows)
        return rows

    def _pinned(self, branch: Branch) -> list[list[Segment]]:
        """The beginning of what the words lead to, at the lower edge of a text that is too tall."""
        look, room = self.look, self.room
        rows = [self._drawn(Text("╌" * room, look.line), room)[0]]
        if said := self._said_of(branch):
            rows += self._drawn(said, room)
        elif not branch.is_gap:
            head = Text()
            if branch.words:
                head.append(f"{cut(self.label(branch), room // 2)}  ", look.question)
            head.append(cut(self.texts.title(branch.to), max(room - head.cell_len, 0)), look.soft)
            below = self._beneath(branch, False)[1 if self.texts.title(branch.to) else 0 :]
            at = next(
                (
                    n
                    for n, row in enumerate(below)
                    if any(seg.style and CHOSEN in seg.style.meta for seg in row)
                ),
                0,
            )
            if branch.to.kind == "passage":
                original = self._printed(branch.to, "down", None, (), False, branch.quote)
                at = max(original.at[0], 0) if original and original.at else at
            rows += self._drawn(head, room) + below[at : at + _PINNED - 2]
        rows = rows[:_PINNED] + [[]] * (_PINNED - len(rows))
        return [self._indented(row) for row in rows]

    # The whole tree, and the keys.

    def _map_rows(self) -> list[list[Segment]]:
        look, wide = self.look, self.size.width
        rows, self._hits = [], []
        half = min(8, max((self.size.height - self._top - 2) // 2, 1))
        some = self.overview.seen(half)
        if not self.overview.rows():
            return self._drawn(Text("  Nothing fits.", look.soft), wide)
        for y, row in enumerate(some):
            if row is None:
                rows.append([])
                continue
            is_chosen, is_far = y == half, abs(y - half) > half - 2
            indent = min(row.depth, 12) * 2 + 2
            sign, style = self.sign(row.branch) if row.branch else ("·", look.soft)
            about = "+" if row.is_folded else row.about
            line = Text(" " * indent + f"{sign} ", look.line if is_far else style)
            label = f"“{row.branch.words}”" if row.branch and row.branch.words else None
            if label is None:
                label = self.label(row.branch) if row.branch else "Everything you asked"
            kind = row.branch.to.kind if row.branch and row.branch.to else ""
            text = {"reasoning": look.own, "question": look.text + Style(bold=True)}.get(
                kind, look.text
            )
            label = cut(label, max(wide - indent - 6 - cell_len(about), 8))
            line.append(label, look.line if is_far else look.mark if is_chosen else text)
            line.append(f"  {about}", look.line if is_far else look.soft)
            rows.append(self._drawn(line, wide)[0])
            self._hits.append(Hit(y, y + 1, lambda by=y - half: self._turn(by)))
        return rows

    def _turn(self, by: int) -> None:
        if by:
            self.overview.step(by)
            self.draw()
        else:
            self.leave_overview(self.overview.chosen)

    def _help_rows(self) -> list[list[Segment]]:
        rows = []
        for key, does in self.help:
            line = Text(" " * self.left).append(f"{key:<11}", self.look.question)
            rows += self._drawn(line.append(does, self.look.text), self.size.width)
        return rows

    def open_overview(self) -> None:
        self.overview = Overview(self.texts, self.way)
        self.draw()

    def leave_overview(self, row: object = None) -> None:
        """Go back to the text, or to the one of a line."""
        self.overview = None
        if row is not None:
            self.way.go([*row.spots])
            if row.branch and row.branch.is_gap:
                self.way.choose(self.way.here, row.branch)
        self._moved()

    def marks(self) -> tuple:
        """Where the person is, in a form that outlasts `Tree.renew`."""
        return self.way.marks(), self.overview.marks() if self.overview else None

    def follow(self, marks: tuple) -> None:
        """Stay there after `Tree.renew`."""
        way, overview = marks
        self.way.follow(way)
        if self.overview and overview:
            self.overview.follow(overview)
        self._cache.clear()
        self._lost.clear()
        self._moved()

    # What the person does.

    def _moved(self) -> None:
        self.draw()
        self.post_message(self.Moved())

    def _go(self) -> None:
        self.app.steer("right")

    def _take(self, branch: Branch) -> None:
        """A click on a line: it chooses it, and the second one goes there."""
        chosen = self.way.chosen()
        if chosen and chosen.key == branch.key:
            self._go()
        else:
            self.way.pick(branch)
            self._moved()

    def _back(self, to: int) -> None:
        self.way.back(to)
        self._moved()

    def step(self, by: int) -> None:
        """Choose the next words, or the ones before. When they are not on the screen, scroll
        towards them, so that no line of a long text is passed over.
        """
        some, left = self.way.branches(), self._left_to(by)
        n = self.way.at(self.way.here, some) + by
        row = self._at.get(some[n].key) if 0 <= n < len(some) else None
        is_there = 0 <= n < len(some)
        if is_there and row is not None:
            is_there = row < self._goal + self._view if by > 0 else row >= self._goal
        if left and not is_there:
            self.scroll_rows(by * min(left, _ROWS))
        else:
            self.way.step(by)
            self._moved()

    def turn_page(self, by: int) -> None:
        """Scroll by nearly the whole screen in a long text, and a little in another one."""
        left = self._left_to(by)
        self.scroll_rows(by * (min(left, self._page) if self.is_tall else 6))

    @property
    def _page(self) -> int:
        return max(self._view - 3, 3)  # the last lines stay, to go on from

    def back(self) -> None:
        self.way.back()
        self._moved()

    def home(self) -> None:
        if (question := self.way.question) is not None:
            self.way.back(question)
        self._moved()

    def top(self) -> None:
        self.way.back(0)
        self._moved()

    def enter(self) -> None:
        """Go to the text that the chosen words lead to."""
        self.way.enter(self.way.chosen())
        self._moved()

    def go(self, spots: list[Spot]) -> None:
        self.way.go(spots)
        self._moved()

    def read_on(self) -> bool:
        """Show the rest of the text, or else go to the next one. False when all is read."""
        if self.more:
            self.scroll_rows(min(self.more + 1, self._page))
            return True
        found = self.way.read_on()
        self._moved()
        return found

    def scroll_rows(self, by: int) -> None:
        """Scroll by itself, so that the person sees more of a text."""
        last = max(self._ends[-1][1] - (self._view if self._pin else 3), 0)
        self._goal = min(max(self._goal + by, 0), last)
        self.draw(step=False)
        if self.app.animation_level == "none":
            self._cam = self._goal
            self._frame()
        elif self._sliding is None:
            self._sliding = self.set_interval(_FRAME, self._slide)
        self.post_message(self.Scrolled())

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._wheel(3)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._wheel(-3)

    def _wheel(self, by: int) -> None:
        if self.overview:
            self.overview.step(1 if by > 0 else -1)
            self.draw()
        elif not self.help:
            self.scroll_rows(by)

    def on_click(self, event: events.Click) -> None:
        y = event.y - self._top
        if y < 0 or self.help:
            question = self.way.question
            if not self.help and question is not None:
                self._back(question)
            return
        if not self.overview:
            if y >= self._view:
                self._go()
                return
            y += self._cam
        if hit := next((some for some in self._hits if some.first <= y < some.end), None):
            hit.run()

    def fresh(self) -> None:
        """Draw as if nothing was shown before, with other colours or another size."""
        self._cache.clear()
        self._as_text.clear()
        self.draw(step=False)
