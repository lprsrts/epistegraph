"""Sets the texts of the tree for the screen: with their formulas, their tables, their code, and the
words that lead on. A passage of a PDF file is shown as it is printed when there is a picture of it,
see `originals.py`, and by this module until then.
"""

import re
from collections.abc import Sequence
from functools import partial

from rich.console import Group, RenderableType
from rich.style import Style
from rich.table import Table
from rich.text import Text

from .. import config
from ..search.backward import Node
from ..search.compute import Computation
from ..sources import far, source
from ..sources.link import source_of
from . import looks, markdown, tables, typeset
from .originals import Formula, Originals

WORDS = "words"  # in the meta of a style: the words of a text that lead on
CHOSEN = "chosen"  # in the meta of a style: the words that are chosen
BRIGHT = "bright"  # what keeps its colour in a pale text

type Marks = Sequence[tuple[str, Style]]
"""Pieces of a text, each with its style."""


class Reader:
    """`formulas` are those of the texts that were set, so that they can be typeset, and `unknown`
    the sources of which only the other computer can say whether they are Markdown.
    """

    def __init__(self, settings: config.Settings, look: looks.Look) -> None:
        self.settings, self.look = settings, look
        self.originals: Originals | None = None  # when the terminal can show pictures
        self.formulas: set[Formula] = set()
        self.kinds: dict[int, str] = {}  # what the sources with lines are, by their numbers
        self.unknown: set[int] = set()

    def passage(self, node: Node, room: int, marks: Marks, pale: bool = False) -> RenderableType:
        """The text of a passage with its marks, at most `room` columns wide."""
        blocks, pieces = self._blocks(node), []
        found = [
            (at, at + len(words), style)
            for words, style in marks
            if words and (at := node.text.find(words)) >= 0
        ]
        for block in blocks:
            spans = [(*block.span(first, last), style) for first, last, style in found]
            shown = self._block(block, spans, max(room - len(block.first), 1), pale)
            if block.first:
                shown = markdown.Hanging(shown, block.first, block.rest, self.look.soft)
            pieces += [Text(), shown] if pieces and block.gap else [shown]
        return pieces[0] if len(pieces) == 1 else Group(*pieces)

    def words(self, text: str, room: int, marks: Marks, style: Style, pale: bool) -> RenderableType:
        """What the person wrote or asked, or a caption, with its marks."""
        said = Text(text, style)
        for words, mark in marks:
            if words and (at := text.find(words)) >= 0:
                said.stylize(mark, at, at + len(words))
        return self._typeset(said, room, pale)

    def in_line(self, node: Node | None, words: str) -> str:
        """A piece of a passage for a place with only one line."""
        start = node.text.find(words) if node and words else -1
        if start < 0:
            return " ".join(words.split())
        pieces = []
        for block in self._blocks(node):
            first, last = block.span(start, start + len(words))
            pieces.append(tables.said(block.words.plain, first, last))
        return " ".join(filter(None, pieces)) or words

    def computation(self, some: Computation, room: int, pale: bool) -> RenderableType:
        """What was computed: as it was typed, what SymPy was asked, and what it gave."""
        look, shown = self.look, some.shown
        table = Table.grid(padding=(0, 2, 0, 0))

        def formula(latex: str, drawn: str) -> RenderableType:
            if latex and self.originals:
                wanted = Formula(latex, room - 11, ink=self._ink(pale))
                self.formulas.add(wanted)
                if made := self.originals.get(wanted):
                    return made
            return Text(drawn, no_wrap=True)

        if some.typed:
            table.add_row(Text("You wrote", look.soft), Text(some.typed, look.own))
            table.add_row()
        table.add_row(
            Text("Asked" if some.done else "Is it this?", look.soft),
            Group(formula(shown.asked_latex, shown.asked), Text(some.line, look.soft)),
        )
        if some.done:
            given: list[RenderableType] = []
            if shown.result and not (shown.number and shown.note):
                given.append(formula(shown.latex, shown.result))
            if shown.number:
                given.append(Text(f"≈ {shown.number}"))
            if shown.note:
                given.append(Text(shown.note, look.gap))
            given += [Text(check, look.soft) for check in shown.checks]
            table.add_row()
            table.add_row(Text("Result", look.soft), Group(*given))
        return table

    def ask_kinds(self, there: far.Far) -> bool:
        """Ask the other computer once what its sources are. Return whether one is Markdown."""
        try:
            cards = there.cards()
        except (far.Away, OSError):
            return False  # it is asked again with the next step on the screen
        asked, self.unknown = self.unknown, set()
        self.kinds |= {number: cards[number][0].kind if number in cards else "" for number in asked}
        return any(self.kinds[number] == "markdown" for number in asked)

    def _ink(self, pale: bool) -> str:
        return self.look.inks["soft" if pale else "ink"]

    def _is_markdown(self, node: Node) -> bool:
        """Whether a passage is from a Markdown file. Only a source with lines can be one."""
        if not node.place or not re.search(r", line \d+$", node.title):
            return False
        number = node.place.page // source.PAGES
        if number not in self.kinds:
            if far.is_far(number):
                self.unknown.add(number)
                return False
            try:
                self.kinds[number] = source_of(node.place, self.settings.sources)[1].kind
            except (OSError, ValueError):
                self.kinds[number] = ""
        return self.kinds[number] == "markdown"

    def _blocks(self, node: Node) -> tuple[markdown.Block, ...]:
        if not self._is_markdown(node):
            return markdown.as_typed(node.text)
        look = self.look
        return markdown.read(node.text, look.link, look.link, node.kind == "code")

    def _block(
        self,
        block: markdown.Block,
        marks: Sequence[tuple[int, int, Style]],
        room: int,
        pale: bool,
    ) -> RenderableType:
        """A paragraph with its marks, each from one sign to another."""
        words, at = block.words.copy(), 0
        for first, last, style in marks:
            words.stylize(style, first, last)
        pieces: list[RenderableType] = []

        def put(some: Text) -> None:
            if some.plain.strip():
                pieces.extend([Text()] * bool(pieces))
                pieces.append(some if block.is_code else self._typeset(some, room, pale))

        for table in tables.find(words.plain) if not block.is_code else ():
            before = words[at : max(table.start, at)]
            before.rstrip()
            put(before)
            pieces.extend([Text()] * bool(pieces))
            cell = partial(self._typeset, room=room, pale=pale)
            pieces.append(tables.drawn(words, table, room, self.look.line, cell))
            at = table.end
            at += len(words.plain[at:]) - len(words.plain[at:].lstrip("\n"))
        put(words[at:])
        return pieces[0] if len(pieces) == 1 else Group(*pieces)

    def _typeset(self, words: Text, room: int, pale: bool) -> RenderableType:
        """The words with their formulas in LaTeX typeset: in the line when they are low enough, and
        else on lines of their own. One that has no picture stays as it is written.
        """
        if not self.originals:
            return words
        pieces: list[RenderableType] = []
        line, at = words.blank_copy(), 0
        spans = words.spans
        typed = [span for span in spans if _is_as_typed(span.style)]
        for first, last, latex, inside in typeset.formulas(words.plain):
            if any(span.start <= first < span.end for span in typed):
                continue
            formula = Formula(latex, room, inside, self._ink(pale))
            self.formulas.add(formula)
            if not (original := self.originals.get(formula)):
                continue
            line.append_text(words[at:first])
            at = last
            if original.inside:
                signs = original.in_line()
                if any(_is_chosen(span.style) and span.start <= first < span.end for span in spans):
                    # Its colour names the picture, so only what lies behind it can show it.
                    back = Style(bgcolor=self.look.inks["came"], meta={CHOSEN: True, BRIGHT: True})
                    signs.stylize(back)
                line.append_text(signs)
                continue
            line.rstrip()
            pieces += [line, original] if line else [original]
            line = words.blank_copy()
            at += len(words.plain[at:]) - len(words.plain[at:].lstrip())
        if not at:
            return words
        line.append_text(words[at:])
        if not pieces:
            return line
        return Group(*pieces, line) if line else Group(*pieces)


def _is_as_typed(style: Style | str) -> bool:
    return isinstance(style, Style) and markdown.AS_TYPED in style.meta


def _is_chosen(style: Style | str) -> bool:
    return isinstance(style, Style) and CHOSEN in style.meta
