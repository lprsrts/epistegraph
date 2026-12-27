"""Reads passages of Markdown files, so that they stand on the screen as text and not as typed.

A quote is kept as it was typed too. So each letter that is shown knows where it is in the passage.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from markdown_it import MarkdownIt
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.measure import Measurement
from rich.segment import Segment
from rich.style import Style
from rich.text import Text

from . import typeset

AS_TYPED = "as_typed"  # in the meta of a style: dollar signs there are no formula
_QUOTE = "│ "
_CODE = "▏ "
_FENCES = ("```", "~~~")


@dataclass(frozen=True, slots=True)
class Block:
    """A paragraph, an item of a list, a table or code.

    `at` has for each sign of `words` its place in the passage, -1 for one that is not from there.
    `first` stands before the first line, as a bullet does, and `rest` before the others. `gap` says
    whether an empty line is above it. A table is written with bars, as `tables.find` knows it.
    """

    words: Text
    at: Sequence[int]
    first: str = ""
    rest: str = ""
    gap: bool = False
    is_code: bool = False

    def span(self, start: int, end: int) -> tuple[int, int]:
        """Where a piece of the passage stands in the words. Both are the same when it does not."""
        inside = [n for n, at in enumerate(self.at) if start <= at < end]
        return (inside[0], inside[-1] + 1) if inside else (0, 0)


def as_typed(text: str) -> tuple[Block, ...]:
    """Return a text that is not Markdown."""
    return (Block(Text(text), range(len(text))),)


@dataclass(frozen=True, slots=True)
class Hanging:
    """Something with signs before its first line and before the others."""

    inner: RenderableType
    first: str
    rest: str
    style: Style

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        room = max(options.max_width - len(self.first), 1)
        before = self.first
        for line in console.render_lines(self.inner, options.update(width=room), pad=False):
            yield Segment(before, self.style)
            yield from line
            yield Segment.line()
            before = self.rest

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        room = max(options.max_width - len(self.first), 1)
        least, most = Measurement.get(console, options.update(width=room), self.inner)
        return Measurement(least + len(self.first), most + len(self.first))


@lru_cache(maxsize=256)
def read(text: str, code: Style, link: Style, is_code: bool = False) -> tuple[Block, ...]:
    """Return the blocks of a passage. `code` and `link` are the styles of these inside a line.

    What cannot be followed back to the passage is returned as it is typed. With `is_code` the
    passage is code. A long one is kept in pieces, so that the line that begins it can be missing.
    """
    if is_code and not text.lstrip().startswith(_FENCES):
        lines = text.rstrip().split("\n")
        if len(lines) > 1 and lines[-1].strip() in _FENCES:
            lines.pop()
        words = Text("\n".join(lines))
        return (Block(words, range(len(words)), _CODE, _CODE, is_code=True),)
    try:
        blocks = _Reader(text, code, link).blocks()
    except (_Lost, ValueError, IndexError):
        blocks = ()
    return blocks or as_typed(text)


class _Lost(Exception):
    """What was read does not stand in the text where it should."""


def _formula(state: StateInline, silent: bool) -> bool:
    """Take a formula as it is, before a backslash or a star in it can mean something."""
    if state.src[state.pos] != "$":
        return False
    if "formulas" not in state.env or state.env["formulas"][0] != state.src:
        ends = {start: end for start, end, _, _ in typeset.formulas(state.src)}
        state.env["formulas"] = state.src, ends
    end = state.env["formulas"][1].get(state.pos)
    if end is None or end > state.posMax:
        return False
    if not silent:
        state.push("formula", "", 0).content = state.src[state.pos : end]
    state.pos = end
    return True


def _parser() -> MarkdownIt:
    parser = MarkdownIt("commonmark").enable(["table", "strikethrough"])
    parser.disable("text_join")  # it would hide where a backslash was
    parser.inline.ruler.before("escape", "formula", _formula)
    parser.validateLink = lambda _: True  # the words are shown, and only the web can be opened
    return parser


_PARSER = _parser()


@dataclass(slots=True)
class _Line:
    """The words of a line while they are read."""

    words: Text = field(default_factory=Text)
    at: list[int] = field(default_factory=list)

    def add(self, shown: str, at: int | Sequence[int], style: Style | None = None) -> None:
        """Add letters. With one place they all stand there."""
        self.words.append(shown, style)
        self.at += [at] * len(shown) if isinstance(at, int) else at


class _Reader:
    def __init__(self, text: str, code: Style, link: Style) -> None:
        self._text, self._link = text, link
        self._code = code + Style(meta={AS_TYPED: True})
        self._lines = text.split("\n")
        self._starts = [0]
        for line in self._lines:
            self._starts.append(self._starts[-1] + len(line) + 1)
        self._found: list[Block] = []
        self._before: list[list[str]] = []  # for each list or quote around: first and rest

    def blocks(self) -> tuple[Block, ...]:
        tokens = _PARSER.parse(self._text)
        tight = False
        n = 0
        while n < len(tokens):
            token = tokens[n]
            match token.type:
                case "blockquote_open":
                    self._before.append([_QUOTE, _QUOTE])
                case "list_item_open":
                    mark = f"{token.info}{token.markup} " if token.info else "• "
                    self._before.append([mark, " " * len(mark)])
                case "blockquote_close" | "list_item_close":
                    self._before.pop()
                case "paragraph_open":
                    tight = token.hidden
                case "inline":
                    line = self._inline(token.content, self._places(token))
                    if tokens[n - 1].type == "heading_open":
                        line.words.stylize("bold")
                    self._put(line, not tight)
                case "fence" | "code_block":
                    self._put(self._copy(token), not (tight and self._before), is_code=True)
                case "html_block":
                    self._put(self._copy(token), True)
                case "hr":
                    self._put(
                        _Line(Text("───", self._link), [self._starts[token.map[0]]] * 3), True
                    )
                case "table_open":
                    end = next(i for i in range(n, len(tokens)) if tokens[i].type == "table_close")
                    self._put(self._table(tokens[n:end]), True)
                    n = end
            n += 1
        return tuple(self._found)

    def _put(self, line: _Line, gap: bool, is_code: bool = False) -> None:
        if not line.words.plain.strip():
            return
        first, rest = ("".join(some[n] for some in self._before) for n in (0, 1))
        for some in self._before:
            some[0] = some[1]  # the bullet stands only before the first block of an item
        if is_code:
            first, rest = first + _CODE, rest + _CODE
        self._found.append(
            Block(line.words, line.at, first, rest, gap and bool(self._found), is_code)
        )

    def _places(self, token: Token, below: int = 0) -> list[int]:
        """For each letter of what a block has, its place in the passage. The lines there can begin
        with the signs of a list or of a quote.
        """
        found: list[int] = []
        number = token.map[0] + below
        for content in token.content.split("\n"):
            if number >= len(self._lines):
                break
            begin = self._lines[number].rfind(content)
            if begin < 0:
                raise _Lost
            begin += self._starts[number]
            found += range(begin, begin + len(content) + 1)  # with the end of the line
            number += 1
        return found

    def _copy(self, token: Token) -> _Line:
        """What stands in a block as it is, such as code."""
        token.content = token.content.rstrip("\n").expandtabs(4)
        if token.content.strip() and "\t" not in self._text:
            places = self._places(token, int(token.type == "fence"))
        else:
            places = [self._starts[token.map[0]]] * len(token.content)
        line = _Line()
        line.add(token.content, places[: len(token.content)])
        return line

    def _table(self, tokens: Sequence[Token]) -> _Line:
        """A table, with bars also where they may be left out."""
        table, cells, row, at = _Line(), 0, "", 0
        for n, token in enumerate(tokens):
            if token.type == "tr_open":
                if table.at:
                    table.add("\n", -1)
                table.add("|", -1)
                row, at = self._lines[token.map[0]], 0
                start = self._starts[token.map[0]]
            elif token.type in ("th_open", "td_open"):
                content = tokens[n + 1].content
                typed = content.replace("|", "\\|")
                if (there := row.find(typed, at)) < 0:
                    raise _Lost
                at = there + len(typed)
                cell = self._inline(typed, range(start + there, start + at + 1), in_cell=True)
                table.add(" ", -1)
                table.words.append_text(cell.words)
                table.at += cell.at
                table.add(" |", -1)
                cells += token.type == "th_open"
            elif token.type == "thead_close":
                table.add("\n|" + " --- |" * cells, -1)
        return table

    def _inline(self, typed: str, places: Sequence[int], in_cell: bool = False) -> _Line:
        """Read the words of a block. Every sign that was typed is a word or says how one looks, so
        it is known at any time where the next word stands.
        """
        line, at = _Line(), 0
        styles: list[Style] = []
        links: list[bool] = []

        def add(shown: str, begin: int) -> None:
            style = Style.combine(styles) if styles else None
            if in_cell and shown == "|":
                shown = "\\|"
            line.add(shown, places[begin : begin + len(shown)], style)

        def skip(sign: str) -> None:
            nonlocal at
            if not typed.startswith(sign, at):
                raise _Lost
            at += len(sign)

        for token in _PARSER.parseInline(typed)[0].children or ():
            match token.type:
                case "text" | "formula" | "html_inline":
                    if not token.content:
                        continue
                    if not typed.startswith(token.content, at):  # spaces at an end of a line
                        at += len(typed[at:]) - len(typed[at:].lstrip(" \t"))
                    begin = at
                    skip(token.content)
                    add(token.content, begin)
                case "text_special":
                    begin = at
                    skip(token.markup)
                    add(token.content, begin)
                case "softbreak" | "hardbreak":
                    begin = typed.find("\n", at)
                    if begin < 0 or typed[at:begin].strip(" \t\\"):
                        raise _Lost
                    add(" " if token.type == "softbreak" else "\n", begin)
                    at = begin + 1
                    at += len(typed[at:]) - len(typed[at:].lstrip(" \t"))
                case "code_inline":
                    skip(token.markup)
                    end = typed.find(token.content, at)
                    if end < 0:
                        end = typed.replace("\n", " ").find(token.content, at)
                    if end < 0:
                        raise _Lost
                    styles.append(self._code)
                    add(token.content, end)
                    styles.pop()
                    at = typed.index(token.markup, end + len(token.content)) + len(token.markup)
                case "em_open" | "strong_open" | "s_open":
                    skip(token.markup)
                    styles.append(_LOOKS[token.type])
                case "em_close" | "strong_close" | "s_close":
                    skip(token.markup)
                    styles.pop()
                case "link_open":
                    skip("<" if token.markup == "autolink" else "[")
                    links.append(token.markup == "autolink")
                    address = str(token.attrGet("href") or "")
                    is_web = address.startswith(("http://", "https://"))
                    styles.append(self._link + Style(link=address) if is_web else Style())
                case "link_close":
                    styles.pop()
                    at = at + 1 if links.pop() else _after_address(typed, at)
                case "image":
                    skip("![")
                    begin = typed.find(token.content, at)
                    if begin < 0:
                        raise _Lost
                    add(token.content, begin)
                    at = _after_address(typed, begin + len(token.content))
                case _:
                    raise _Lost
        return line


_LOOKS = {
    "em_open": Style(italic=True),
    "strong_open": Style(bold=True),
    "s_open": Style(strike=True),
}


def _after_address(typed: str, at: int) -> int:
    """Return where the address of a link ends, whose words end at `at` with a bracket."""
    if typed[at : at + 1] != "]":
        raise _Lost
    at += 1
    if typed[at : at + 1] == "[":
        return typed.index("]", at) + 1
    if typed[at : at + 1] != "(":
        return at
    at, end = _spaces(typed, at + 1), len(typed)
    address = _PARSER.helpers.parseLinkDestination(typed, at, end)
    if address.ok:
        at = _spaces(typed, address.pos)
    title = _PARSER.helpers.parseLinkTitle(typed, at, end)
    if title.ok:
        at = _spaces(typed, title.pos)
    if typed[at : at + 1] != ")":
        raise _Lost
    return at + 1


def _spaces(typed: str, at: int) -> int:
    while typed[at : at + 1].isspace():
        at += 1
    return at
