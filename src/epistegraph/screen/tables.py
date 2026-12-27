"""Shows tables, which passages have as Markdown, with their columns below each other."""

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace

from rich.box import SIMPLE_HEAD
from rich.console import Console, Group, RenderableType
from rich.constrain import Constrain
from rich.measure import Measurement
from rich.style import Style
from rich.table import Table
from rich.text import Text

_ROW = re.compile(r"^[ \t]*\|.*\|[ \t]*$", re.MULTILINE)
_LINE = re.compile(r"[ \t]*\|(?:[ \t]*:?-+:?[ \t]*\|)+[ \t]*$")
_BORDER = re.compile(r"(?<!\\)\|")
_MARK = "▸"
_BETWEEN = 3  # columns of the terminal from one column of a table to the next

_RULER = Console(width=10_000, color_system=None)  # tells how wide a cell would like to be

type Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Found:
    """A table in a text: where it begins and ends, and where each cell of its rows stands.

    `title` is a first row with one long cell for the whole table. `head` names the columns.
    """

    start: int
    end: int
    title: Span | None
    head: list[Span]
    rows: list[list[Span]]


def find(text: str) -> Iterator[Found]:
    """Give the tables of a text: rows between bars, with a line of dashes below the first."""
    lines = [found.span() for found in _ROW.finditer(text)]
    n = 0
    while n + 1 < len(lines):
        first, line = lines[n], lines[n + 1]
        if first[1] + 1 != line[0] or not _LINE.match(text[slice(*line)]):
            n += 1
            continue
        last = n + 1
        while last + 1 < len(lines) and lines[last][1] + 1 == lines[last + 1][0]:
            last += 1
        head, rows = _cells(text, first), [_cells(text, row) for row in lines[n + 2 : last + 1]]
        title = None
        if len(head) > 2 and len(rows) > 1 and not any(a < b for a, b in head[1:]):
            title, head, rows = head[0], rows[0], rows[1:]
        yield Found(first[0], lines[last][1], title, head, rows)
        n = last + 1


def _cells(text: str, row: Span) -> list[Span]:
    """Where the words of each cell stand, without the spaces around them."""
    borders = [row[0] + found.start() for found in _BORDER.finditer(text[slice(*row)])]
    cells = []
    for left, right in zip(borders, borders[1:], strict=False):
        cell = text[left + 1 : right]
        start = left + 1 + len(cell) - len(cell.lstrip())
        cells.append((start, max(start, left + 1 + len(cell.rstrip()))))
    return cells


def drawn(
    words: Text,
    found: Found,
    room: int,
    line: Style,
    shown: Callable[[Text], RenderableType],
    only: Span | None = None,
    quotes: Sequence[Span] = (),
    mark: Style | None = None,
) -> RenderableType:
    """Return a table of the text `words`. `shown` makes of a cell what stands on the screen.

    Without the room for the longest word of each column, each row stands as a list of them. With
    `only`, a piece of the text, there are only the rows that it touches. When some of the rows are
    from the `quotes`, a sign with the style `mark` stands before them.
    """
    if only and (some := [row for row in found.rows if _touches(row, only)]):
        found = replace(found, rows=some)
    marked = [any(_touches(row, quote) for quote in quotes) for row in found.rows]
    is_marked = any(marked) and not all(marked)
    signs = [Text(_MARK if some else " ", mark or line) for some in marked]

    def cell(span: Span) -> Text:
        some = words[slice(*span)] if span[0] < span[1] else Text()
        return _joined(some, r"\|", "|")

    room -= 2 * is_marked
    many = max(map(len, (found.head, *found.rows)))
    heads = [cell(some) for some in found.head]
    heads += [Text() for _ in range(many - len(heads))]
    names, cells = map(shown, heads), [[shown(cell(some)) for some in row] for row in found.rows]
    columns = [[name, *(row[n] for row in cells if n < len(row))] for n, name in enumerate(names)]
    sizes = [[Measurement.get(_RULER, _RULER.options, some) for some in one] for one in columns]
    least = [max(size.minimum for size in some) for some in sizes]
    most = [max(size.maximum for size in some) for some in sizes]
    title = [shown(cell(found.title)), Text()] if found.title else []
    left = room - sum(least) - _BETWEEN * (many - 1)
    if left < 0:
        lines: list[RenderableType] = []
        for row, sign in zip(found.rows, signs, strict=True):
            entries: list[RenderableType] = []
            for n, some in enumerate(row):
                if some[0] < some[1]:
                    entry = cell(found.head[n]) if n < len(found.head) else Text()
                    entry.stylize("bold")
                    entry.append(": ") if entry else None
                    entries.append(shown(entry.append_text(cell(some))))
            lines += [_beside(sign, Group(*entries))] if is_marked else entries
            lines.append(Text())
        return Group(*title, *(lines[:-1] or [name for name, *_ in columns]))
    widths = _shared(left, least, most)
    table = Table(box=SIMPLE_HEAD, border_style=line, pad_edge=False, show_edge=False)
    for n, (name, *_) in enumerate(columns):
        with_sign = is_marked and not n
        name = _beside(Text(" "), name) if with_sign else name
        table.add_column(name, width=widths[n] + 2 * with_sign)
    for row, sign in zip(cells, signs, strict=True):
        if is_marked:
            row[0] = _beside(sign, row[0])
        table.add_row(*row)
    return Group(*title, Constrain(table, room + 2 * is_marked))


def _shared(left: int, least: list[int], most: list[int]) -> list[int]:
    """The widths of the columns: the least of each, and the room that is left for the narrowest.

    Rich would give a wide column room by cutting off the last one.
    """
    widths = list(least)
    while left > 0 and (short := [n for n, width in enumerate(widths) if width < most[n]]):
        widths[min(short, key=widths.__getitem__)] += 1
        left -= 1
    return widths


def _beside(sign: Text, inner: RenderableType) -> Table:
    both = Table.grid(padding=(0, 1, 0, 0))
    both.add_row(sign, inner)
    return both


def _touches(row: Sequence[Span], piece: Span) -> bool:
    return bool(row) and row[0][0] < piece[1] and piece[0] < max(row[-1][1], row[0][0] + 1)


def _joined(words: Text, old: str, new: str) -> Text:
    """The words with a sign written in another way, in the same styles."""
    if old not in words.plain:
        return words
    pieces, at = words.blank_copy(), 0
    while (there := words.plain.find(old, at)) >= 0:
        pieces.append_text(words[at:there]).append(new)
        at = there + len(old)
    return pieces.append_text(words[at:])


def said(text: str, start: int, end: int) -> str:
    """Return a piece of a text on one line, with the words of its tables without their bars."""
    pieces, at = [], start
    for found in find(text):
        if end <= found.start or found.end <= start:
            continue
        pieces.append(text[at : max(found.start, at)])
        for row in ([found.title] if found.title else [], found.head, *found.rows):
            cells = ((max(a, start), min(b, end)) for a, b in row)
            pieces += [text[a:b].replace(r"\|", "|") for a, b in cells if a < b]
        at = min(found.end, end)
    return " ".join(" ".join([*pieces, text[at:end]]).split())
