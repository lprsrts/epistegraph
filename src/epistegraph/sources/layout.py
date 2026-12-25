"""Where the blocks of a PDF file stand on their page, and in which order they are read.

The reader gives the blocks in reading order, but now and then it puts some that stand further up
at the end of the page. On a page with one column their place tells where they belong. On a page
with more columns a block further up can be the next one, so the order stays.
"""

import re
from collections.abc import Iterable, Sequence
from itertools import groupby, pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .source import Block

type Box = tuple[float, float, float, float]

_NUMBER = re.compile(r"\(?[A-Z]?\d+(?:[.\-–]\d+)+[a-z]?\)?|\(\d+[a-z]?\)")
_EDGE = 0.004  # of the page: boxes that touch can overlap by this much
_ASIDE = ("header", "footer")


def is_number(block: "Block") -> bool:
    """Whether the block is only the number of an equation."""
    return block.kind == "formula" and bool(_NUMBER.fullmatch(block.text.strip()))


def is_above(one: Box, other: Box) -> bool:
    """Whether the first box ends where the second one begins, or further up."""
    return one[3] <= other[1] + _EDGE


def share_a_line(one: Box, other: Box) -> bool:
    """Whether the boxes stand beside each other."""
    high = min(one[3], other[3]) - max(one[1], other[1])
    return high >= min(one[3] - one[1], other[3] - other[1]) / 2 and not _share_a_column(one, other)


def _touch(one: Box, other: Box) -> bool:
    """Whether there is next to no room between the lines of the boxes."""
    return max(one[1], other[1]) - min(one[3], other[3]) < 0.012


def _share_a_column(one: Box, other: Box) -> bool:
    return min(one[2], other[2]) - max(one[0], other[0]) > _EDGE


def goes_back(block: "Block", before: "Block") -> bool:
    """Whether a block stands further up in the same column than the one that is read before it."""
    if block.box is None or before.box is None or block.page != before.page:
        return False
    return is_above(block.box, before.box) and _share_a_column(block.box, before.box)


def in_order(blocks: Iterable["Block"]) -> tuple["Block", ...]:
    """Return the blocks of a source with those that are out of place put where they stand."""
    found: list[Block] = []
    for _, page in groupby(blocks, key=lambda block: block.page):
        found += _page(list(page))
    return tuple(found)


def _page(blocks: list["Block"]) -> list["Block"]:
    if any(block.box is None for block in blocks):
        return blocks
    read = [block for block in blocks if block.kind not in _ASIDE]
    holders = [block for block in read if block.kind in ("table", "index", "picture")]
    lines = [
        block
        for block in read
        if not is_number(block)
        and not any(some is not block and _holds(some.box, block.box) for some in holders)
    ]
    if not any(goes_back(b, a) for a, b in pairwise(lines)) or _has_columns(lines):
        return blocks
    kept = _chain(read)
    ordered = [read[i] for i in kept]
    strays = [block for i, block in enumerate(read) if i not in set(kept)]
    for block in sorted(strays, key=lambda block: block.box[1]):
        later = (i for i, some in enumerate(ordered) if is_above(block.box, some.box))
        ordered.insert(next(later, len(ordered)), block)
    return ordered + [block for block in blocks if block.kind in _ASIDE]


def _has_columns(blocks: Sequence["Block"]) -> bool:
    """Whether text stands beside other text. `blocks` are those outside of tables and pictures."""
    prose = [
        block.box
        for block in blocks
        if block.kind in ("text", "list", "heading", "caption", "footnote")
    ]
    return any(share_a_line(a, b) for i, a in enumerate(prose) for b in prose[:i])


def _holds(holder: Box, box: Box) -> bool:
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return holder[0] <= x <= holder[2] and holder[1] <= y <= holder[3]


def _chain(blocks: Sequence["Block"]) -> list[int]:
    """The positions of the blocks, as much text as possible, of which none stands above the one
    before it."""
    best: list[tuple[int, int]] = []  # for each block: the text up to it, and the one before it
    for i, block in enumerate(blocks):
        before = max(
            ((best[k][0], k) for k in range(i) if not is_above(block.box, blocks[k].box)),
            default=(0, -1),
        )
        best.append((before[0] + len(block.text) + 1, before[1]))
    at = max(range(len(best)), key=lambda i: best[i][0], default=-1)
    found = []
    while at >= 0:
        found.append(at)
        at = best[at][1]
    return found[::-1]


def room_of(number: "Block", page: Sequence["Block"]) -> Box | None:
    """Return where the equation of a number can stand, when no block has it.

    That is its line from the edge of the text, between the blocks above and below. `page` are the
    blocks of its page. The result is None when something stands beside the number, or a
    formula right above or below it.
    """
    box = number.box
    others = [some for some in page if some is not number and some.box]
    if box is None or any(share_a_line(some.box, box) for some in others):
        return None
    if any(
        some.kind == "formula" and not is_number(some) and _touch(some.box, box) for some in others
    ):
        return None  # a long equation, with its number below or above it
    middle = (box[0] + box[2]) / 2
    prose = [some.box for some in others if some.kind in ("text", "list", "caption", "heading")]
    column = [some for some in prose if some[0] <= middle <= some[2]]
    if not column:
        if _has_columns(others) or not prose:
            return None
        column = prose
    left, right = min(some[0] for some in column), max(box[2], *(some[2] for some in column))
    beside = [some.box for some in others if min(some.box[2], right) > max(some.box[0], left)]
    top = max((some[3] for some in beside if is_above(some, box)), default=0.0)
    bottom = min((some[1] for some in beside if is_above(box, some)), default=1.0)
    return left, min(top, box[1]), right, max(bottom, box[3])
