"""Pictures of passages and figures of PDF files, cut out by `readers/crop.py`."""

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import figures, layout, link, source
from .map import Map
from .passage import Place

_LINE = 11.5  # points of a page that become one line of the terminal

# How many columns and rows of the terminal a picture takes, the PNG file in base64, and the row of
# each mark, -1 for one that is not found in the print.
type Cutting = tuple[int, int, str, tuple[int, ...]]

# A piece of a passage, with the colours of its letters, of what lies behind them and of a line
# below them, each as "#rrggbb" or "". A line that begins with "." is dotted, such as ".#rrggbb".
type Mark = tuple[str, str, str, str]

# A figure: its number, the most columns and rows that it may take, and whether it is pale.
type Sized = tuple[int, int, int, bool]


@dataclass(frozen=True, slots=True)
class Wanted:
    """A passage to cut out, with the columns that it has. With `quote` only its lines are. `ink` is
    the colour of the letters.
    """

    place: Place
    columns: int
    quote: str = ""
    ink: str = "#ffffff"
    marks: tuple[Mark, ...] = ()


def cut(
    asked: Sequence[Wanted],
    map: Path,
    sources: Path,
    python: Path,
    cell: tuple[int, int],
) -> dict[Wanted, Cutting]:
    """Cut out passages of one source, or quotes from them.

    `cell` is the size of a sign in pixels. A passage that has no page, or whose file is gone, is
    not in the result.
    """
    try:
        folder, card = link.source_of(asked[0].place, sources)
        file = source.printed(folder, card)
        if not file:
            return {}
        with Map(map) as some_map:
            spans = some_map.spans([some.place for some in asked])
            blocks = _blocks(folder, card.read, source.is_split_now(some_map.db, card.id))
    except (OSError, ValueError):
        return {}
    there, lines = [], []
    for some in asked:
        if some.place in spans and (boxes := _boxes(blocks, *spans[some.place])):
            there.append(some)
            form = {"line": _LINE, "cell": list(cell), "columns": some.columns, "ink": some.ink}
            page = some.place.page % source.PAGES
            lines.append({"page": page, "boxes": boxes, "quote": some.quote, **form})
            lines[-1]["marks"] = some.marks
    made = zip(there, _run(python, file, lines), strict=False)
    return {some: cutting for some, cutting in made if cutting}


def cut_figures(
    asked: Sequence[Sized],
    file: Path,
    sources: Path,
    python: Path,
    cell: tuple[int, int],
    ink: str,
) -> dict[Sized, Cutting]:
    """Cut out figures, in the ink of the letters.

    `file` has the figures. One whose source is gone or was read anew is not in the result.
    """
    spots = figures.spots(file, [id for id, *_ in asked])
    waiting: dict[Path, list[tuple[Sized, dict]]] = {}
    for some in dict.fromkeys(asked):
        id, columns, rows, pale = some
        if id not in spots:
            continue
        number, n, read = spots[id]
        try:
            folder, card = link.source_of(Place(number * source.PAGES, "", 0), sources)
            printed = source.printed(folder, card)
            if not printed or card.read != read:
                continue
            block = _blocks(folder, card.read, False)[n]
        except (OSError, ValueError, IndexError):
            continue
        form = {"line": _LINE, "cell": list(cell), "columns": columns, "rows": rows, "ink": ink}
        line = {"page": block.page, "figure": block.box, "pale": pale, **form}
        waiting.setdefault(printed, []).append((some, line))
    found = {}
    for printed, some in waiting.items():
        made = _run(python, printed, [line for _, line in some])
        found |= {key: cut for (key, _), cut in zip(some, made, strict=False) if cut}
    return found


def _run(python: Path, file: Path, lines: list[dict]) -> list[Cutting | None]:
    """Let the program make a picture for each line."""
    program = Path(__file__).resolve().parent / "readers" / "crop.py"
    try:
        done = subprocess.run(
            [str(python), "-I", str(program), str(file)],
            input="\n".join(map(json.dumps, lines)),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    made: list[Cutting | None] = []
    for line in done.stdout.splitlines():
        across, down, png, *rows = line.split() if line else (0, 0, "")
        at = tuple(map(int, rows[0].split(","))) if rows else ()
        made.append((int(across), int(down), png, at) if png else None)
    return made


@lru_cache(maxsize=16)
def _blocks(folder: Path, read: str, ordered: bool) -> tuple[source.Block, ...]:
    """The blocks of a source. `read` is when it was read, so that a new reading is loaded.

    `ordered` says whether the map counts them as `layout.in_order` puts them.
    """
    blocks = source.load(folder).blocks
    return layout.in_order(blocks) if ordered else blocks


def _boxes(blocks: Sequence[source.Block], first: int, last: int) -> list[tuple]:
    """The boxes of a passage, and the formulas after it without a text: each with its text as the
    passage has it, the box of its number or None, and whether it is a displayed equation.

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
            boxes.append((room, block.text, block.box, True))
        elif beside and layout.share_a_line(boxes[-1][0], block.box):
            (one, text, *_), other = boxes[-1], block.box
            both = (*map(min, one[:2], other[:2]), *map(max, one[2:], other[2:]))
            boxes[-1] = (both, f"{text} {block.latex or block.text}", None, True)
        else:
            equation = block.kind == "formula"
            text = block.latex if equation and block.latex else block.text
            boxes.append((block.box, text, None, equation))
        before = block
    return boxes
