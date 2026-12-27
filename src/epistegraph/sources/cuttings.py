"""Pictures of passages and figures of PDF files, cut out by `readers/crop.py`."""

import json
import subprocess
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from . import figures, layout, link, source
from .map import Map
from .passage import Place

_LINE = 11.5  # points of a page that become one line of the terminal

# How many columns and rows of the terminal a picture takes, and the PNG file in base64.
type Cutting = tuple[int, int, str]


def cut(
    places: Sequence[tuple[Place, int]],
    map: Path,
    sources: Path,
    python: Path,
    cell: tuple[int, int],
    ink: str,
) -> dict[tuple[Place, int], Cutting]:
    """Cut out passages of one source, each with the columns that it has.

    `cell` is the size of a sign in pixels and `ink` the colour of the letters. A passage that has
    no page, or whose file is gone, is not in the result.
    """
    try:
        folder, card = link.source_of(places[0][0], sources)
        file = source.printed(folder, card)
        if not file:
            return {}
        with Map(map) as some_map:
            spans = some_map.spans([place for place, _ in places])
            blocks = _blocks(folder, card.read, source.is_split_now(some_map.db, card.id))
    except (OSError, ValueError):
        return {}
    asked, lines = [], []
    for place, columns in places:
        if place in spans and (boxes := _boxes(blocks, *spans[place])):
            asked.append((place, columns))
            form = {"line": _LINE, "cell": list(cell), "columns": columns, "ink": ink}
            lines.append({"page": place.page % source.PAGES, "boxes": boxes, **form})
    made = zip(asked, _run(python, file, lines), strict=False)
    return {place: some for place, some in made if some}


def cut_figures(
    asked: Sequence[tuple[int, int, int]],
    file: Path,
    sources: Path,
    python: Path,
    cell: tuple[int, int],
    ink: str,
) -> dict[tuple[int, int, int], Cutting]:
    """Cut out figures, each by its number with the most columns and rows that it may take.

    `file` has the figures. One whose source is gone or was read anew is not in the result.
    """
    spots = figures.spots(file, [id for id, _, _ in asked])
    waiting: dict[Path, list[tuple[tuple[int, int, int], dict]]] = {}
    for some in dict.fromkeys(asked):
        id, columns, rows = some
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
        line = {"page": block.page, "figure": block.box, **form}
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
        across, down, png = line.split() if line else (0, 0, "")
        made.append((int(across), int(down), png) if png else None)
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
