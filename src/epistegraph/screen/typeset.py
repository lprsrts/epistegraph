"""Typeset a formula in LaTeX as a picture for the terminal."""

import base64
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

_SIZE = 16  # of the letters, in points
_LINE = 18  # points that become one line of the terminal
_EDGE = 1.5  # points around the formula
_TIGHT = 0.5  # and above and below one that stands in a line of text
_OWN = 1  # points that ziamath leaves around it already
_SHRUNK = 0.7  # of its size: a formula that would be smaller gets lines of its own
_BASE = 0.77  # of the height of a sign: where the letters of the terminal stand
# In a line no space follows the first $ or comes before the last one, and no digit follows it, so
# that prices stay text, and no letter, so that names of a shell do.
_FORMULA = re.compile(
    r"(?<!\\)\$\$(?P<alone>(?:\\.|[^$\\])+)\$\$"
    r"|(?<![\\$\w])\$(?![\s$])(?P<inside>(?:\\.|[^$\\])*(?<!\s))\$(?![\w$])",
    re.DOTALL,
)
# Text between two dollar signs: marks that no formula has, a path, or words beside each other.
_NAMES = re.compile(r"\\(?:text|math|operatorname|mbox)\w*\*?\s*\{[^{}]*\}|\\[a-zA-Z]+")
_WORDS = re.compile(
    r"[`\"“”„]|^'|^\w+(?:/[\w.]+)+[/:]|[^\W\d_]{3,}\s+[^\W\d_]{3,}|(?:[^\W\d_]{2,}\s+){2}[^\W\d_]{2,}"
)
_GROUP = re.compile(r"[({\[][^(){}\[\]]*[)}\]]")


@dataclass(frozen=True, slots=True)
class Picture:
    """`png` is the file in base64, and it fills so many columns and rows of the terminal. `inside`
    says whether it can stand in a line of text.
    """

    columns: int
    rows: int
    png: str
    inside: bool = False


def formulas(text: str) -> Iterator[tuple[int, int, str, bool]]:
    """Give the formulas of a text: where each begins and ends, its LaTeX, and whether it stands in
    a line, between single dollar signs.
    """
    at = 0
    while found := _FORMULA.search(text, at):
        latex = (found["alone"] or found["inside"]).strip()
        at = found.start() + 1
        if latex and not _is_text(latex):
            at = found.end()
            yield *found.span(), latex, found["alone"] is None


def _is_text(latex: str) -> bool:
    """Say whether what stands between two dollar signs is no formula."""
    left = _NAMES.sub(" ", latex)
    if _WORDS.search(left):
        return True
    while (inner := _GROUP.sub("", left)) != left:
        left = inner
    if "\\left" not in latex and re.search(r"[()]", left):  # one of them is alone
        return True
    return bool(re.search(r"\s\|\s", left))  # the border of a cell, outside of all brackets


def picture(
    latex: str, cell: tuple[int, int], columns: int, ink: str, inside: bool = False
) -> Picture | None:
    """Return the formula in the colour `ink`, or None when it cannot be typeset.

    `cell` has the width and the height of a sign of the terminal in pixels, and `columns` is the
    room there is. With `inside` it takes one row when it fits, on the line of the letters around.
    """
    try:
        import resvg_py  # both are loaded only when used
        import ziamath

        drawn = ziamath.Latex(latex, size=_SIZE, color=ink)
        across, down = (side + 2 * _EDGE for side in drawn.getsize())
        if across < _SIZE / 2:
            return None
        wide, high = cell
        scale = min(high / _LINE, columns * wide / across)
        tight = high / (down - 2 * (_EDGE - _TIGHT))
        in_line = inside and min(scale, tight) >= _SHRUNK * high / _LINE
        if in_line:
            scale = min(scale, tight)
        cells = math.ceil(across * scale / wide), math.ceil(down * scale / high)
        if in_line:
            cells = cells[0], 1
        # The picture has the size of whole cells, so that the terminal does not stretch it.
        width, height = cells[0] * wide, cells[1] * high
        left, top = _EDGE, (height / scale - down) / 2
        if in_line:
            left = (width / scale - across) / 2 + _EDGE - _OWN
            above = drawn.getsize()[1] + drawn.getyofst()  # the letters without what hangs down
            most = height / scale - drawn.getsize()[1] - _TIGHT
            top = min(max(_BASE * height / scale - above, _TIGHT), most) - _EDGE - _OWN
        # Bars above and below stay black in ziamath, whatever the colour is.
        signs = drawn.svg().replace('fill="black"', f'fill="{ink}"')
        whole = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="{-left} {-_EDGE - top} {width / scale} {height / scale}">'
            f"{signs}</svg>"
        )
        png = bytes(resvg_py.svg_to_bytes(svg_string=whole))
    except Exception:  # each has its own kinds of errors, and an old install may lack both
        return None
    return Picture(*cells, base64.b64encode(png).decode(), in_line)
