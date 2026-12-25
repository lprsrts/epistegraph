"""Typeset a formula in LaTeX as a picture for the terminal."""

import base64
import math
from dataclasses import dataclass

_SIZE = 16  # of the letters, in points
_LINE = 18  # points that become one line of the terminal
_EDGE = 1.5  # points around the formula


@dataclass(frozen=True, slots=True)
class Picture:
    """`png` is the file in base64, and it fills so many columns and rows of the terminal."""

    columns: int
    rows: int
    png: str


def picture(latex: str, cell: tuple[int, int], columns: int, ink: str) -> Picture | None:
    """Return the formula in the colour `ink`, or None when it cannot be typeset.

    `cell` has the width and the height of a sign of the terminal in pixels, and `columns` is the
    room there is.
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
        cells = math.ceil(across * scale / wide), math.ceil(down * scale / high)
        # The picture has the size of whole cells, so that the terminal does not stretch it.
        width, height = cells[0] * wide, cells[1] * high
        top = (height / scale - down) / 2
        # Bars above and below stay black in ziamath, whatever the colour is.
        signs = drawn.svg().replace('fill="black"', f'fill="{ink}"')
        whole = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="{-_EDGE} {-_EDGE - top} {width / scale} {height / scale}">'
            f"{signs}</svg>"
        )
        png = bytes(resvg_py.svg_to_bytes(svg_string=whole))
    except Exception:  # each has its own kinds of errors, and an old install may lack both
        return None
    return Picture(*cells, base64.b64encode(png).decode())
