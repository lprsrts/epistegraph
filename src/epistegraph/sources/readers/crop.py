"""Cut figures and passages out of a PDF file, for `figures.py` and `originals.py`.

    <python of Docling> -I crop.py FILE

Each line on stdin is a JSON list: the page, and the box as fractions of the page. Each line on
stdout is the picture as a PNG file in base64, or an empty line when it cannot be cut out.

A line that is a JSON object asks for a passage: the page, its boxes in reading order with the text
of each, how many points of the page make a line of the terminal, the pixels of a cell there, the
most columns and the colour of the letters. A box with a third value is the room of an equation,
and that value the box of its number: what is drawn on the lines of the number is cut out. A text
that goes on in another column or on the next page has only the box of its beginning, so the rest
is looked for by its letters. The answer is then the columns, the rows and the picture, with spaces
between. It has only the letters, on nothing, so that it stands on the terminal like text.

An object with "figure", the box of a figure, asks for it in the size of the text, with no more than
the given columns and rows. A drawing on white paper loses the paper and gets the ink of the
letters, and on a dark screen its colours are turned from dark to light. A photo stays as it is.

It runs in the environment of Docling, which has the two packages that it needs.
"""

import base64
import io
import json
import math
import sys
import unicodedata

DOTS = 170  # for an inch
EDGE = 0.012  # of the page, around the box
GAP = 8  # points: what is further away does not belong to an equation
LIKE = 12  # letters that find a place in a text
PAPER = 235  # the light from which a dot is paper
DRAWN = 0.5  # the part of a drawing that is paper at least


def main() -> None:
    import pypdfium2

    file = pypdfium2.PdfDocument(sys.argv[1])
    for line in sys.stdin:
        try:
            asked = json.loads(line)
            if "figure" in asked:
                print(*figure(file, **asked), flush=True)
                continue
            if isinstance(asked, dict):
                print(*passage(file, **asked), flush=True)
                continue
            page, (left, top, right, bottom) = asked
            whole = file[page - 1].render(scale=DOTS / 72).to_pil().convert("RGB")
            wide, high = whole.size
            edges = (left - EDGE, top - EDGE, right + EDGE, bottom + EDGE)
            cut = [int(min(max(e, 0), 1) * s) for e, s in zip(edges, (wide, high) * 2, strict=True)]
            data = io.BytesIO()
            whole.crop(cut).save(data, "PNG")
            print(base64.b64encode(data.getvalue()).decode(), flush=True)
        except Exception as error:
            print(f"page of {line.strip()}: {error}", file=sys.stderr)
            print(flush=True)


def letters_of(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text).lower() if c.isalnum())


def beyond(file, page, piece, text):
    """Return the page and the edges of the part of a text that is not in its piece, or None."""
    import pypdfium2.raw as raw

    def read(number):
        sheet = file[number - 1]
        written = sheet.get_textpage()
        x, _, _, y = sheet.get_cropbox()  # the corner of what is seen of the page
        found, places = [], []
        for i in range(written.count_chars()):
            if letters := letters_of(chr(raw.FPDFText_GetUnicode(written, i))):
                left, below, right, above = written.get_charbox(i)
                found += letters
                places += [(left - x, y - above, right - x, y - below)] * len(letters)
        return "".join(found), places

    wanted = letters_of(text)
    if len(wanted) < 60:
        return None
    here, places = read(page)
    left, top, right, bottom = piece
    inside, after = "", 0
    for i, (letter, (x0, y0, x1, y1)) in enumerate(zip(here, places, strict=True)):
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        if left - 2 <= x <= right + 2 and top - 2 <= y <= bottom + 2:
            inside, after = inside + letter, i + 1
    if wanted[-LIKE:] in inside:
        return None
    # The last letters that are inside, from the end, as a formula there may read otherwise.
    for end in range(len(inside), LIKE, -1):
        if (at := wanted.rfind(inside[end - LIKE : end])) >= 0:
            rest = wanted[at + LIKE :]
            break
    else:
        return None
    if len(rest) < LIKE:
        return None
    for number in (page, page + 1):
        if number > len(file):
            break
        found, places = read(number)
        first = found.find(rest[:LIKE], after if number == page else 0)
        last = found.find(rest[-LIKE:], max(first, 0))
        if 0 <= first <= last < first + 2 * len(rest):
            lefts, tops, rights, bottoms = zip(*places[first : last + LIKE], strict=True)
            return number, (min(lefts), min(tops), max(rights), max(bottoms))
    return None


def drawn_at(sheet, room, number):
    """Return the edges of what is drawn in the room of an equation, on the lines of its number."""
    dots = 2  # for a point
    picture = sheet.render(scale=dots).to_pil().convert("L")
    left, top, right, bottom = (round(edge * dots) for edge in room)
    part = picture.crop((left, top, right, bottom)).point(lambda light: 255 * (light < 200))
    has_ink = [
        part.crop((0, y, part.width, y + 1)).getbbox() is not None for y in range(part.height)
    ]
    first, last = (round(edge * dots) - top for edge in (number[1], number[3]))
    first, last = max(first, 0), min(last, len(has_ink))
    # What touches the edge of the room is the rest of a line of text there.
    for rows in (range(first), range(len(has_ink) - 1, last - 1, -1)):
        for y in rows:
            if not has_ink[y]:
                break
            has_ink[y] = False
    gap = GAP * dots
    while any(near := has_ink[max(first - gap, 0) : first]):
        first = max(first - gap, 0) + near.index(True)
    while any(near := has_ink[last : last + gap]):
        last += len(near) - near[::-1].index(True)
    return room[0], (top + first) / dots, room[2], (top + last) / dots


def passage(file, page, boxes, line, cell, columns, ink):
    """Return the columns, the rows and the picture of a passage."""
    from PIL import Image, ImageOps

    wide, high = cell
    places = []  # the page and the edges of each piece, in points
    for box, text, *number in boxes:
        width, height = file[page - 1].get_size()
        piece, *number = (
            (left * width, top * height, right * width, bottom * height)
            for left, top, right, bottom in (box, *number)
        )
        if number:
            piece = drawn_at(file[page - 1], piece, number[0])
        places.append((page, piece))
        if rest := beyond(file, page, piece, text):
            places.append(rest)
    room = max(right - left for _, (left, _, right, _) in places) + 5
    scale = min(high / line, columns * wide / room)  # pixels for a point
    sheets = {}
    for number, _ in places:
        if number not in sheets:
            drawn = file[number - 1].render(scale=scale).to_pil().convert("L")
            sheets[number] = ImageOps.invert(drawn)
    column = {}  # for each page: where the pieces that stand below each other begin
    for number, piece in places:
        near = [some for some in column.get(number, []) if abs(some - piece[0]) < room / 2]
        if not near:
            column.setdefault(number, []).append(
                min(p[0] for n, p in places if n == number and abs(p[0] - piece[0]) < room / 2)
            )
    parts, below = [], 0
    last, before = None, 0
    for number, piece in places:
        left = min(column[number], key=lambda some: abs(some - piece[0])) - 2
        right = min(left + room, piece[2] + 3)
        whole = sheets[number]
        top, bottom = max(piece[1] - 2, 0), piece[3] + 2
        if last is not None and number == before and top > last - 8:
            gap = top - last
            if gap < 0:  # only the edges of the two boxes
                top, gap = last, 0
            below += round(min(max(gap, 0), line) * scale)
        cut = (left, top, right, bottom)
        parts.append((whole.crop([round(edge * scale) for edge in cut]), below))
        below += parts[-1][0].height
        last, before = bottom, number
    across = min(math.ceil(room * scale / wide), columns)
    down = math.ceil(below / high)
    letters = Image.new("L", (across * wide, down * high))
    for part, at in parts:
        letters.paste(part, (0, at))
    picture = Image.new("RGBA", letters.size, ink)
    picture.putalpha(letters)
    data = io.BytesIO()
    picture.save(data, "PNG")
    return across, down, base64.b64encode(data.getvalue()).decode()


def figure(file, page, figure, line, cell, columns, rows, ink):
    """Return the columns, the rows and the picture of a figure."""
    from PIL import Image, ImageChops, ImageColor

    wide, high = cell
    sheet = file[page - 1]
    width, height = sheet.get_size()
    left, top, right, bottom = figure
    edges = (left * width - 1, top * height - 1, right * width + 1, bottom * height + 1)
    left, top, right, bottom = max(edges[0], 0), max(edges[1], 0), *edges[2:]
    right, bottom = min(right, width), min(bottom, height)
    # Pixels for a point.
    scale = min(high / line, columns * wide / (right - left), rows * high / (bottom - top))
    whole = sheet.render(scale=scale).to_pil().convert("RGB")
    cut = whole.crop([round(edge * scale) for edge in (left, top, right, bottom)])
    red, green, blue = cut.split()
    darkest = ImageChops.darker(ImageChops.darker(red, green), blue)
    paper = sum(darkest.histogram()[PAPER:]) / (cut.width * cut.height)
    if paper < DRAWN:
        shown = cut.convert("RGBA")
    else:
        letters = ImageColor.getrgb(ink)
        light = sum(letters) > 3 * 127
        lightest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        there = ImageChops.invert(darkest)  # how much of a dot is not paper
        parts = []
        for part, most in zip((red, green, blue), letters, strict=True):
            # The colour without the paper that shines through: 0 where the dot is darkest.
            if light:  # black becomes white, and red stays red
                part = ImageChops.add(
                    ImageChops.invert(lightest), ImageChops.subtract(part, darkest)
                )
                parts.append(
                    _divided(part, there).point([some * most // 255 for some in range(256)])
                )
            else:
                pure = _divided(ImageChops.subtract(part, darkest), there)
                parts.append(pure.point([most + some * (255 - most) // 255 for some in range(256)]))
        shown = Image.merge("RGBA", (*parts, there))
    across = min(math.ceil(cut.width / wide), columns)
    down = min(math.ceil(cut.height / high), rows)
    picture = Image.new("RGBA", (across * wide, down * high))
    picture.paste(shown, (0, 0))
    data = io.BytesIO()
    picture.save(data, "PNG")
    return across, down, base64.b64encode(data.getvalue()).decode()


def _divided(part, whole):
    """Return for each dot which part it is of the whole, 255 when it is all of it."""
    from PIL import Image

    pairs = zip(part.tobytes(), whole.tobytes(), strict=True)
    return Image.frombytes(
        "L", part.size, bytes(min(255 * a // b, 255) if b else 0 for a, b in pairs)
    )


if __name__ == "__main__":
    main()
