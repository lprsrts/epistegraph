"""Cut figures and passages out of a PDF file, for `figures.py` and `originals.py`.

    <python of Docling> -I crop.py FILE

Each line on stdin is a JSON list: the page, and the box as fractions of the page. Each line on
stdout is the picture as a PNG file in base64, or an empty line when it cannot be cut out.

A line that is a JSON object asks for a passage: the page, its boxes in reading order, how many
points of the page make a line of the terminal, the pixels of a cell there, the most columns and the
colour of the letters. Each box comes with its text, the box of its number or null, and whether it
is a displayed equation. One with the box of a number is the room of an equation: what is drawn on
the lines of the number is cut out. A text that goes on in another column or on the next page has
only the box of its beginning, so the rest is looked for by its letters. The answer is then the
columns, the rows and the picture, with spaces between. It has only the letters, on nothing, so that
it stands on the terminal like text.

With "quote", a piece of the passage, only the lines on which it stands are cut out, in the same
size. An equation in which it begins or ends is whole, and what stands beside it on its first and
its last line is pale. When it is there but nobody can say where, the whole passage is the answer,
and when its letters are not in what would be cut out, there is no picture.

With "marks", pieces of the passage each with three colours or "", the letters of a piece get the
first one, the second lies behind them and the third is a line below them, which is dotted when its
colour begins with ".". The answer then ends with
the row of each piece, from 0 and with commas between, -1 for one that is not found, as in a scan.

An object with "figure", the box of a figure, asks for it in the size of the text, with no more than
the given columns and rows. A drawing on white paper loses the paper and gets the ink of the
letters, and on a dark screen its colours are turned from dark to light. A photo stays as it is.
With "pale" it has only a part of its strength.

It runs in the environment of Docling, which has the two packages that it needs.
"""

import base64
import io
import json
import math
import sys
import unicodedata
from difflib import SequenceMatcher

DOTS = 170  # for an inch
EDGE = 0.012  # of the page, around the box
GAP = 8  # points: what is further away does not belong to an equation
LIKE = 12  # letters that find a place in a text
MISSING = "[…]"  # stands in a passage for a formula that could not be read
SURE = 8  # letters in a row that show where a quote stands
SAME = 4  # letters in a row that are no accident
FOUND = 0.6  # the part of the letters that is found again at least
LOST = 0.2  # the part of a quote that may be missing at most
BESIDE = 0.35  # of the height of a letter: how far a mark stands from its word at most
PALE = 0.4  # how much of its ink a letter keeps that is not quoted
SLIVER = 4  # points: a lower strip at a cut is the rest of another line
APART = 0.7  # of the height of a letter: what is closer to a line of text belongs to it
NEAR = 20  # points above and below a piece in which the lines beside it begin
REACH = 9  # points: how far the lines of a piece reach out of its box at most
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
                print(*(passage(file, **asked) or ()), flush=True)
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


def corner_of(sheet):
    """Return the left and the upper edge of what is seen of a page, as the file counts them."""
    import pypdfium2.raw as raw

    seen = raw.FS_RECTF()
    raw.FPDF_GetPageBoundingBox(sheet, seen)
    return seen.left, seen.top


def signs_of(file, number):
    """Return each sign of a page that is not a space, as the file has them: the sign, its edges in
    points, the line that it stands on and its height.
    """
    import ctypes

    import pypdfium2.raw as raw

    sheet = file[number - 1]
    written = sheet.get_textpage()
    x, y = corner_of(sheet)
    along, up = ctypes.c_double(), ctypes.c_double()
    found = []
    for i in range(written.count_chars()):
        code = raw.FPDFText_GetUnicode(written, i)
        if 0xDC00 <= code < 0xE000:
            continue
        if 0xD800 <= code < 0xDC00:  # the first half of a sign such as a mathematical letter
            half = raw.FPDFText_GetUnicode(written, i + 1)
            code = 0x10000 + (code - 0xD800) * 0x400 + (half - 0xDC00) % 0x400
        sign = chr(code)
        if sign.isspace():
            continue
        left, below, right, above = written.get_charbox(i)
        _, low, _, high = written.get_charbox(i, loose=True)
        raw.FPDFText_GetCharOrigin(written, i, along, up)
        found.append((sign, (left - x, y - above, right - x, y - below), y - up.value, high - low))
    return found


def is_in(edges, piece):
    """Say whether the middle of a sign is in a piece of the page."""
    x, y = (edges[0] + edges[2]) / 2, (edges[1] + edges[3]) / 2
    left, top, right, bottom = piece
    return left - 2 <= x <= right + 2 and top - 2 <= y <= bottom + 2


def beyond(file, page, piece, text):
    """Return the page and the edges of the part of a text that is not in its piece, or None."""

    def read(number):
        found, places = [], []
        for sign, edges, _, _ in signs_of(file, number):
            letters = letters_of(sign)
            found += letters
            places += [edges] * len(letters)
        return "".join(found), places

    wanted = letters_of(text)
    if len(wanted) < 60:
        return None
    here, places = read(page)
    inside, after = "", 0
    for i, (letter, edges) in enumerate(zip(here, places, strict=True)):
        if is_in(edges, piece):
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
        begin = after if number == page else 0
        first = found.find(rest[:LIKE], begin)
        last = found.find(rest[-LIKE:], max(first, 0))
        if 0 <= first <= last < first + 2 * len(rest):
            some = places[first : last + LIKE]
        elif near := located(rest, found[begin:]):  # with a formula or a figure in it
            some = places[begin + near[0] : begin + near[1]]
        else:
            continue
        lefts, tops, rights, bottoms = zip(*some, strict=True)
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


def located(quote, text):
    """Return where a quote begins and ends in a text, both only letters, or None.

    A formula in it may read otherwise there, so the longest pieces that are the same count.
    """
    if quote and (at := text.find(quote)) >= 0:
        if len(quote) < SURE and text.find(quote, at + 1) >= 0:
            return None  # it could be any of them
        return at, at + len(quote)
    same = SequenceMatcher(None, text, quote, autojunk=False).get_matching_blocks()
    sure = [some for some in same if some.size >= SURE]
    if not sure or sum(s.size for s in same if s.size >= SAME) < FOUND * len(quote):
        return None
    first = max(sure[0].a - sure[0].b, 0)
    last = min(sure[-1].a + len(quote) - sure[-1].b, len(text))
    return (first, last) if last - first < 1.5 * len(quote) else None


def lines_of(signs):
    """Return the edges of each line of text, from the top, and for each sign its line.

    A small letter above or below a line, and the parts of a fraction in it, belong to it.
    """
    if not signs:
        return [], []
    near = APART * sorted(height for *_, height in signs)[len(signs) // 2]
    many = {}
    for _, _, base, _ in signs:
        many[round(base)] = many.get(round(base), 0) + 1
    bases = []
    for base in sorted(many, key=many.get, reverse=True):
        if all(abs(base - some) > near for some in bases):
            bases.append(base)
    bases.sort()
    of = [min(range(len(bases)), key=lambda n: abs(bases[n] - sign[2])) for sign in signs]
    lines = []
    for n in range(len(bases)):
        lefts, tops, rights, bottoms = zip(
            *(sign[1] for sign, line in zip(signs, of, strict=True) if line == n), strict=True
        )
        lines.append((min(lefts), min(tops), max(rights), max(bottoms)))
    return lines, of


class Part:
    """What is cut out of one piece: its edges, and in it the edges of what is pale and of what
    stands there from other lines. `cut` says whether lines above and below it were left out.
    """

    def __init__(self, number, piece):
        self.number, self.piece = number, piece
        self.pale, self.strange = [], []
        self.cut = False, False


def quoted(file, quote, texts, held):
    """Return the parts of a passage on which a quote stands. That is the whole passage when the
    quote is in it but nobody can say where, and None when its letters are not there.

    `texts` has the text of each box and whether it is an equation, `held` its pieces, each with the
    number of its page.
    """
    letters, wanted = [letters_of(text) for text, _ in texts], letters_of(quote)
    found = located(wanted, "".join(letters))
    if not found:
        pieces = [piece for some in held for piece in some]
        written = "".join(
            letters_of(sign[0])
            for number, piece in pieces
            for sign in signs_of(file, number)
            if is_in(sign[1], piece)
        )
        if written and wanted not in written and not located(wanted, written):
            return None
        return [Part(*piece) for piece in pieces]
    parts, at = [], 0
    for text, (_, is_equation), pieces in zip(letters, texts, held, strict=True):
        first, last = found[0] - at, found[1] - at
        at += len(text)
        # A box without a text belongs to it when it stands between the first and the last letter,
        # or when the quote begins or ends with the sign that the passage has for it.
        gap = not text and (
            (last == 0 and quote.rstrip().endswith(MISSING))
            or (first == 0 and quote.lstrip().startswith(MISSING))
        )
        if not gap and (last <= 0 or first >= len(text)):
            continue
        if is_equation or not text:
            some = [Part(*piece) for piece in pieces]
        else:
            some = lines_with(file, quote, text, first, last, pieces)
        if some is None:
            return None
        parts += some
    return parts


def lines_with(file, quote, text, first, last, pieces):
    """Return the parts of the pieces of a text with the lines of its letters `first` to `last`, or
    None when these letters are not in the pieces. The quote can begin before and end after them.
    """
    signs, lines, of = [], [], []  # of all pieces, and for each sign its line
    whose = []  # for each line its piece
    for n, (number, piece) in enumerate(pieces):
        inside = [sign for sign in signs_of(file, number) if is_in(sign[1], piece)]
        some, on = lines_of(inside)
        of += [len(lines) + line for line in on]
        signs, lines, whose = signs + inside, lines + some, whose + [n] * len(some)
    there = [(letter, i) for i, sign in enumerate(signs) for letter in letters_of(sign[0])]
    written = "".join(letter for letter, _ in there)
    whole = [Part(*piece) for piece in pieces]
    if not written:  # a scan
        return whole
    same = [
        some
        for some in SequenceMatcher(None, text, written, autojunk=False).get_matching_blocks()
        if some.size >= SAME
    ]
    if is_lost(max(first, 0), min(last, len(text)), len(text), len(written), same):
        return None
    if first <= 0 and last >= len(text):
        return whole
    if sum(some.size for some in same) < FOUND * min(len(text), len(written)):
        return whole

    def edge(at, step, with_marks):
        """Return the line of the first or the last letter, with `step` -1 or 1, and its outer edge.
        Where the file has other letters than the text, the nearest sure one outside counts. None
        when there is none.
        """
        outer = 0 if step < 0 else 2
        if exact := next((s for s in same if s.a <= at < s.a + s.size), None):
            i = there[exact.b + at - exact.a][1]
            line = of[i]
            while with_marks and 0 <= i + step < len(signs) and of[i + step] == line:
                if not _is_beside(signs[i], signs[i + step], step):
                    break
                i += step
            return line, signs[i][1][outer]
        if step < 0:
            sure = [s.b + s.size - 1 for s in same if s.a + s.size <= at][-1:]
        else:
            sure = [s.b for s in same if s.a > at][:1]
        if not sure:
            return None
        i = there[sure[0]][1]
        return of[i], signs[i][1][2 - outer]

    top, bottom, start, end = 0, len(lines) - 1, None, None
    if first > 0 and (found := edge(first, -1, not quote[0].isalnum())):
        top, start = found
    if last < len(text) and (found := edge(last - 1, 1, not quote.rstrip(" …")[-1:].isalnum())):
        bottom, end = found
    if top > bottom:
        return whole

    parts = []
    for n, (number, piece) in enumerate(pieces):
        mine = [line for line in range(top, bottom + 1) if whose[line] == n]
        if not mine:
            continue
        left, above, right, below = piece
        cut_above = mine[0] > 0 and whose[mine[0] - 1] == n
        cut_below = mine[-1] + 1 < len(lines) and whose[mine[-1] + 1] == n
        # The room between two lines is shared. The pieces get two points around them later.
        if cut_above:
            here = lines[mine[0]][1]
            above = here + 2 - min(max(here - lines[mine[0] - 1][3], 0) / 2, 2)
        if cut_below:
            here = lines[mine[-1]][3]
            below = here - 2 + min(max(lines[mine[-1] + 1][1] - here, 0) / 2, 2)
        part = Part(number, (left, above, right, below))
        part.cut = cut_above, cut_below
        own = [sign[1] for sign, line in zip(signs, of, strict=True) if line in mine]
        part.strange = [
            sign[1]
            for sign, line in zip(signs, of, strict=True)
            if whose[line] == n
            and line not in mine
            and not any(_touch(sign[1], some) for some in own)
        ]
        if start is not None and top in mine:
            part.pale.append((left - 4, above - 2, start - 0.3, _end_of(lines, top, bottom)))
        if end is not None and bottom in mine:
            begin = lines[bottom][1]
            if bottom > top and whose[bottom - 1] == n:
                begin = max(begin, lines[bottom - 1][3])
            else:
                begin = above - 2
            part.pale.append((end + 0.3, begin, right + 5, below + 2))
        parts.append(part)
    return parts


def lines_at(signs, piece, left, right):
    """Return the upper and the lower edge of the lines of a piece, and the edges of the letters of
    other lines between them.

    The box of a text can end in the middle of the next line, or cut its own last one, and what
    stands beside an equation can begin between its lines. `left` and `right` say how much of the
    page is cut out. Words belong to the piece when the middle of most of their letters is in it.
    """
    top, bottom = piece[1], piece[3]
    near = [
        sign
        for sign in signs
        if sign[1][3] > top - NEAR
        and sign[1][1] < bottom + NEAR
        and sign[1][2] > left
        and sign[1][0] < right
    ]
    lines, of = lines_of(near)
    own, other = [], []
    for n in range(len(lines)):
        runs = []  # words that stand together
        mine = (sign for sign, line in zip(near, of, strict=True) if line == n)
        for sign in sorted(mine, key=lambda sign: sign[1][0]):
            if runs and sign[1][0] - runs[-1][-1][1][2] <= max(sign[3], 1):
                runs[-1].append(sign)
            else:
                runs.append([sign])
        for run in runs:
            run = [edges for _, edges, *_ in run]
            inside = 2 * sum(top <= (edges[1] + edges[3]) / 2 <= bottom for edges in run)
            if inside == len(run):  # then what is seen of them decides
                seen = sum(max(min(e[3], bottom) - max(e[1], top), 0) for e in run)
                inside += 1 if 2 * seen >= sum(e[3] - e[1] for e in run) else -1
            (own if inside > len(run) else other).extend(run)
    above = min([top - 2, *(e[1] - 1 for e in own if top - e[1] < REACH)])
    below = max([bottom + 2, *(e[3] + 1 for e in own if e[3] - bottom < REACH)])
    found = []
    for first, high, last, low in other:
        if low <= above or high >= below:
            continue
        # The ink reaches a little over the edges of a letter. What a letter of the piece stands on
        # stays.
        edges = first, high, last, low
        first, high, last, low = first - 0.5, high - 0.5, last + 0.5, low + 0.5
        for some in own:
            if _touch(edges, some):
                if high + low > some[1] + some[3]:
                    high = some[3]
                else:
                    low = some[1]
        if high < low:
            found.append((first, high, last, low))
    return above, below, found


def is_lost(first, last, many, written, same):
    """Say whether too many of the letters `first` to `last` of a text are not in its pieces.

    `many` letters has the text and `written` the pieces, and `same` are the parts that both have.
    Between two of them the pieces can have other letters, as in a formula, but not much fewer.
    """
    lost, at, there = 0, 0, 0
    for a, b, size in [*((some.a, some.b, some.size) for some in same), (many, written, 0)]:
        lost += max(min(min(last, a) - max(first, at), a - at - (b - there)), 0)
        at, there = a + size, b + size
    return lost > LOST * (last - first)


def _is_beside(sign, mark, step):
    """Say whether a mark stands right after a sign, or before it when `step` is -1. A file can have
    the dots of a letter elsewhere on the line.
    """
    one, other = (sign, mark) if step > 0 else (mark, sign)
    gap = other[1][0] - one[1][2]
    return not letters_of(mark[0]) and abs(gap) <= BESIDE * sign[3]


def _touch(one, other):
    return min(one[2], other[2]) > max(one[0], other[0]) and min(one[3], other[3]) > max(
        one[1], other[1]
    )


def _end_of(lines, line, last):
    """Return where a line ends, or the next one begins when that is further up."""
    end = lines[line][3]
    if line < last and lines[line + 1][1] > lines[line][1]:
        return min(end, lines[line + 1][1])
    return end


def passage(file, page, boxes, line, cell, columns, ink, quote="", marks=()):
    """Return the columns, the rows and the picture of a passage, or of a quote from it, and None
    when the quote is not in what can be cut out. With `marks` also the row of each.
    """
    from PIL import Image, ImageChops

    asked = file, json.dumps([page, boxes, line, cell, columns, quote])
    if not _laid or _laid[0] != asked:  # the same passage is often asked for with other marks
        _laid[:] = [asked, laid(file, page, boxes, line, cell, columns, quote)]
    if _laid[1] is None:
        return None
    letters, pieces, scale = _laid[1]
    wide, high = cell
    size = letters.size
    ground, colors = Image.new("L", size), Image.new("RGB", size, ink)
    back, rows = Image.new("RGB", size, ink), []
    for spots, (_, own, behind, below) in zip(
        places(file, pieces, [words for words, *_ in marks]), marks, strict=True
    ):
        first = -1
        for left, top, right, bottom in spots:
            edges = [round(some * scale) for some in (left - 0.8, top - 1, right + 0.8, bottom + 1)]
            if first < 0:
                first = min(max(round((top + bottom) / 2 * scale) // high, 0), size[1] // high - 1)
            if own:
                colors.paste(own, edges)
            if behind:
                back.paste(behind, edges)
                ground.paste(255, edges)
            if below:
                thick = max(round(0.7 * scale), 1)
                color, step = below.lstrip("."), 3 * thick
                starts, long = [edges[0]], edges[2] - edges[0]
                if below != color:  # dotted
                    starts, long = range(edges[0], edges[2], step), thick
                for start in starts:
                    under = [start, edges[3], min(start + long, edges[2]), edges[3] + thick]
                    back.paste(color, under)
                    ground.paste(255, under)
        rows.append(first)
    # What lies behind the letters shines through where they are thin.
    seen = Image.composite(
        colors, back, Image.composite(letters, Image.new("L", size, 255), ground)
    )
    picture = seen.convert("RGBA")
    picture.putalpha(ImageChops.lighter(letters, ground))
    data = io.BytesIO()
    picture.save(data, "PNG")
    made = size[0] // wide, size[1] // high, base64.b64encode(data.getvalue()).decode()
    return (*made, ",".join(map(str, rows))) if marks else made


_laid = []  # what was asked last, and its letters


def places(file, pieces, phrases):
    """Return for each phrase the edges of its letters, in points of the picture, one for each line.

    `pieces` has what was cut out: the page, its edges there, and how far it was moved.
    """
    if not phrases:
        return []
    signs = [  # with the number of the piece, since two columns can have lines at the same height
        (n, sign, move)
        for n, (number, piece, move) in enumerate(pieces)
        for sign in signs_of(file, number)
        if is_in(sign[1], piece)
    ]
    there = [(letter, i) for i, (_, sign, _) in enumerate(signs) for letter in letters_of(sign[0])]
    written = "".join(letter for letter, _ in there)
    found = []
    for words in phrases:
        wanted = letters_of(words)
        at = written.find(wanted) if wanted else -1
        spot = (at, at + len(wanted)) if at >= 0 else wanted and located(wanted, written)
        if not spot or spot[0] >= spot[1]:
            found.append([])
            continue
        first, last = there[spot[0]][1], there[spot[1] - 1][1]
        while words[-1] in ")]" and last + 1 < len(signs) and signs[last][1][0] != words[-1]:
            last += 1  # the bracket that closes a formula
        lines = []  # each with its piece and the line that its letters stand on
        for n, (_, edges, base, height), (across, down) in signs[first : last + 1]:
            left, top, right, bottom = edges
            moved = left + across, top + down, right + across, bottom + down
            for one in lines:
                if one[0] == n and abs(one[1] - base) < APART * max(height, 1):
                    one[2] = (*map(min, one[2][:2], moved[:2]), *map(max, one[2][2:], moved[2:]))
                    break
            else:
                lines.append([n, base, moved])
        found.append([edges for *_, edges in lines])
    return found


def laid(file, page, boxes, line, cell, columns, quote):
    """Return the ink of a passage in whole cells, its pieces for `places`, and how many pixels a
    point has. None when the quote is not in what can be cut out.
    """
    from PIL import Image, ImageChops, ImageOps

    wide, high = cell
    held = []  # for each box its pieces: the page and the edges in points
    for box, text, number, is_equation in boxes:
        width, height = file[page - 1].get_size()
        piece, *number = (
            (left * width, top * height, right * width, bottom * height)
            for left, top, right, bottom in ((box, number) if number else (box,))
        )
        if number:
            piece = drawn_at(file[page - 1], piece, number[0])
        held.append([(page, piece)])
        if not is_equation and (rest := beyond(file, page, piece, text)):
            held[-1].append(rest)
    places = [piece for pieces in held for piece in pieces]
    texts = [(text, is_equation) for _, text, _, is_equation in boxes]
    shown = (
        quoted(file, quote, texts, held)
        if letters_of(quote)
        else [Part(*piece) for piece in places]
    )
    if shown is None:
        return None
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
    parts, below, pieces = [], 0, []
    last, before = None, (0, 0, 0)  # where the last one ends, and its page, its left and upper edge
    for part in shown:
        number, piece = part.number, part.piece
        left = min(column[number], key=lambda some: abs(some - piece[0])) - 2
        right = min(left + room, piece[2] + 3)
        whole = sheets[number]
        top, bottom, strange = lines_at(signs_of(file, number), piece, left, right)
        top = max(top, 0)
        # When they overlap, they lie on each other as on the page.
        if last is not None and number == before[0]:
            if top > last - 8 or (left == before[1] and top > before[2]):
                below += min(round(top * scale) - round(last * scale), round(line * scale))
        cut = [round(edge * scale) for edge in (left, top, right, bottom)]
        picture = whole.crop(cut)
        for some, ink_left in ((part.strange + strange, 0), (part.pale, PALE)):
            for edges in some:
                moved = zip(edges, cut[:2] * 2, strict=True)
                _fade(picture, [edge * scale - corner for edge, corner in moved], ink_left)
        _trim(picture, part.cut, round(SLIVER * scale))
        parts.append((picture, below))
        pieces.append((number, piece, (-cut[0] / scale, (below - cut[1]) / scale)))
        below += picture.height
        last, before = bottom, (number, left, top)
    across = min(math.ceil(room * scale / wide), columns)
    down = math.ceil(max(at + part.height for part, at in parts) / high)
    letters = Image.new("L", (across * wide, down * high))
    for part, at in parts:
        edges = 0, at, part.width, at + part.height
        letters.paste(ImageChops.lighter(letters.crop(edges), part), edges)
    return letters, pieces, scale


def _trim(picture, cut, most):
    """Take away the ink that touches a cut edge, when it ends after a few rows. In a scan the
    letters do not stand exactly where the file says, so the next line can reach in.
    """
    rows = range(min(most, picture.height))
    for is_cut, order in zip(cut, (rows, [picture.height - 1 - y for y in rows]), strict=True):
        if not is_cut:
            continue
        for n, y in enumerate(order):
            if picture.crop((0, y, picture.width, y + 1)).getextrema()[1] < 60:
                if n:
                    first, last = sorted((order[0], y))
                    picture.paste(0, (0, first, picture.width, last + 1))
                break


def _fade(picture, edges, most):
    """Leave this part of the ink within the edges, with 0 also none of the dots on them."""
    out = (round,) * 4 if most else (math.floor, math.floor, math.ceil, math.ceil)
    left, top, right, bottom = (to(edge) for to, edge in zip(out, edges, strict=True))
    left, top = max(left, 0), max(top, 0)
    right, bottom = min(right, picture.width), min(bottom, picture.height)
    if left < right and top < bottom:
        some = picture.crop((left, top, right, bottom)).point(lambda ink: round(ink * most))
        picture.paste(some, (left, top))


def figure(file, page, figure, line, cell, columns, rows, ink, pale=False):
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
    if pale:
        picture.putalpha(picture.getchannel("A").point(lambda ink: round(ink * PALE)))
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
