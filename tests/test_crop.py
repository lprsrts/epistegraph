"""Quotes cut out of a page, from a PDF file that is made here by hand."""

import base64
import io
import sys
from types import SimpleNamespace

import pypdfium2
import pytest
from PIL import Image

from epistegraph.sources import cuttings
from epistegraph.sources.cuttings import Wanted
from epistegraph.sources.passage import Place
from epistegraph.sources.readers import crop
from epistegraph.sources.source import PAGES, Block

WIDE, HIGH = 600, 800
FORM = {"line": 11.5, "cell": (10, 21), "columns": 90, "ink": "#ffffff"}
FIRST = (
    "Matter waves were postulated in nineteen twentyfour.",
    "He suggested that particles show wave properties.",
    "The wavelength of a particle can be expressed as",
)
LAST = ("where p is the momentum of the particle and", "the length is named after him.")
EQUATION = "L = h __ p (2.3)"


def pdf(*pages: str, seen: str = "") -> pypdfium2.PdfDocument:
    """Make a file from what is drawn on each page. `seen` is said of all pages together."""
    return pypdfium2.PdfDocument(data_of(*pages, seen=seen))


def data_of(*pages: str, seen: str = "") -> bytes:
    kids = " ".join(f"{4 + 2 * n} 0 R" for n in range(len(pages)))
    things = [
        "<</Type/Catalog/Pages 2 0 R>>",
        f"<</Type/Pages/Count {len(pages)}/Kids[{kids}]{seen}>>",
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    for n, drawn in enumerate(pages):
        things += [
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 {WIDE} {HIGH}]"
            f"/Resources<</Font<</F 3 0 R>>>>/Contents {5 + 2 * n} 0 R>>",
            f"<</Length {len(drawn)}>>stream\n{drawn}\nendstream",
        ]
    data, starts = b"%PDF-1.4\n", []
    for n, thing in enumerate(things, 1):
        starts.append(len(data))
        data += f"{n} 0 obj{thing}endobj\n".encode()
    table = "".join(f"{start:010} 00000 n \n" for start in starts)
    end = f"xref\n0 {len(things) + 1}\n0000000000 65535 f \n{table}"
    end += f"trailer<</Size {len(things) + 1}/Root 1 0 R>>\nstartxref\n{len(data)}\n%%EOF"
    return data + end.encode()


def write(x: float, y: float, words: str) -> str:
    """Words in 10 points that stand `y` points below the top of the page."""
    return f"BT /F 10 Tf {x} {HIGH - y} Td ({words}) Tj ET\n"


def box(left: float, top: float, right: float, bottom: float) -> tuple[float, ...]:
    return left / WIDE, top / HIGH, right / WIDE, bottom / HIGH


@pytest.fixture(scope="module")
def page():
    """Three lines of text, an equation with a fraction, and two more lines."""
    drawn = "".join(write(50, 60 + 12 * n, words) for n, words in enumerate(FIRST))
    # The file has the denominator first, as it is not in reading order there.
    drawn += write(172, 115, "p") + write(150, 108, "L =") + write(172, 101, "h")
    drawn += f"170 {HIGH - 105} 10 0.8 re f\n" + write(270, 108, "\\(2.3\\)")
    drawn += "".join(write(50, 134 + 12 * n, words) for n, words in enumerate(LAST))
    return pdf(drawn)


BOXES = [
    (box(50, 51, 300, 87), " ".join(FIRST), None, False),
    (box(150, 92, 300, 119), EQUATION, None, True),
    (box(50, 125, 300, 149), " ".join(LAST), None, False),
]


def cut(file, boxes, quote="") -> Image.Image:
    """The ink of a picture: 255 where it is full."""
    across, down, png = crop.passage(file, 1, boxes, quote=quote, **FORM)
    picture = Image.open(io.BytesIO(base64.b64decode(png)))
    assert picture.size == (across * 10, down * 21)
    return picture.getchannel("A")


def bands(ink: Image.Image) -> list[tuple[int, int]]:
    """The first and the last row of each line that has ink."""
    found: list[list[int]] = []
    for y in range(ink.height):
        if ink.crop((0, y, ink.width, y + 1)).getextrema()[1] > 40:
            if found and found[-1][1] >= y - 2:
                found[-1][1] = y
            else:
                found.append([y, y])
    return [(first, last) for first, last in found]


def strongest(ink: Image.Image, band: tuple[int, int], left: float, right: float) -> int:
    """The most ink in a line between two points across the page."""
    scale = 21 / 11.5
    edges = (round((left - 48) * scale), band[0], round((right - 48) * scale), band[1] + 1)
    return ink.crop(edges).getextrema()[1]


def is_part(small: Image.Image, whole: Image.Image) -> bool:
    """Whether the ink stands in the whole picture just as it does here, some rows further down."""
    first, last = bands(small)[0][0], bands(small)[-1][1]
    strip = small.crop((0, first, small.width, last + 1)).tobytes()
    every = whole.tobytes()
    return any(
        max(abs(a - b) for a, b in zip(strip, every[at : at + len(strip)], strict=True)) < 90
        for at in range(0, len(every) - len(strip) + 1, whole.width)
    )


def test_a_whole_line_in_the_middle(page):
    ink, whole = cut(page, BOXES, FIRST[1]), cut(page, BOXES)
    assert len(bands(ink)) == 1
    assert ink.width == whole.width
    assert is_part(ink, whole)
    assert not is_part(ink.transpose(Image.Transpose.FLIP_LEFT_RIGHT), whole)


def test_what_is_not_quoted_on_the_lines_is_pale(page):
    ink = cut(page, BOXES, "particles show wave properties. The wavelength of a particle")
    first, second = bands(ink)
    assert strongest(ink, first, 48, 125) < 110 < 200 < strongest(ink, first, 150, 270)
    assert strongest(ink, second, 50, 160) > 200
    assert 40 < strongest(ink, second, 185, 290) < 110


@pytest.mark.parametrize("end", [EQUATION, "L = h"])
def test_an_equation_at_the_end_is_whole(page, end):
    ink = cut(page, BOXES, f"The wavelength of a particle can be expressed as {end}")
    words, *equation = bands(ink)
    assert strongest(ink, words, 50, 290) > 200
    # Numerator, bar and denominator, and the number of the equation, all with full ink.
    whole = cut(page, BOXES)
    there = bands(whole)[3 : 3 + len(equation)]
    assert [b - a for a, b in equation] == [b - a for a, b in there]
    assert equation[-1][1] - equation[0][0] > 20 * 21 / 11.5
    scale = 21 / 11.5
    top, bottom = equation[0][0], equation[-1][1] + 1
    for left, right in ((148, 165), (169, 182), (268, 295)):
        edges = round((left - 48) * scale), top, round((right - 48) * scale), bottom
        assert ink.crop(edges).getextrema()[1] > 200


def test_an_equation_at_the_beginning_is_whole(page):
    ink = cut(page, BOXES, "h __ p (2.3) where p is the momentum")
    whole = cut(page, BOXES)
    assert len(bands(ink)) == len(bands(whole)) - 4
    assert strongest(ink, bands(ink)[-1], 175, 290) < 110


def test_a_quote_before_an_equation_is_without_it(page):
    assert len(bands(cut(page, BOXES, "a particle can be expressed as"))) == 1


def test_letters_that_the_file_has_otherwise(page):
    quote = "He suggested that particles shaw wave propertes. The wavelength of a particle"
    assert len(bands(cut(page, BOXES, quote))) == 2


def test_there_is_no_picture_without_the_quote(page):
    quote = "Something else stands in another book of mine"
    assert crop.passage(page, 1, BOXES, quote=quote, **FORM) is None
    lost = [(BOXES[0][0], " ".join([*FIRST, "What follows is on no page at all."]), None, False)]
    assert crop.passage(page, 1, lost, quote="What follows is on no page", **FORM) is None


@pytest.mark.parametrize("quote", ["p", "…"])
def test_a_quote_that_can_be_anywhere_gives_the_whole(page, quote):
    assert crop.passage(page, 1, BOXES, quote=quote, **FORM) == crop.passage(page, 1, BOXES, **FORM)


def test_the_whole_passage_has_everything(page):
    ink = cut(page, BOXES)
    rows = bands(ink)
    assert len(rows) >= 6
    assert all(strongest(ink, band, 50, 300) > 200 for band in rows)


LONG = [
    "The first line of a long paragraph stands here,",
    "the second line goes on with more of its words,",
    "and the third line is the last of this column.",
    "Above in the other place the text goes on well,",
    "with a fifth line that has nothing to add to it.",
]


@pytest.mark.parametrize("other_page", [False, True])
def test_a_quote_over_a_column_or_a_page(other_page):
    here = "".join(write(50, 700 + 12 * n, words) for n, words in enumerate(LONG[:3]))
    there = "".join(
        write(50 if other_page else 330, 60 + 12 * n, words) for n, words in enumerate(LONG[3:])
    )
    file = pdf(here, there) if other_page else pdf(here + there)
    boxes = [(box(50, 691, 300, 727), " ".join(LONG), None, False)]
    assert len(bands(cut(file, boxes))) == 5
    ink = cut(file, boxes, "is the last of this column. Above in the other place")
    first, second = bands(ink)
    assert strongest(ink, first, 48, 95) < 110 < 200 < strongest(ink, first, 170, 270)
    assert strongest(ink, second, 48, 120) > 200 > 110 > strongest(ink, second, 210, 290)
    assert len(bands(cut(file, boxes, LONG[4]))) == 1
    assert len(bands(cut(file, boxes, LONG[0]))) == 1


@pytest.mark.parametrize("edges", [(40, 100, 500, 780), (-50, -50, 560, 790)])
def test_a_page_of_which_only_a_part_is_seen(edges):
    lines = "".join(write(60, 60 + 12 * n, words) for n, words in enumerate(FIRST))
    file = pdf(lines, seen=f"/CropBox[{' '.join(map(str, edges))}]")
    left, low, right, high = max(edges[0], 0), max(edges[1], 0), edges[2], edges[3]
    assert file[0].get_size() == (right - left, high - low)
    across, down = right - left, high - low
    top = HIGH - high
    room = (58 - left) / across, (51 - top) / down, (310 - left) / across, (87 - top) / down
    boxes = [(room, " ".join(FIRST), None, False)]
    ink = cut(file, boxes, FIRST[1])
    assert len(bands(ink)) == 1
    assert is_part(ink, cut(file, boxes))


def test_letters_of_the_next_line_are_not_in_the_picture():
    words = "a long line whose end is gypsy jumpy", "all of this"
    # Close enough for the lines to overlap, and still two lines in the font that Linux takes.
    file = pdf(write(50, 60, words[0]) + write(50, 69, words[1]))
    boxes = [(box(50, 51, 300, 72), " ".join(words), None, False)]
    ink = cut(file, boxes, words[1])
    assert strongest(ink, (0, ink.height - 1), 50, 95) > 200
    assert strongest(ink, (0, ink.height - 1), 110, 290) < 110


def test_ink_that_reaches_over_the_edge_is_taken_away():
    words = "one more sum is seen here", "and so on"
    drawn = write(50, 60, words[0]) + write(50, 72, words[1])
    file = pdf(drawn + f"50 {HIGH - 64} 200 2.6 re f\n")
    boxes = [(box(50, 51, 300, 75), " ".join(words), None, False)]
    assert bands(cut(file, boxes)) != bands(cut(pdf(drawn), boxes))
    assert bands(cut(file, boxes, words[0])) == bands(cut(pdf(drawn), boxes, words[0]))


def test_the_room_of_an_equation_is_only_what_is_drawn_there():
    drawn = write(150, 160, "L = h") + write(270, 160, "\\(2.3\\)")
    boxes = [(box(50, 100, 300, 220), "\\(2.3\\)", box(270, 152, 290, 162), True)]
    ink = cut(pdf(drawn), boxes)
    assert len(bands(ink)) == 1
    assert ink.height <= 2 * 21


@pytest.fixture
def source_of_a_file(tmp_path, monkeypatch):
    """A source with one passage, on the page of the fixture `page`."""
    drawn = "".join(write(50, 60 + 12 * n, words) for n, words in enumerate(FIRST))
    drawn += write(150, 108, "L = h") + write(270, 108, "\\(2.3\\)")
    file = tmp_path / "waves.pdf"
    file.write_bytes(data_of(drawn))
    blocks = (
        Block(1, "text", " ".join(FIRST), box=box(50, 51, 300, 87)),
        Block(1, "formula", "L = h (2.3)", box=box(150, 98, 300, 112)),
    )
    place = Place(7 * PAGES + 1, "Waves", 1)

    class Map:
        db = None

        def __init__(self, *_) -> None: ...

        def __enter__(self):
            return self

        def __exit__(self, *_) -> None: ...

        def spans(self, places):
            return dict.fromkeys(places, (0, 1))

    card = SimpleNamespace(id=7, read=str(tmp_path))
    monkeypatch.setattr(cuttings, "Map", Map)
    monkeypatch.setattr(cuttings.link, "source_of", lambda *_: (tmp_path, card))
    monkeypatch.setattr(cuttings.source, "printed", lambda *_: file)
    monkeypatch.setattr(cuttings.source, "is_split_now", lambda *_: False)
    monkeypatch.setattr(cuttings.source, "load", lambda _: SimpleNamespace(blocks=blocks))

    def ask(*quotes: str) -> list[Image.Image | None]:
        asked = [Wanted(place, 90, quote) for quote in quotes]
        made = cuttings.cut(asked, tmp_path, tmp_path, sys.executable, (10, 21))
        return [
            Image.open(io.BytesIO(base64.b64decode(made[some][2]))).getchannel("A")
            if some in made
            else None
            for some in asked
        ]

    return ask


def test_the_program_is_told_the_quote_and_what_is_an_equation(source_of_a_file):
    lost = "Something else stands in another book of mine"
    whole, line, gone, both = source_of_a_file("", FIRST[1], lost, f"{FIRST[2]} L = h")
    assert gone is None
    assert [len(bands(ink)) for ink in (whole, line, both)] == [4, 1, 2]
    # The number of the equation is not in the quote, but an equation is never cut apart.
    assert strongest(both, bands(both)[1], 268, 295) > 200


def test_marked_words_get_their_colours_and_say_their_row(page):
    marks = [
        ["wave properties", "#ff0000", "", "#ff0000"],
        ["wavelength of a particle can be expressed as", "#000000", "#ffd800", ""],
        ["is nowhere on this page at all", "#00ff00", "", ""],
    ]
    *_, png, rows = crop.passage(page, 1, BOXES[:1], marks=marks, **FORM)
    picture = Image.open(io.BytesIO(base64.b64decode(png)))
    assert rows == "1,2,-1"
    seen = {color[:3] for _, color in picture.getcolors(1 << 20) if color[3] > 250}
    assert {(255, 0, 0), (255, 216, 0)} <= seen
    assert (0, 255, 0) not in seen
    plain = Image.open(io.BytesIO(base64.b64decode(crop.passage(page, 1, BOXES[:1], **FORM)[2])))
    assert plain.size == picture.size  # so that another choice moves nothing
    first = (0, 0, plain.width, 20)
    assert plain.crop(first).tobytes() == picture.crop(first).tobytes()


def test_a_line_below_words_can_be_dotted(page):
    def red(line):
        marks = [["wave properties", "", "", line]]
        png = crop.passage(page, 1, BOXES[:1], marks=marks, **FORM)[2]
        picture = Image.open(io.BytesIO(base64.b64decode(png))).convert("RGBA")
        row = [
            [picture.getpixel((x, y)) == (255, 0, 0, 255) for x in range(picture.width)]
            for y in range(picture.height)
        ]
        return max(row, key=sum)

    solid, dotted = red("#ff0000"), red(".#ff0000")
    assert solid.index(True) == dotted.index(True)
    gaps = sum(one and not other for one, other in zip(dotted, dotted[1:], strict=False))
    assert gaps > 5 and sum(solid) / 4 < sum(dotted) < sum(solid) / 2


def test_words_over_two_lines_are_marked_on_both(page):
    signs = [(1, (0, 0, WIDE, HIGH), (0, 0))]
    ((one, other),) = crop.places(page, signs, ["show wave properties. The wavelength"])
    assert one[1] < other[1] and other[0] < one[0]


def test_a_box_that_ends_in_the_next_line_does_not_show_half_of_it():
    alone, others = write(50, 60, FIRST[0]), write(50, 72, FIRST[1])
    boxes = [(box(50, 51, 300, 68), FIRST[0], None, False)]  # to the middle of the second line
    assert crop.passage(pdf(alone + others), 1, boxes, **FORM) == crop.passage(
        pdf(alone), 1, boxes, **FORM
    )


def test_words_beside_an_equation_are_not_cut():
    drawn = write(200, 100, "L = h / p") + write(50, 112, "as is known")
    boxes = [
        (box(200, 91, 260, 107), "L = h / p", None, True),
        (box(50, 200, 420, 212), "", None, False),
    ]
    picture = Image.open(
        io.BytesIO(base64.b64decode(crop.passage(pdf(drawn), 1, boxes, **FORM)[2]))
    )
    left = picture.getchannel("A").crop((0, 0, 100, picture.height))
    assert left.getbbox() is None


def test_a_line_that_its_box_cuts_is_whole():
    drawn = write(50, 60, FIRST[0])
    whole = crop.passage(pdf(drawn), 1, [(box(50, 50, 300, 63), FIRST[0], None, False)], **FORM)
    cut = crop.passage(pdf(drawn), 1, [(box(50, 50, 300, 58), FIRST[0], None, False)], **FORM)

    def ink(made):
        picture = Image.open(io.BytesIO(base64.b64decode(made[2]))).getchannel("A")
        left, top, right, bottom = picture.getbbox()
        return right - left, bottom - top

    assert abs(ink(whole)[1] - ink(cut)[1]) <= 1
