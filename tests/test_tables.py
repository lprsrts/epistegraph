"""Tables of text sources stand on the screen as tables, and quotes from them too."""

import io

import pytest
from rich.console import Console
from rich.style import Style
from rich.text import Text

from epistegraph.screen import tables

UNITS = """\
| Named units |  |  |
| --- | --- | --- |
| Name | Symbol | Definition |
| newton | N |  |
| joule | J | N⋅m |
| pascal | Pa | N/m² |"""
JOULE = "| name | Joule |\n| --- | --- |\n| symbol | J |\n| quantity | Energy |"


def printed(text, room=80, words=None):
    (found,) = tables.find(text)
    console = Console(width=room, file=io.StringIO(), color_system=None)
    console.print(tables.drawn(words or Text(text), found, room, Style(), lambda some: some))
    return [line.rstrip() for line in console.file.getvalue().splitlines()]


def test_columns_stand_below_each_other_without_signs_of_markdown():
    lines = printed(UNITS)
    assert not any("|" in line or "---" in line for line in lines)
    assert lines[0] == "Named units"
    head = next(line for line in lines if line.startswith("Name "))
    joule = next(line for line in lines if line.startswith("joule"))
    assert head.index("Symbol") == joule.index("J")
    assert head.index("Definition") == joule.index("N⋅m")


def test_an_empty_cell_keeps_its_column():
    newton = next(line for line in printed(UNITS) if line.startswith("newton"))
    assert newton.split() == ["newton", "N"]


def test_without_room_each_row_is_a_list():
    lines = printed(UNITS, room=20)
    assert "Name: joule" in lines
    assert "Definition: N⋅m" in lines


def test_no_word_is_broken_at_any_width():
    text = UNITS.replace("N/m²", "one newton on a squaremetre")
    for room in range(12, 90):
        said = " ".join(printed(text, room)).split()
        assert "squaremetre" in said, room
        assert max(map(len, printed(text, room))) <= room


WORDY = """\
| Quantity | Other names | Written with | Value |
| --- | --- | --- | --- |
| charge of the electron | elementary charge | coulomb | 1602176 |
| speed of light | celerity in the vacuum | metres each second | 299792458 |"""


@pytest.mark.parametrize("quotes", [(), ("speed of light",)])
def test_a_table_that_just_fits_loses_no_letter(quotes):
    (found,) = tables.find(WORDY)
    pieces = [(WORDY.index(some), WORDY.index(some) + len(some)) for some in quotes]
    for room in range(20, 120):
        console = Console(width=room, file=io.StringIO(), color_system=None)
        shown = tables.drawn(
            Text(WORDY), found, room, Style(), lambda some: some, quotes=pieces, mark=Style()
        )
        console.print(shown)
        seen = console.file.getvalue().split()
        assert {"coulomb", "1602176", "299792458", "celerity"} <= set(seen), room


def test_a_column_is_as_wide_as_the_formula_in_it():
    (found,) = tables.find(JOULE)
    picture = Text("#" * 12)  # stands for a formula that is wider than it is written
    room = 12 + 3 + len("quantity")
    console = Console(width=room, file=io.StringIO(), color_system=None)
    console.print(
        tables.drawn(
            Text(JOULE), found, room, Style(), lambda some: picture if some.plain == "J" else some
        )
    )
    assert "#" * 12 in console.file.getvalue()


def test_a_head_alone_is_shown_without_room():
    text = "| Quantity | Definition |\n| --- | --- |"
    assert printed(text, 12) == ["Quantity", "Definition"]


def test_styles_and_escaped_bars_stay_in_the_cells():
    text = JOULE.replace("Energy", r"\|E\|")
    words = Text(text)
    words.stylize("underline", text.index("symbol"), text.index("symbol") + 6)
    (found,) = tables.find(text)
    seen = []
    tables.drawn(words, found, 80, Style(), lambda some: seen.append(some) or some)
    assert "|E|" in [some.plain for some in seen]
    assert [some.plain for some in seen if some.spans] == ["symbol"]


def test_text_and_two_tables_are_told_apart():
    text = f"Before.\n\n{JOULE}\n\nBetween.\n\n{UNITS}\nAfter."
    found = list(tables.find(text))
    assert [text[some.start : some.end] for some in found] == [JOULE, UNITS]


def test_bars_that_are_no_table_stay():
    for text in ("|x| is the size of x, and |y| that of y.", "| a |\n| b |", "a | b\n--- | ---"):
        assert list(tables.find(text)) == []


def lines_of(room=80, **given):
    (found,) = tables.find(UNITS)
    console = Console(width=room, file=io.StringIO(), color_system=None)
    console.print(tables.drawn(Text(UNITS), found, room, Style(), lambda some: some, **given))
    return [line.rstrip() for line in console.file.getvalue().splitlines()]


def span(words):
    return UNITS.index(words), UNITS.index(words) + len(words)


@pytest.mark.parametrize("quote", ["| joule | J | N⋅m |", "joule | J"])
def test_a_quoted_row_comes_with_the_names_of_the_columns(quote):
    said = "\n".join(lines_of(only=span(quote)))
    assert "Symbol" in said and "joule" in said and "▸" not in said
    assert "newton" not in said and "pascal" not in said


def test_only_a_quoted_name_of_a_column_gives_the_whole():
    assert lines_of(only=span("Symbol")) == lines_of()


@pytest.mark.parametrize("room", [80, 18])
def test_a_sign_stands_before_the_quoted_rows(room):
    lines = lines_of(room, quotes=[span("joule | J")])
    assert [line.split()[-1 if room < 80 else 1] for line in lines if "▸" in line] == ["joule"]
    assert max(map(len, lines)) <= room
    assert "▸" not in "".join(lines_of(room, quotes=[span(UNITS)]))


def test_a_piece_of_a_table_on_one_line_is_its_words():
    assert tables.said(UNITS, *span("joule | J | N⋅m |\n| pascal")) == "joule J N⋅m pascal"
    assert tables.said("a  b\nc", 0, 6) == "a b c"


def test_a_table_in_one_line_is_words():
    text = f"See: {JOULE}"
    assert tables.said(text, 0, len(text)) == " ".join(text.split())  # no line of its own
    text = f"See:\n{JOULE}".replace("Energy", r"\|E\|")
    assert tables.said(text, 0, len(text)) == "See: name Joule symbol J quantity |E|"
