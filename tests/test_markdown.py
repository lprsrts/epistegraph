"""Passages of Markdown files stand on the screen as text, and quotes are still found in them."""

import io
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.style import Style
from test_quotes import app, at_once, said  # noqa: F401

from epistegraph.screen import markdown, tables, tui
from epistegraph.search.backward import Beside, Link, Need, Node, Reasoning, Search
from epistegraph.sources import far
from epistegraph.sources.passage import Place

CODE, LINK = Style(color="red"), Style(color="blue")
NOTE = r"""The **de Broglie** wave, see [the *article*](https://a.b/(c) "t") and `a * b $x$`.
It was ~~1923~~ *1924*, $a_1 * b_2 * c$ and 2 \* 3."""


def read(text, is_code=False):
    return markdown.read(text, CODE, LINK, is_code)


def plain(text):
    return [block.words.plain for block in read(text)]


def styled(words, piece):
    """The styles of the first letter of a piece of the words."""
    at = words.plain.index(piece)
    return Style.combine(
        [Style(), *(span.style for span in words.spans if span.start <= at < span.end)]
    )


def test_the_signs_of_markdown_are_not_shown():
    (block,) = read(NOTE)
    assert block.words.plain == (
        "The de Broglie wave, see the article and a * b $x$. "
        "It was 1923 1924, $a_1 * b_2 * c$ and 2 * 3."
    )
    assert styled(block.words, "Broglie").bold
    assert styled(block.words, "article").italic
    assert styled(block.words, "1923").strike
    assert styled(block.words, "a * b").color.name == "red"
    assert styled(block.words, "the article").link == "https://a.b/(c)"
    assert not styled(block.words, "wave")


def test_a_formula_stays_as_typed():
    assert plain(r"so $\{a*b*c\}$ **holds**") == [r"so $\{a*b*c\}$ holds"]
    assert plain(r"$\{x \mid x*y*z\}$ is *it*") == [r"$\{x \mid x*y*z\}$ is it"]


def test_each_letter_knows_where_it_was_typed():
    for text in (NOTE, "- one\n- two **three**\n\n> a\n> *b*\n\na | b\n--- | ---\n`c` | $d$"):
        for block in read(text):
            assert len(block.at) == len(block.words)
            for sign, at in zip(block.words.plain, block.at, strict=True):
                assert at < 0 or sign == text[at] or text[at] in "\n\\"


@pytest.mark.parametrize("address", ["file:///etc/passwd", "javascript:alert(1)", "notes.md"])
def test_only_an_address_of_the_web_is_a_link(address):
    (block,) = read(f"See [this]({address}).")
    assert block.words.plain == "See this."
    assert not styled(block.words, "this").link


def test_lists_and_quotes():
    text = "1. one\n   goes on\n2. two\n   - inner\n     1) deep\n\n> said **so**\n> here"
    blocks = read(text)
    assert [(block.first, block.words.plain, block.rest) for block in blocks] == [
        ("1. ", "one goes on", "   "),
        ("2. ", "two", "   "),
        ("   • ", "inner", "     "),
        ("     1) ", "deep", "        "),
        ("│ ", "said so here", "│ "),
    ]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_code_stands_without_its_fences(fence):
    lines = ["def f(a):", "    return a ** 2 * '$x$'"]
    (block,) = read("\n".join([f"{fence}python", *lines, fence]), is_code=True)
    assert block.is_code and block.words.plain.split("\n") == lines
    # A long one is kept in pieces, of which only the first begins with the fence.
    (rest,) = read("\n".join([*lines, fence]), is_code=True)
    assert rest.is_code and rest.words.plain.split("\n") == lines


def test_a_table_is_one_for_tables_too():
    text = "a | b\n--- | ---\n**one** | x \\| y\n$c$ | `d`"
    (block,) = read(text)
    (found,) = tables.find(block.words.plain)
    cells = [[block.words.plain[a:b] for a, b in row] for row in found.rows]
    assert cells == [["one", r"x \| y"], ["$c$", "d"]]


@pytest.mark.parametrize(
    "text",
    [
        "a * b * c and __init__.py",
        "[no link] and ![",
        "&amp; &#36; <b>bold</b> <http://a.b>",
        "`` a ` b `` *a **b** c*",
        "[a][b]\n\n[b]: http://c.d",
        "a\\\nb  \nc",
        "\ta\n\tb",
        "- \n- a\n\n  b\n***\n# c #",
        "**a `b** c`",
        "![pic *x*](a.png) [x](<a b> 'c')",
        "Title\n===\n*x*",
        "",
    ],
)
def test_nothing_that_is_typed_breaks_it(text):
    for block in read(text):
        assert len(block.at) == len(block.words)
        assert all(-1 <= at < max(len(text), 1) for at in block.at)


def test_what_hangs_keeps_to_the_room():
    shown = markdown.Hanging("word " * 20, "10. ", "    ", Style())
    console = Console(width=30, file=io.StringIO(), color_system=None)
    console.print(shown)
    first, *rest = console.file.getvalue().splitlines()
    assert first.startswith("10. word") and all(line.startswith("    word") for line in rest)
    assert max(map(len, [first, *rest])) <= 30


NOTES = 9 * 100000


@pytest.fixture
def note(app, monkeypatch):  # noqa: F811
    """The app with a search in a Markdown file, and one in a text file."""
    texts = [
        NOTE,
        "- take the **kinetic energy** $E$\n- divide",
        "unit | sign\n--- | ---\n**joule** | J\nwatt | W",
        "**as typed**",
    ]
    search = Search("What is in it?")
    for n, text in enumerate(texts, 1):
        number = NOTES * (1 + n // 4) + n
        search.nodes.append(Node(text, f"Waves, line {n}", Place(number, "Waves", 1)))
    search.nodes[0].needs = [Need("", True, links=[Link(n, texts[n - 1]) for n in (1, 2, 3, 4)])]
    app.search = search
    kinds = {9: "markdown", 18: "text"}
    asked = []

    def source_of(place, _):
        asked.append(place)
        return None, SimpleNamespace(kind=kinds[place.page // 100000])

    monkeypatch.setattr(tui, "source_of", source_of)
    app.asked = asked
    return app


def shown_quote(app, node, quote):  # noqa: F811
    return said(app._read(app.search.nodes[node], 80, 80, only=quote)).strip()


def test_only_a_markdown_file_is_read_as_one(note):
    text = "".join(said(shown) for _, shown, _ in note._path_lines())
    assert "de Broglie wave" in text and "**de Broglie" not in text
    assert "• take the kinetic energy" in text
    assert "**as typed**" in text
    note._path_lines()
    assert len(note.asked) == 2  # once for each source


@pytest.mark.parametrize(
    ("node", "quote", "words"),
    [
        (1, "Broglie** wave, see [the", "“Broglie wave, see the”"),
        (1, "The **de", "“The de”"),
        (1, "was ~~1923~~ *19", "“was 1923 19”"),
        (2, "kinetic energy** $E$", "“kinetic energy $E$”"),
        (4, "**as", "“**as”"),
        (1, "not in it", "“not in it”"),
    ],
)
def test_a_quote_has_no_stray_signs(note, node, quote, words):
    assert shown_quote(note, node, quote) == words


def test_a_quoted_row_of_a_table_has_the_names_of_the_columns(note):
    shown = shown_quote(note, 3, "joule** | J")
    assert "unit" in shown and "joule" in shown
    assert not any(sign in shown for sign in ("watt", "“", "*", "|", "---"))


def test_a_quote_is_underlined_where_it_stands(note):
    shown = note._read(note.search.nodes[1], 80, 80, ["Broglie** wave, see [the *art"])
    lines = [span for span in shown.spans if span.style == "underline"]
    assert [shown.plain[span.start : span.end] for span in lines] == ["Broglie wave, see the art"]


def test_a_dollar_sign_in_code_is_no_formula(note):
    note._formulas = set()
    note._read(note.search.nodes[1], 80, 80)
    assert {some.latex for some in note._formulas} == {"a_1 * b_2 * c"}


def test_what_is_beside_a_reasoning_and_not_used_is_short_and_whole(note):
    note.search.reasonings = [Reasoning(1, "my words", beside=[Beside("words", 3, "watt | W")])]
    text = "".join(said(shown) for _, shown, _ in note._path_lines())
    assert "|" not in text.replace("│", "")


def test_the_beginning_of_a_text_has_whole_rows():
    text = "| unit | sign |\n| --- | --- |\n| joule | J |\n| watt | W |\n| volt | V |"
    assert tui._beginning(text, 20).split("\n") == [*text.split("\n")[:2], "| joule | J | …"]
    assert tui._beginning(text, 48).split("\n")[-1] == "| watt | W | …"
    assert tui._beginning(text, 200) == text


def test_the_other_computer_is_asked_once_what_its_sources_are(note, at_once):  # noqa: F811
    for node in note.search.nodes[1:]:
        node.place = Place(node.place.page + far.FAR * far.PAGES, "Waves", 1)
    calls, is_away, kind = [], True, "text"

    def cards():
        calls.append(1)
        if is_away:
            raise far.Away("no answer")
        return {
            far.FAR + 9: (SimpleNamespace(kind=kind), 1),
            far.FAR + 18: (SimpleNamespace(kind="text"), 1),
        }

    note.desk._far = SimpleNamespace(cards=cards)
    note._originals = None
    note._path_lines()
    assert not note.asked and not calls  # never while it draws
    note._show_originals()
    assert calls == [1] and not at_once
    is_away = False
    note._show_originals()
    assert calls == [1, 1] and not at_once  # nothing looks different now
    note._kinds, kind = {}, "markdown"
    note._path_lines()
    note._show_originals()
    assert at_once == ["_draw"]
    text = "".join(said(shown) for _, shown, _ in note._path_lines())
    assert "**de Broglie" not in text and "**as typed**" in text
    note._show_originals()
    assert calls == [1, 1, 1] and at_once == ["_draw"]


@pytest.mark.parametrize("text", ["a ``\n`` b", "a\r\n- b\r`c`\r"])
def test_a_text_that_cannot_be_followed_does_not_stop_the_window(text):
    blocks = markdown.read(text, Style(), Style())
    assert "a" in blocks[0].words.plain
