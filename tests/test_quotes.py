"""How passages and quotes stand on the screen, with pictures that are made up here."""

import io
import json
from functools import partial

import pytest
from rich.console import Console
from rich.text import Text

from epistegraph.screen import looks, tui, typeset
from epistegraph.screen.originals import _SIGN, Formula, Original, Originals
from epistegraph.search.backward import Beside, Link, Need, Node, Reasoning, Search
from epistegraph.sources import cuttings, far
from epistegraph.sources.cuttings import Wanted
from epistegraph.sources.passage import Place

BOOK, WIKI = Place(3800053, "Waves", 1), Place(500001, "Photon", 1)
QUOTE = "expressed as L = h __ p (2.3)"


class Pictures:
    """Stands in for `Originals`: it has the pictures that a test gives it."""

    def __init__(self) -> None:
        self.made = {}

    def get(self, some):
        return self.made.get(some)

    def drop(self) -> str:
        return ""


@pytest.fixture
def app(tmp_path, monkeypatch):
    for name in tui.config.NAMES:
        monkeypatch.delenv(tui.config.variable_of(name), raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("EPISTEGRAPH_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(looks, "ask_terminal", lambda: looks.Terminal(True, "", (10, 21)))
    monkeypatch.setattr(tui, "can_show", lambda *_: False)
    made = tui.Tui("me")
    made._originals = Pictures()
    made._width, made._height = 173, 47
    search = Search("What is a photon?")
    search.nodes[0].needs = [Need("", True, links=[Link(1, QUOTE)])]
    search.nodes += [
        Node(f"The wavelength is {QUOTE} for each.", "Book, p. 53", BOOK, "definition"),
        Node("The energy of a photon is $E = hf$. It is $5 and $10.", "Photon", WIKI),
    ]
    beside = [Beside("the wavelength", 1, QUOTE), Beside("energy", 2, "a photon is $E = hf$.")]
    search.reasonings = [Reasoning(0, "my words", beside=beside)]
    made.search = search
    return made


def said(shown, width: int = 160) -> str:
    console = Console(width=width, file=io.StringIO(), color_system=None)
    console.print(shown)
    return console.file.getvalue()


def beside(app, quote: str, node: int):
    """The room of a quote beside a reasoning, and how it is drawn there."""
    app._path_lines()
    want = next(some for some in app._deep if some.quote == quote and some.place == node)
    lines = app._path_lines()
    return want, [text for row, text, _ in lines if row and isinstance(row.path[-2:][0], tuple)]


def test_a_quote_from_a_book_is_asked_for_and_shown_as_printed(app):
    want, (first, _) = beside(app, QUOTE, BOOK)
    assert "L = h __ p" in said(first)  # until the picture is there
    app._originals.made[want] = Original(0x123456, 12, 3, "")
    _, (first, _) = beside(app, QUOTE, BOOK)
    assert "h __ p" not in said(first)
    assert said(first).count(_SIGN) == 36
    assert "the wavelength" in said(first)


def test_it_is_printed_too_when_its_passage_stands_above(app):
    app.search.reasonings[0].node = 1
    app._path_lines()
    assert QUOTE in {some.quote for some in app._deep}


def test_the_text_is_shown_when_the_passage_is_gone_or_no_picture_can_be_shown(app):
    app.search.nodes[1].gone = True
    assert "h __ p" in "".join(said(text) for _, text, _ in app._path_lines())
    assert BOOK not in {some.place for some in app._deep}
    app.search.nodes[1].gone, app._originals = False, None
    lines = "".join(said(text) for _, text, _ in app._path_lines())
    assert "h __ p" in lines and "$E = hf$" in lines


def test_the_graph_shows_the_quote_and_opened_the_passage(app):
    app._as_path = False
    app._graph_lines()
    assert {some.quote for some in app._deep if some.place == BOOK} == {QUOTE}
    app._opened = {(0, 0, 1)}
    app._deep = set()
    app._graph_lines()
    assert "" in {some.quote for some in app._deep if some.place == BOOK}


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("so $E = hf$ holds", [("E = hf", True)]),
        ("$x$, $y$", [("x", True), ("y", True)]),
        ("then $$a = b$$ and $c$", [("a = b", False), ("c", True)]),
        ("it costs $5 and $10", []),
        ("from $5-$10 to US$7", []),
        ("$ x$ and $x $", []),
        (r"\$x\$ and $a \$ b$", [(r"a \$ b", True)]),
        ("only one $x", []),
        ("Set $HOME/$USER first", []),
        ("It is $5 for one and 3$ more", []),
        ("export PATH=$HOME/.cargo/bin:$", []),
        ("Type `$a` or `$b`, then $c$", [("c", True)]),
        ("| 5 $US | 10 $US |", []),
        ("($US) (V) (mA) (nV/$)", []),
        ("$[0, 1)$ and $f(g(x))$", [("[0, 1)", True), ("f(g(x))", True)]),
        (r"$\left. x \right)$", [(r"\left. x \right)", True)]),
        ("the $size of the box$ is", []),
        ("$|H|$ divides $|G|$", [("|H|", True), ("|G|", True)]),
        ("so $P(A | B)$", [("P(A | B)", True)]),
        (r"$x \text{ if and only if } y$", [(r"x \text{ if and only if } y", True)]),
        (r"$\int f dx dy$", [(r"\int f dx dy", True)]),
        ("the $x$-axis", [("x", True)]),
    ],
)
def test_formulas_are_known_from_prices(text, found):
    assert [(latex, inside) for _, _, latex, inside in typeset.formulas(text)] == found


def made(app, latex: str, columns: int, rows: int, inside: bool = True) -> Original:
    original = Original(0x345678, columns, rows, "", inside and rows == 1)
    app._originals.made[Formula(latex, 60, inside)] = original
    return original


def test_a_low_formula_stands_in_the_line(app):
    made(app, "E = hf", 7, 1)
    text = "The energy of a photon is $E = hf$. It is $5 and $10."
    app.search.nodes[2].text = text
    shown = app._read(app.search.nodes[2], 60, 60, ["photon is $E = hf$. It"])
    assert isinstance(shown, Text)
    assert shown.cell_len == len(text) - len("$E = hf$") + 7
    assert shown.plain.replace(_SIGN, "").endswith(". It is $5 and $10.")
    console = Console(width=30, file=io.StringIO(), color_system="truecolor")
    lines = shown.wrap(console, 30)
    assert all(line.cell_len <= 30 for line in lines)
    assert [line.plain.count(_SIGN) for line in lines if _SIGN in line.plain] == [7]
    segments = [some for line in console.render_lines(shown) for some in line]
    signs = [some for some in segments if _SIGN in some.text]
    assert signs and all(some.style.color.name == "#345678" for some in signs)
    assert not any(some.style.underline for some in signs)
    assert {some.text.strip() for some in segments if some.style and some.style.underline} == {
        "photon is",
        ". It",
    }


def test_a_tall_formula_stands_alone(app):
    made(app, r"\frac{h}{p}", 4, 2)
    shown = app._typeset(Text(r"It is $\frac{h}{p}$ for each."), 60)
    first, *signs, last = said(shown).splitlines()
    assert (first.rstrip(), last.rstrip()) == ("It is", "for each.")
    assert [line.count(_SIGN) for line in signs] == [4, 4]


def test_a_formula_without_a_picture_stays_as_written(app):
    text = Text(r"It is $\nonsense{$ here")
    assert app._typeset(text, 60).plain == text.plain
    assert Formula(r"\nonsense{", 60, True) in app._formulas


def test_a_short_text_does_not_cut_a_formula():
    text = "word " * 30 + "$a + b + c + d$ and more " * 3
    assert tui._short(text) == ("word " * 30).strip() + " …"


def test_typeset_in_one_row_when_it_fits():
    low = typeset.picture("E = hf", (10, 21), 60, "#ffffff", inside=True)
    tall = typeset.picture(r"\frac{h}{p}", (10, 21), 60, "#ffffff", inside=True)
    assert low.rows == 1 and low.inside
    assert tall.rows > 1 and not tall.inside
    assert not typeset.picture("E = hf", (10, 21), 60, "#ffffff").inside
    assert typeset.picture(r"\nonsense{", (10, 21), 60, "#ffffff", inside=True) is None


def test_originals_keep_quotes_apart(tmp_path, monkeypatch):
    asked = []

    def cut(some, *_):
        asked.extend(some)
        return {it: (3, 1, "") for it in some if it.quote != "lost"}

    monkeypatch.setattr(cuttings, "cut", cut)
    some = Originals(tmp_path, tmp_path, tmp_path, tmp_path, None, (10, 21))
    whole, quote, lost = (Wanted(BOOK, 400, words) for words in ("", QUOTE, "lost"))
    sent = []
    formula = Formula("E = hf", 60, True)
    for _ in range(2):
        some.make([whole, quote, lost], [], [formula, "E = hf"], 60, "#ffffff", sent.append)
    assert len(asked) == 3 and all(it.columns < 400 for it in asked)
    assert some.get(whole).id != some.get(quote).id
    assert some.get(lost) is None
    assert some.get(formula).rows == 1 and some.get("E = hf") != some.get(formula)


def test_a_quote_is_cut_out_on_the_other_computer(tmp_path, monkeypatch):
    seen = []

    def cut(some, *_):
        seen.extend(some)
        return {it: (3, 1, "png") for it in some}

    monkeypatch.setattr(cuttings, "cut", cut)
    settings = tui.config.read(
        {"XDG_CONFIG_HOME": str(tmp_path), "EPISTEGRAPH_HOME": str(tmp_path)}
    )
    there = far.Far("nowhere", "model", command=["false"])

    def ask(ask, **given):
        given = json.loads(json.dumps(given))
        return json.loads(json.dumps(far._answer(settings, object(), ask, **given)))

    monkeypatch.setattr(there, "_ask", ask)
    want = Wanted(Place(BOOK.page + far.FAR * far.PAGES, "Waves", 1), 60, QUOTE)
    assert there.cut([want], (10, 21), "#ffffff") == {want: (3, 1, "png")}
    assert seen == [Wanted(BOOK, 60, QUOTE)]


def test_a_formula_that_needs_its_own_line_gets_it_though_it_is_low(app):
    app._originals.made[Formula("x", 60, True)] = Original(0x345678, 3, 1, "", inside=False)
    assert not isinstance(app._typeset(Text("It is $x$ here."), 60), Text)


@pytest.fixture
def at_once(app, monkeypatch):
    """The app does at once what it does in the background. Returns how often it drew."""
    drawn = []
    monkeypatch.setattr(app, "run_worker", lambda work, **_: work())
    monkeypatch.setattr(app, "call_from_thread", lambda work, *given: work(*given))
    monkeypatch.setattr(type(app), "is_running", True)
    for name in ("_show", "_draw"):
        monkeypatch.setattr(app, name, partial(drawn.append, name))
    return drawn


@pytest.mark.parametrize("is_new", [True, False])
def test_all_pictures_are_asked_for_and_shown_when_they_are_there(app, at_once, is_new):
    asked = []

    def make(places, _, formulas, *__):
        asked.append((places, formulas))
        return is_new

    app._originals.make = make
    app._path_lines()
    app._show_originals()
    ((places, formulas),) = asked
    assert {some.quote for some in places if some.place == BOOK} == {"", QUOTE}
    assert "E = hf" in {some.latex for some in formulas}
    assert at_once == ["_show"] * is_new


def test_the_other_computer_is_asked_again_when_it_was_away(tmp_path, monkeypatch):
    there = far.Far("nowhere", "model", command=["false"])
    calls, is_away = [], True

    def ask(what, **given):
        calls.append(what)
        if is_away:
            raise far.Away("no answer")
        if what == "cut":
            return [[*some, 3, 1, ""] for some in given["places"]]
        return [[*some, 3, 1, ""] for some in given["asked"]]

    monkeypatch.setattr(there, "_ask", ask)
    monkeypatch.setattr(cuttings, "cut_figures", lambda some, *_: {it: (3, 1, "") for it in some})
    some = Originals(tmp_path, tmp_path, tmp_path, tmp_path, there, (10, 21))
    want = Wanted(Place(BOOK.page + far.FAR * far.PAGES, "Waves", 1), 60)
    figures = (4, 60, 20), (far.FAR + 4, 60, 20)

    def make():
        return some.make([want], figures, [], 60, "#ffffff", lambda _: None)

    assert make()  # the figure of this computer
    assert some.get(figures[0]) and not some.get(want) and not some.get(figures[1])
    assert not make()
    is_away = False
    assert make()
    assert some.get(want) and some.get(figures[1])
    many = len(calls)
    assert not make() and len(calls) == many
