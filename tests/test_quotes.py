"""How passages and quotes stand on the screen, with pictures that are made up here."""

import io
import json
from dataclasses import replace

import pytest
from rich.console import Console
from rich.style import Style
from rich.text import Text

from epistegraph import config
from epistegraph.screen import looks, originals, typeset
from epistegraph.screen.originals import _SIGN, Formula, Original, Originals
from epistegraph.screen.reader import Reader
from epistegraph.search.backward import Node
from epistegraph.sources import cuttings, far
from epistegraph.sources.cuttings import Wanted
from epistegraph.sources.passage import Place

BOOK, WIKI = Place(3800053, "Waves", 1), Place(500001, "Photon", 1)
QUOTE = "expressed as L = h __ p (2.3)"

INK = looks.Look.of(looks.NIGHT).inks["ink"]


class Pictures:
    """Stands in for `Originals`: it has the pictures that a test gives it."""

    def __init__(self) -> None:
        self.made = {}

    def get(self, some):
        return self.made.get(some)

    def is_tried(self, some) -> bool:
        return some in self.made

    def drop(self) -> str:
        return ""


@pytest.fixture
def reader(tmp_path):
    settings = config.read({"XDG_CONFIG_HOME": str(tmp_path), "EPISTEGRAPH_HOME": str(tmp_path)})
    made = Reader(settings, looks.Look.of(looks.NIGHT))
    made.originals = Pictures()
    return made


def said(shown, width: int = 160) -> str:
    console = Console(width=width, file=io.StringIO(), color_system=None)
    console.print(shown)
    return console.file.getvalue()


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


def made(reader, latex: str, columns: int, rows: int, inside: bool = True) -> Original:
    original = Original(0x345678, columns, rows, "", inside and rows == 1)
    reader.originals.made[Formula(latex, 60, inside, INK)] = original
    return original


def test_a_low_formula_stands_in_the_line(reader):
    made(reader, "E = hf", 7, 1)
    text = "The energy of a photon is $E = hf$. It is $5 and $10."
    marks = [("photon is $E = hf$. It", Style(underline=True))]
    shown = reader.passage(Node(text, "Photon", WIKI), 60, marks)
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


def test_a_tall_formula_stands_alone(reader):
    made(reader, r"\frac{h}{p}", 4, 2)
    shown = reader._typeset(Text(r"It is $\frac{h}{p}$ for each."), 60, False)
    first, *signs, last = said(shown).splitlines()
    assert (first.rstrip(), last.rstrip()) == ("It is", "for each.")
    assert [line.count(_SIGN) for line in signs] == [4, 4]


def test_a_formula_without_a_picture_stays_as_written(reader):
    text = Text(r"It is $\nonsense{$ here")
    assert reader._typeset(text, 60, False).plain == text.plain
    assert Formula(r"\nonsense{", 60, True, INK) in reader.formulas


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
        return {it: (3, 1, "", ()) for it in some if it.quote != "lost"}

    monkeypatch.setattr(cuttings, "cut", cut)
    some = Originals(tmp_path, tmp_path, tmp_path, tmp_path, None, (10, 21))
    whole, quote, lost = (Wanted(BOOK, 400, words) for words in ("", QUOTE, "lost"))
    sent = []
    formula, alone = Formula("E = hf", 60, True), Formula("E = hf", 60)
    for _ in range(2):
        some.make([whole, quote, lost, formula, alone], "#ffffff", 60, sent.append)
    assert len(asked) == 3 and all(it.columns < 400 for it in asked)
    assert some.get(whole).id != some.get(quote).id
    assert some.get(lost) is None
    assert some.get(formula).rows == 1 and some.get(alone) != some.get(formula)


def test_a_quote_is_cut_out_on_the_other_computer(tmp_path, monkeypatch):
    seen = []

    def cut(some, *_):
        seen.extend(some)
        return {it: (3, 1, "png", (2,)) for it in some}

    monkeypatch.setattr(cuttings, "cut", cut)
    settings = config.read({"XDG_CONFIG_HOME": str(tmp_path), "EPISTEGRAPH_HOME": str(tmp_path)})
    there = far.Far("nowhere", "model", command=["false"])

    def ask(ask, **given):
        given = json.loads(json.dumps(given))
        return json.loads(json.dumps(far._answer(settings, object(), ask, **given)))

    monkeypatch.setattr(there, "_ask", ask)
    want = Wanted(Place(BOOK.page + far.FAR * far.PAGES, "Waves", 1), 60, QUOTE)
    want = replace(want, marks=(("h", "#ff0000", "", ""),))
    assert there.cut([want], (10, 21)) == {want: (3, 1, "png", (2,))}
    assert seen == [replace(want, place=BOOK)]


def test_a_formula_that_needs_its_own_line_gets_it_though_it_is_low(reader):
    reader.originals.made[Formula("x", 60, True, INK)] = Original(0x345678, 3, 1, "", inside=False)
    assert not isinstance(reader._typeset(Text("It is $x$ here."), 60, False), Text)


def test_the_other_computer_is_asked_again_when_it_was_away(tmp_path, monkeypatch):
    there = far.Far("nowhere", "model", command=["false"])
    calls, is_away = [], True

    def ask(what, **given):
        calls.append(what)
        if is_away:
            raise far.Away("no answer")
        if what == "cut":
            return [[n, 3, 1, "", []] for n, _ in enumerate(given["places"])]
        return [[some, [3, 1, "", []]] for some in given["asked"]]

    monkeypatch.setattr(there, "_ask", ask)
    monkeypatch.setattr(
        cuttings, "cut_figures", lambda some, *_: {it: (3, 1, "", ()) for it in some}
    )
    some = Originals(tmp_path, tmp_path, tmp_path, tmp_path, there, (10, 21))
    want = Wanted(Place(BOOK.page + far.FAR * far.PAGES, "Waves", 1), 60)
    figures = (4, 60, 20, False), (far.FAR + 4, 60, 20, False)

    def make():
        return some.make([want, *figures], "#ffffff", 60, lambda _: None)

    assert make()  # the figure of this computer
    assert some.get(figures[0]) and not some.get(want) and not some.get(figures[1])
    assert not make()
    is_away = False
    assert make()
    assert some.get(want) and some.get(figures[1])
    many = len(calls)
    assert not make() and len(calls) == many


def test_pictures_that_were_not_used_for_long_are_given_back(tmp_path, monkeypatch):
    monkeypatch.setattr(originals, "_MOST", 5)
    monkeypatch.setattr(cuttings, "cut", lambda some, *_: {it: (3, 1, "", ()) for it in some})
    some = Originals(tmp_path, tmp_path, tmp_path, tmp_path, None, (10, 21))
    asked, sent = [Wanted(BOOK, columns) for columns in range(20, 32)], []
    for one in asked:
        some.make([asked[0], one], "#ffffff", 60, sent.append)
    assert some.get(asked[0]) and some.get(asked[-1]) and not some.get(asked[1])
    assert sum("a=d" in signs for signs in sent) == len(asked) - 5
