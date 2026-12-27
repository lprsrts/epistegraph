"""The boxes of Wikipedia articles say what a reader of the article sees there."""

import json
import sqlite3
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy
import pytest

from epistegraph.search import trail
from epistegraph.search.backward import Node, Search
from epistegraph.sources import boxes, intake, source
from epistegraph.sources.passage import Place


def table(*rows):
    head, *rest = (f"| {name} | {said} |" for name, said in rows)
    return "\n".join([head, "| --- | --- |", *rest])


def said(*rows):
    made = boxes.readable(table(*rows)).split("\n")
    return [tuple(line.strip("| ").split(" | ", 1)) for line in made[:1] + made[2:]]


NAME = ("name", "Some")


@pytest.mark.parametrize(
    ("rows", "wanted"),
    [
        ([("units1", "CGS units"), ("inunits1", "1 erg")], [("CGS units", "1 erg")]),
        ([("inunits1", "1 erg"), ("units1", "CGS units")], [("CGS units", "1 erg")]),
        ([("subdivision type", "Country"), ("subdivision name", "Peru")], [("Country", "Peru")]),
        ([("subdivision type1", "Region"), ("caption", "Here")], [("Caption", "Here")]),
        ([("blank1 name", "Climate"), ("blank1 info", "Cfb")], [("Climate", "Cfb")]),
        (
            [("years1", "1987-1993"), ("clubs1", "Napoli"), ("caps1", "1"), ("goals1", "(73)")],
            [("Club", "Napoli, 1987-1993, 1 match, 73 goals")],
        ),
        ([("area total km2", "16,410.5")], [("Area total", "16,410.5 km²")]),
        ([("area total sq mi", "6,336")], [("Area total", "6,336 sq mi")]),
        ([("population density km2", "101.5")], [("Population density", "101.5/km²")]),
        ([("population density km2", "about 100")], [("Population density", "about 100")]),
        ([("birth_date", "1859-12-15")], [("Birth date", "1859-12-15")]),
        ([("term start2", "2012")], [("Term start", "2012")]),
        ([("namedafter", "James Joule")], [("Named after", "James Joule")]),
        ([("population total", "270871")], [("Population total", "270871")]),
        ([("postal code", "101200"), ("body1", "000000")], [("Postal code", "101200")]),
        (
            [("body", "FFFFFF"), ("shorts", "#fff"), ("next title", "Abacab")],
            [("Next title", "Abacab")],
        ),
        (
            [("t", "龍眼"), ("s", "龙眼"), ("p", "lóngyǎn")],
            [
                ("Traditional Chinese", "龍眼"),
                ("Simplified Chinese", "龙眼"),
                ("Pinyin", "lóngyǎn"),
            ],
        ),
        ([("p", "12"), ("l", "3")], [("P", "12"), ("L", "3")]),
        (
            [
                (
                    "module",
                    r"\| embed \| yes \| \| --- \| --- \| \| genre \| K-pop \| \| label \| EMI \|",
                )
            ],
            [("Genre", "K-pop"), ("Label", "EMI")],
        ),
        (
            [
                (
                    "successor",
                    r"Ann \| child \| yes \| \| --- \| --- \| \| years_active \| 2007- \|",
                ),
                ("party", "Labour"),
            ],
            [("Successor", "Ann"), ("Years active", "2007-"), ("Party", "Labour")],
        ),
        (
            [("size", r"\| a \| b \| c \| \| --- \| --- \| --- \| \| 1 \| 2 \| 3 \|")],
            [("Size", "a b c 1 2 3")],
        ),
        ([("symbol", r"\|x\| or \| y")], [("Symbol", r"\|x\| or \| y")]),
        ([("label", "Pogue Mahone")], [("Label", "Pogue Mahone")]),
        ([("next title", "Wrecking Ball")], [("Next title", "Wrecking Ball")]),
    ],
)
def test_names_of_the_program_become_labels(rows, wanted):
    assert said(NAME, *rows) == [("Name", "Some"), *wanted]


def test_pictures_sizes_and_colours_go_and_what_is_said_stays():
    rows = [
        ("image skyline", "Beijing montage 1.png"),
        ("seal size", "100x80px"),
        ("mapsize", "270"),
        ("leftarm1", "0C3A9D"),
        ("pushpin label position", "right"),
        ("spouse", ""),
        ("basin size", "24011 km²"),
        ("body", "the National Assembly"),
        ("size", "13 inches"),
    ]
    assert said(NAME, *rows)[1:] == [
        ("Basin size", "24011 km²"),
        ("Body", "the National Assembly"),
        ("Size", "13 inches"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Joule is a unit.",
        table(("one", "uno"), ("child", "niño"), ("size", "talla")),
        table(("Name", "Joule"), ("Symbol", "J")),
        "| name | a | b |\n| --- | --- | --- |\n| title | c | d |",
        table(("fetchwikidata", "ALL")),
        "| name | Joule |\n| symbol | J |\n| title | x |",
    ],
)
def test_other_texts_stay(text):
    assert boxes.readable(text) == text


def test_a_second_time_changes_nothing():
    once = boxes.readable(table(NAME, ("units1", "kcal"), ("inunits1", "2"), ("fullname", "x")))
    assert boxes.readable(once) == once


def wiki(kind="wiki"):
    """A source with a text, a box and a text, read by an earlier version."""
    card = source.Card(
        id=1, name="Wiki", title="Wiki", author="", year=None, language="en", file="w.xml",
        kind=kind, pages=1, sha256="0" * 64, reader="docling", read="2026-01-01T00:00:00+00:00",
    )  # fmt: skip
    texts = [("text", "Before the box."), ("table", table(NAME, ("fullname", "Some One")))]
    blocks = [source.Block(1, some, text) for some, text in [*texts, ("text", "After it.")]]
    return source.Source(card, tuple(blocks))


def test_a_map_of_an_earlier_version_is_known_and_keeps_its_places(tmp_path):
    path = tmp_path / "map.sqlite"
    old = wiki()
    source.build([old], path)
    assert source.split_before(path) == set()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE meta SET value = '2' WHERE key = 'rules of 1'")
    assert source.split_before(path) == {1}
    before = source.wordings(path, 1)
    blocks = [source.with_other(block, text=boxes.readable(block.text)) for block in old.blocks]
    source.replace([source.Source(old.card, tuple(blocks))], path)
    after = source.wordings(path, 1)
    assert source.split_before(path) == set()
    assert before.keys() == after.keys()
    changed = [id for id in before if before[id] != after[id]]
    assert [after[id][1] for id in changed] == [
        "| Name | Some |\n| --- | --- |\n| Full name | Some One |"
    ]


def test_a_pdf_that_was_split_by_the_last_version_is_not_split_again(tmp_path):
    source.build([wiki("pdf")], tmp_path / "map.sqlite")
    with sqlite3.connect(tmp_path / "map.sqlite") as db:
        assert db.execute("SELECT value FROM meta WHERE key = 'rules of 1'").fetchone() == ("2",)
        assert source.is_split_now(db, 1)


@pytest.mark.parametrize(("kind", "label"), [("wiki", "| Name |"), ("text", "| name |")])
def test_only_a_wiki_is_loaded_with_readable_boxes(tmp_path, kind, label):
    old = wiki(kind)
    (tmp_path / "card.json").write_text(json.dumps(asdict(old.card)))
    lines = (json.dumps({"page": 1, "kind": some.kind, "text": some.text}) for some in old.blocks)
    (tmp_path / "blocks.jsonl").write_text("\n".join(lines))
    loaded = source.load(tmp_path).blocks
    assert loaded[1].text.startswith(label)
    assert [loaded[0].text, loaded[2].text] == ["Before the box.", "After it."]


def test_what_was_kept_follows_also_when_splitting_stops_midway(tmp_path, store, monkeypatch):
    first = wiki()
    sources = [first, source.Source(replace(first.card, id=2, name="Two"), first.blocks)]
    for some in sources:
        folder = tmp_path / str(some.card.id)
        folder.mkdir()
        (folder / "card.json").write_text(json.dumps(asdict(some.card)))
        lines = ({"page": 1, "kind": one.kind, "text": one.text} for one in some.blocks)
        (folder / "blocks.jsonl").write_text("\n".join(map(json.dumps, lines)))
    settings = SimpleNamespace(map=tmp_path / "map.sqlite", state=tmp_path / "state.sqlite")
    source.build(sources, settings.map)
    vector = numpy.ones(4, numpy.float32) / 2
    source.vectors(settings.map, lambda texts: numpy.stack([vector] * len(texts)))
    (id, (section, text)) = next(
        (id, some) for id, some in source.wordings(settings.map, 1).items() if "|" in some[1]
    )
    kept = Search("Who?", full="Who?")
    kept.nodes.append(Node(text, "Wiki", Place(id // 1000, section, id % 1000)))
    trail.save(store, kept, "me")

    put = source.replace

    def stop(some, *args, **more):
        if some[0].card.id == 2:
            raise KeyboardInterrupt
        return put(some, *args, **more)

    monkeypatch.setattr(source, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        intake._split_again(settings, [tmp_path / "1", tmp_path / "2"], print)
    texts = [some for (some,) in store.db.execute("SELECT text FROM node")]
    assert texts == [source.wordings(settings.map, 1)[id][1]]
    assert "| Full name | Some One |" in texts[0]
    made = source.vectors(settings.map, lambda texts: numpy.stack([vector] * len(texts)))
    assert made == 1  # only the box that has another text now
