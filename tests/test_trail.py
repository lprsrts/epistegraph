"""What a person has done stays, whatever happens to the sources and in other searches."""

import json
import sqlite3
from dataclasses import asdict

import pytest

from epistegraph.search import trail
from epistegraph.search.backward import Beside, Link, Need, Node, Reasoning, Search
from epistegraph.sources import boxes
from epistegraph.sources.passage import Place
from epistegraph.sources.source import PARAS

PLACE = Place(7, "Rings", 0)
PHOTONS = "Photons collide with electrons on a metal surface and emit them."
OLD = "Every ideal of the ring is finitely generated, by the lemma of Zorn."

LONG = (
    "Every submodule of a free module over a principal ideal domain is free as well, and its rank"
    " is at most that of the whole module. For the proof one takes a finite basis and goes on by"
    " induction over the number of its elements, where the ideal of the last coordinates has one"
    " generator. The same is true without a finite basis, but then the axiom of choice is needed."
)
CIRCUIT = "The circuit in Fig. 8.15(a) is fabricated in a process with a threshold of 0.4 V."
BOX = (
    "| units1 | SI base units |\n| --- | --- |\n| name | Joule |\n"
    "| inunits1 | 1 kg·m²/s² |\n| namedafter | James Prescott Joule |"
)


def load(store, library, number):
    return trail.load(store, library, "me", number)


def write(store, library, number, node, quote, words="so"):
    """Write a reasoning about a passage of a search, with a quote from the same one beside it."""
    search = load(store, library, number)
    search.reasonings.append(Reasoning(node, words, beside=[Beside(words, node, quote)]))
    trail.save(store, search, "me")


def ask_from(store, library, number, node, question="child"):
    """Ask a question about a passage of a search. Return its number."""
    under = load(store, library, number).nodes[node].id
    child = Search(question, full=question, parent=number, under=under)
    trail.save(store, child, "me")
    return child.id


def as_before_numbers(store):
    """Have the reasonings name their passages by place alone, as earlier versions did."""
    with store.db as db:
        for id, packed in db.execute("SELECT id, read_with FROM reasoning").fetchall():
            whole = json.loads(packed)
            for row in whole["beside"] + whole["untouched"]:
                del row["node"]
            db.execute("UPDATE reasoning SET read_with = ? WHERE id = ?", (json.dumps(whole), id))


def words(search):
    return [need.words for node in search.nodes[1:] for need in node.needs]


def test_a_search_comes_back_as_it_was_saved(store, library, keep):
    number = keep("What is an ideal?", PLACE, OLD, ["the lemma of Zorn"], "Every ideal")
    search = load(store, library, number)
    assert search.question == "What is an ideal?"
    assert [node.text for node in search.nodes[1:]] == [OLD]
    assert words(search) == ["the lemma of Zorn"]
    assert search.nodes[0].needs[0].links[0].quote == "Every ideal"
    assert not search.nodes[1].gone


def test_another_search_leaves_the_phrases_when_the_text_has_grown(store, library, keep):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"], "Every ideal")
    keep("second", PLACE, OLD + " This is due to Noether.", ["Noether"])
    search = load(store, library, first)
    assert words(search) == ["the lemma of Zorn"]
    assert not search.nodes[1].gone


def test_phrases_and_quotes_follow_a_corrected_text(store, library, keep):
    old = "Every ideal of the ring is finitely gen erated, by the lem ma of Zorn."
    first = keep("first", PLACE, old, ["the lem ma of Zorn"], "finitely gen erated")
    keep("second", PLACE, OLD)
    search = load(store, library, first)
    assert words(search) == ["the lemma of Zorn"]
    assert search.nodes[0].needs[0].links[0].quote == "finitely generated"


def test_another_passage_at_the_same_place_does_not_take_over(store, library, keep):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"], "Every ideal")
    second = keep("second", PLACE, PHOTONS, ["Photons"])
    search = load(store, library, first)
    assert search.nodes[1].text == OLD
    assert search.nodes[1].gone
    assert words(search) == ["the lemma of Zorn"]
    assert load(store, library, second).nodes[1].text == PHOTONS


def test_what_was_written_and_asked_stays_when_the_text_changes(store, library, keep):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"])
    search = load(store, library, first)
    search.reasonings.append(Reasoning(1, "so it is Noetherian", beside=[Beside("so", 1, "Zorn")]))
    trail.save(store, search, "me")
    under = search.nodes[1].id
    child = keep("child", Place(8, "s", 0), "Something else that is long enough.")
    with store.db as db:
        db.execute("UPDATE search SET parent = ?, under = ? WHERE id = ?", (first, under, child))
    keep("second", PLACE, OLD + " This is due to Noether.")
    search = load(store, library, first)
    assert [(some.node, some.beside[0].node) for some in search.reasonings] == [(1, 1)]
    assert search.further == {1: [(child, "child")]}


def test_a_known_passage_stays_known_only_for_its_text(store, library, keep):
    first = keep("first", PLACE, OLD)
    trail.know(store, "me", load(store, library, first).nodes[1].id, True)
    keep("second", PLACE, PHOTONS)
    assert load(store, library, first).nodes[1].known
    assert not trail.is_known(store, library, "me", PLACE)


def test_a_repair_of_the_sources_moves_phrases_quotes_and_reasoning(store, library, keep):
    old = OLD.replace("lemma", "lem ma")
    number = keep("first", PLACE, old, ["the lem ma of Zorn"], "the lem ma")
    search = load(store, library, number)
    search.reasonings.append(Reasoning(1, "so", beside=[Beside("so", 1, "the lem ma")]))
    trail.save(store, search, "me")
    id = PLACE.page * PARAS
    trail.follow(store, {id: (PLACE.section, old)}, {id: (PLACE.section, OLD)})
    library.texts[PLACE] = OLD
    search = load(store, library, number)
    assert words(search) == ["the lemma of Zorn"]
    assert search.nodes[0].needs[0].links[0].quote == "the lemma"
    (packed,) = store.db.execute("SELECT read_with FROM reasoning").fetchone()
    assert json.loads(packed)["beside"][0]["quote"] == "the lemma"


def test_a_quote_of_a_whole_passage_does_not_grow_with_it(store, library, keep):
    first = keep("first", PLACE, OLD)
    keep("second", PLACE, OLD + " This is due to Noether.")
    assert load(store, library, first).nodes[0].needs[0].links[0].quote == OLD


def test_a_shortened_text_does_not_cut_what_was_kept(store, library, keep):
    old = OLD + " This is due to Emmy Noether, who proved it in Erlangen."
    first = keep("first", PLACE, old, ["the lemma of Zorn", "Emmy Noether"], "due to Emmy Noether")
    write(store, library, first, 1, "proved it in Erlangen")
    child = ask_from(store, library, first, 1)
    keep("second", PLACE, OLD)
    search = load(store, library, first)
    assert [(node.text, node.gone) for node in search.nodes[1:]] == [(old, True)]
    assert words(search) == ["the lemma of Zorn", "Emmy Noether"]
    assert search.nodes[0].needs[0].links[0].quote == "due to Emmy Noether"
    assert search.reasonings[0].beside == [Beside("so", 1, "proved it in Erlangen")]
    assert search.further == {1: [(child, "child")]}


def test_a_removed_page_header_leaves_what_was_saved_about_it(store, library, keep):
    old = f"{LONG[:150]} CHAPTER 3. NOETHER AND ZORN {LONG[150:]}"
    first = keep("first", PLACE, old, ["finite basis", "NOETHER AND ZORN"], "NOETHER AND ZORN")
    write(store, library, first, 1, "CHAPTER 3")
    child = ask_from(store, library, first, 1)
    keep("second", PLACE, LONG)
    search = load(store, library, first)
    assert [(node.text, node.gone) for node in search.nodes[1:]] == [(LONG, False)]
    assert words(search) == ["finite basis", "NOETHER AND ZORN"]
    assert search.nodes[0].needs[0].links[0].quote == "NOETHER AND ZORN"
    assert search.reasonings[0].beside == [Beside("so", 1, "CHAPTER 3")]
    assert search.further == {1: [(child, "child")]}


def test_a_replaced_sentence_does_not_give_its_words_to_a_phrase(store, library, keep):
    first = keep("first", PLACE, OLD, ["by the lemma of Zorn"])
    keep("second", PLACE, OLD.replace("by the lemma of Zorn", "which Krull saw much earlier"))
    assert words(load(store, library, first)) == ["by the lemma of Zorn"]


@pytest.mark.parametrize("numbered", [True, False])
def test_reasoning_and_questions_stay_with_a_passage_that_was_put_aside(
    store, library, keep, numbered
):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"], "Every ideal")
    write(store, library, first, 1, "finitely generated")
    child = ask_from(store, library, first, 1)
    if not numbered:
        as_before_numbers(store)
    second = keep("second", PLACE, PHOTONS)
    write(store, library, second, 1, "Photons collide")
    search = load(store, library, first)
    assert [node.text for node in search.nodes[1:]] == [OLD]
    assert search.nodes[1].gone
    assert (search.reasonings[0].node, search.reasonings[0].beside[0].node) == (1, 1)
    assert search.further == {1: [(child, "child")]}
    assert load(store, library, child).about == OLD
    search = load(store, library, second)
    assert [node.text for node in search.nodes[1:]] == [PHOTONS]
    assert search.reasonings[0].beside[0].node == 1
    assert search.further == {}


@pytest.mark.parametrize("numbered", [True, False])
def test_reasoning_and_questions_follow_a_text_that_has_grown(store, library, keep, numbered):
    first = keep("first", PLACE, OLD.replace("lemma", "lem ma"))
    write(store, library, first, 1, "the lem ma")
    child = ask_from(store, library, first, 1)
    if not numbered:
        as_before_numbers(store)
    keep("second", PLACE, OLD + " This is due to Noether.")
    search = load(store, library, first)
    assert len(search.nodes) == 2
    assert search.reasonings[0].beside == [Beside("so", 1, "the lemma")]
    assert search.further == {1: [(child, "child")]}


def test_a_passage_put_aside_can_be_worked_on(store, library, keep):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"])
    opened = load(store, library, first)  # it is on the screen while the other search runs
    keep("second", PLACE, PHOTONS)
    opened.reasonings.append(Reasoning(1, "so", beside=[Beside("so", 1, "Every ideal")]))
    trail.save(store, opened, "me")
    search = load(store, library, first)
    assert [node.text for node in search.nodes[1:]] == [OLD]
    assert search.reasonings[0].beside[0].node == 1
    place, title = trail.place_of(store, search.nodes[1].id)
    assert (place.page, title) == (PLACE.page, "Book, p. 7")


def test_a_passage_put_aside_comes_back_with_its_text(store, library, keep):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"])
    second = keep("second", PLACE, PHOTONS, ["Photons"])
    third = keep("third", PLACE, OLD)
    search = load(store, library, first)
    assert not search.nodes[1].gone
    assert search.nodes[1].id == load(store, library, third).nodes[1].id
    assert load(store, library, second).nodes[1].gone
    assert words(load(store, library, second)) == ["Photons"]


def test_a_short_passage_is_not_taken_for_a_long_one_with_the_same_letters(store, library, keep):
    short = "Proof of the main theorem in the general case."
    first = keep("first", PLACE, short)
    keep("second", PLACE, " ".join([PHOTONS, "Their energy depends on the frequency alone."] * 5))
    search = load(store, library, first)
    assert (search.nodes[1].text, search.nodes[1].gone) == (short, True)


def test_a_repair_of_the_sources_leaves_a_passage_that_was_put_aside(store, library, keep):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"])
    write(store, library, first, 1, "Every ideal")
    keep("second", PLACE, PHOTONS)
    node = load(store, library, first).nodes[1].id
    wrong = PLACE.page * PARAS - node  # the id that its number below 0 would stand for
    old = {wrong: (PLACE.section, OLD), PLACE.page * PARAS: (PLACE.section, PHOTONS)}
    trail.follow(
        store, old, {id: (section, text + " More.") for id, (section, text) in old.items()}
    )
    search = load(store, library, first)
    assert (search.nodes[1].text, search.nodes[1].gone) == (OLD, True)
    assert search.reasonings[0].beside == [Beside("so", 1, "Every ideal")]


@pytest.mark.parametrize("new", [OLD + " This is due to Noether.", PHOTONS])
def test_phrases_that_all_searches_shared_stay(store, library, keep, new):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"], "Every ideal")
    with store.db as db:  # as an earlier version kept them
        db.execute("UPDATE need SET node = NULL WHERE node = 0")
        db.execute("UPDATE need SET search = NULL WHERE node IS NOT NULL")
    second = keep("second", PLACE, new, ["This is" if "This is" in new else "Photons"])
    search = load(store, library, first)
    assert words(search) == ["the lemma of Zorn"]
    assert search.nodes[1].gone == (new == PHOTONS)
    assert "the lemma of Zorn" not in words(load(store, library, second))


def test_a_lost_passage_is_not_mixed_up_with_the_one_at_its_place(store, library, keep):
    first = keep("first", Place(8, "s", 0), PHOTONS)
    write(store, library, first, 1, "Photons")
    keep("second", PLACE, OLD, ["the lemma of Zorn"])
    lost = {"words": "a", "title": "Book", "quote": "Zebras graze.", "place": asdict(PLACE)}
    with store.db as db:  # an earlier version did not keep the passage, only this piece of it
        packed = json.dumps({"beside": [lost], "untouched": []})
        db.execute("UPDATE reasoning SET read_with = ?", (packed,))
    trail.save(store, load(store, library, first), "me")
    child = ask_from(store, library, first, 2)
    search = load(store, library, first)
    assert (search.nodes[2].text, search.nodes[2].gone) == ("Zebras graze.", True)
    assert search.further == {2: [(child, "child")]}
    assert load(store, library, child).about == "Zebras graze."


def test_a_piece_of_a_passage_does_not_replace_it(store, library, keep):
    """An earlier version kept no passages beside a reasoning, and the other computer is away."""
    first = keep("first", Place(8, "s", 0), PHOTONS)
    write(store, library, first, 1, "Photons")
    beside = [
        {"words": "a", "title": "Book", "quote": some, "place": asdict(PLACE)}
        for some in ("Every ideal of the ring", "by the lemma of Zorn")
    ]
    with store.db as db:
        packed = json.dumps({"beside": beside, "untouched": []})
        db.execute("UPDATE reasoning SET read_with = ?", (packed,))
    library.unsure = lambda place: place not in library.texts
    trail.save(store, load(store, library, first), "me")
    library.texts[PLACE] = OLD
    keep("second", PLACE, OLD, ["the lemma of Zorn"])
    search = load(store, library, first)
    assert {node.text for node in search.nodes[2:]} == {OLD}
    assert not any(node.gone for node in search.nodes)


@pytest.mark.parametrize("new", [OLD + " This is due to Noether.", PHOTONS])
def test_a_save_that_fails_midway_changes_nothing(store, library, keep, new):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"])
    write(store, library, first, 1, "Every ideal")
    as_before_numbers(store)
    before = list(store.db.iterdump())
    search = Search("second", full="second")
    search.nodes[0].needs = [Need("", links=[Link(1, new)])]
    search.nodes.append(Node(new, "Book, p. 7", PLACE, needs=[Need("Noether")]))
    search.reasonings.append(Reasoning(1, "so", beside=[Beside("so", 1, new)]))
    store.db.execute(
        "CREATE TEMP TRIGGER fail BEFORE INSERT ON main.reasoning"
        " BEGIN SELECT RAISE(ABORT, 'the disk is full'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="the disk is full"):
        trail.save(store, search, "me")
    assert list(store.db.iterdump()) == before
    assert (search.id, search.nodes[1].id, search.reasonings[0].at) == (None, None, "")
    store.db.execute("DROP TRIGGER fail")
    trail.save(store, search, "me")
    assert load(store, library, search.id).nodes[1].text == new


def test_the_way_down_to_a_nested_question(store, library, keep):
    asked = [keep("question 0", PLACE, OLD, ["the lemma of Zorn"])]
    under = load(store, library, asked[0]).nodes[1].id
    for depth in range(1, 6):
        text = f"The passage for depth {depth} says something of its own."
        id = keep(f"question {depth}", Place(7 + depth, "s", 0), text)
        with store.db as db:
            db.execute(
                "UPDATE search SET parent = ?, under = ? WHERE id = ?", (asked[-1], under, id)
            )
        under = load(store, library, id).nodes[1].id
        asked.append(id)
    search = load(store, library, asked[-1])
    assert search.thread == [(id, f"question {n}") for n, id in enumerate(asked[:-1])]
    assert search.given == [f"question {n}" for n in range(4, -1, -1)]
    assert search.about == "The passage for depth 4 says something of its own."
    for above, below in zip(asked, asked[1:], strict=False):
        assert [id for id, _ in load(store, library, above).further[1]] == [below]
    assert trail.way(store, asked[0], None) == (["question 0"], "question 0")
    assert trail.way(store, None, None) == ([], "")
    assert trail.thread(store, None) == []


def test_a_search_takes_the_new_passage_beside_the_one_that_is_gone(store, library, keep):
    first = keep("first", PLACE, OLD, ["the lemma of Zorn"])
    new = "Photons collide with electrons on a metal surface and emit them."
    library.texts[PLACE] = new
    search = load(store, library, first)
    assert search.nodes[1].gone
    there = search.put(library.passages([PLACE])[PLACE], "", lambda place: False)
    assert there == 2
    search.nodes[0].needs[0].links.append(Link(there, "Photons collide"))
    need = search.nodes[0].needs[0]
    need.id = None  # written as new, with both links
    trail.save(store, search, "me")
    texts = [(node.text, node.gone) for node in load(store, library, first).nodes[1:]]
    assert (OLD, True) in texts
    assert (new, False) in texts


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (LONG, LONG.replace("module", "mod ule")),
        (LONG.replace("free", "fr-ee"), LONG),
        (LONG, f"{LONG} This was shown by Dedekind."),
        (LONG, f"3.2 Free modules. {LONG}"),
        (LONG.replace("finite", "f¨ınite"), LONG + PHOTONS),
        ("Zorn's lem ma", "Zorn's lemma"),
        (BOX, boxes.readable(BOX)),
    ],
)
def test_a_corrected_or_longer_text_is_the_same_passage(old, new):
    assert old != new
    assert trail._likeness(old, new) > 0


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (f"D 8.40 {CIRCUIT}", f"D 8.41 {CIRCUIT}"),
        (CIRCUIT, CIRCUIT.replace("0.4", "0.5")),
        ("Figure P8.83", "Figure P8.85"),
        (LONG, LONG[: len(LONG) // 2]),
        (LONG, LONG[: len(LONG) * 4 // 5]),
        (LONG, PHOTONS * 6),
        ("Proof of the theorem.", f"The proof of this theorem. {LONG}"),
        (
            "Such an infinite product does converge:",
            f"Such an infinite {LONG} product does converge:",
        ),
        (f"{LONG * 6} {PHOTONS} {PHOTONS}", LONG * 6),
    ],
)
def test_a_neighbour_or_a_cut_text_is_another_passage(old, new):
    assert trail._likeness(old, new) == 0


def test_a_similar_neighbour_does_not_take_over(store, library, keep):
    old, new = f"D 8.40 {CIRCUIT}", f"D 8.41 {CIRCUIT}"
    first = keep("first", PLACE, old, ["a threshold"], "Fig. 8.15(a)")
    trail.know(store, "me", load(store, library, first).nodes[1].id, True)
    keep("second", PLACE, new)
    node = load(store, library, first).nodes[1]
    assert (node.text, node.gone, node.known) == (old, True, True)
    assert not trail.is_known(store, library, "me", PLACE)


def repaired(store, library, old, new):
    """Give the passages of page 7 other texts, by their numbers there, as a repair does."""

    def wordings(some):
        return {7 * PARAS + para: ("Rings", text) for para, text in some.items()}

    trail.follow(store, wordings(old), wordings(new))
    library.texts = {Place(7, "Rings", para): text for para, text in new.items()}


def test_passages_that_shift_into_each_others_places_all_move(store, library, keep):
    old = {0: OLD, 1: PHOTONS, 2: LONG}
    kept = {
        text: keep(text[:9], Place(7, "Rings", para), text, [text[:12]])
        for para, text in old.items()
    }
    as_before = {text: load(store, library, number).nodes[1].id for text, number in kept.items()}
    for text, number in kept.items():
        write(store, library, number, 1, text[:15])
    as_before_numbers(store)
    repaired(store, library, old, {0: "A new heading.", 1: OLD, 2: PHOTONS, 3: LONG})
    for para, (text, number) in enumerate(kept.items(), 1):
        search = load(store, library, number)
        (node,) = search.nodes[1:]
        assert (node.id, node.place.para) == (as_before[text], para)
        assert (node.text, node.gone) == (text, False)
        assert words(search) == [text[:12]]
        assert search.reasonings[0].beside == [Beside("so", 1, text[:15])]


def test_two_passages_can_change_places(store, library, keep):
    first = keep("first", PLACE, OLD)
    second = keep("second", Place(7, "Rings", 1), PHOTONS)
    repaired(store, library, {0: OLD, 1: PHOTONS}, {0: PHOTONS, 1: OLD})
    places = [load(store, library, some).nodes[1].place.para for some in (first, second)]
    assert places == [1, 0]


def test_a_lost_passage_makes_room_for_one_that_moves(store, library, keep):
    lost = keep("lost", PLACE, PHOTONS, ["Photons"])  # not in the map as it was kept
    write(store, library, lost, 1, "Photons collide")
    as_before_numbers(store)
    moves = keep("moves", Place(7, "Rings", 1), OLD)
    repaired(store, library, {0: LONG, 1: OLD}, {0: OLD})
    node = load(store, library, moves).nodes[1]
    assert (node.text, node.place, node.gone) == (OLD, PLACE, False)
    search = load(store, library, lost)
    assert [(node.text, node.gone) for node in search.nodes[1:]] == [(PHOTONS, True)]
    assert words(search) == ["Photons"]
    assert search.reasonings[0].beside == [Beside("so", 1, "Photons collide")]


def test_two_passages_that_became_one_both_stay(store, library, keep):
    first = keep("first", PLACE, OLD)
    second = keep("second", Place(7, "Rings", 1), PHOTONS)
    both = f"{OLD} {PHOTONS}"
    repaired(store, library, {0: OLD, 1: PHOTONS}, {0: both})
    nodes = [load(store, library, some).nodes[1] for some in (first, second)]
    assert sorted((node.text, node.gone) for node in nodes) == sorted(
        [(both, False), (PHOTONS, True)]
    )


def test_a_passage_that_has_its_place_already_keeps_it(store, library, keep):
    moves = keep("moves", PLACE, OLD, ["Every ideal"])
    stands = keep("stands", Place(7, "Rings", 1), OLD, ["Zorn"])
    repaired(store, library, {0: OLD, 1: PHOTONS}, {0: LONG, 1: OLD})
    assert not load(store, library, stands).nodes[1].gone
    search = load(store, library, moves)
    assert (search.nodes[1].text, words(search)) == (OLD, ["Every ideal"])


def test_the_same_text_elsewhere_on_the_page_decides(store, library, keep):
    number = keep("first", PLACE, LONG)
    repaired(store, library, {0: LONG}, {0: LONG.replace("module", "mod ule"), 5: LONG})
    assert load(store, library, number).nodes[1].place.para == 5


@pytest.mark.parametrize(
    ("old", "phrase", "new", "after"),
    [
        (OLD.replace("lemma", "lem ma"), "lem ma of Zorn", OLD, "lemma of Zorn"),
        (BOX, "James Prescott Joule", boxes.readable(BOX), "James Prescott Joule"),
    ],
)
def test_a_text_that_changed_on_the_other_computer_is_taken_on_load(
    store, library, keep, old, phrase, new, after
):
    first = keep("first", PLACE, old, [phrase], phrase)
    write(store, library, first, 1, phrase)
    child = ask_from(store, library, first, 1)
    other = keep("other", PLACE, old, [phrase])
    library.texts[PLACE] = new
    before = list(store.db.iterdump())

    def check(search):
        assert [(node.text, node.gone) for node in search.nodes[1:]] == [(new, False)]
        assert words(search) == [after]
        assert search.nodes[0].needs[0].links[0].quote == after
        assert search.reasonings[0].beside == [Beside("so", 1, after)]
        assert search.further == {1: [(child, "child")]}

    search = load(store, library, first)
    check(search)
    assert list(store.db.iterdump()) == before
    trail.save(store, search, "me")
    assert store.db.execute("SELECT text FROM node").fetchall() == [(new,)]
    assert store.db.execute("SELECT DISTINCT words FROM need WHERE node > 0").fetchall() == [
        (after,)
    ]
    check(load(store, library, first))
    assert words(load(store, library, other)) == [after]
    saved = list(store.db.iterdump())
    trail.save(store, search, "me")
    assert list(store.db.iterdump()) == saved


def test_what_is_added_to_an_open_search_takes_the_words_of_the_store(store, library, keep):
    old = "Every ideal of the ring is finitely gen erated, by the lem ma of Zorn."
    first = keep("first", PLACE, old, ["the lem ma of Zorn"])
    opened = load(store, library, first)
    keep("second", PLACE, OLD)
    opened.reasonings.append(Reasoning(1, "so", beside=[Beside("so", 1, "the lem ma")]))
    opened.nodes[1].needs.append(Need("finitely gen erated"))
    trail.save(store, opened, "me")
    assert store.db.execute("SELECT text FROM node").fetchall() == [(OLD,)]
    search = load(store, library, first)
    assert words(search) == ["the lemma of Zorn", "finitely generated"]
    assert search.reasonings[0].beside == [Beside("so", 1, "the lemma")]


def test_a_passage_says_its_kind_when_the_source_has_it(store, library, keep):
    first = keep("first", PLACE, "def zorn(chain): return max(chain)")
    library.kinds[PLACE] = "code"
    assert load(store, library, first).nodes[1].kind == "code"
    library.texts[PLACE] = PHOTONS
    assert load(store, library, first).nodes[1].kind == ""
