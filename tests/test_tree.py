"""All questions are one tree, and reading on goes through it without getting lost."""

import random
import re

import pytest

from epistegraph.search import trail
from epistegraph.search.backward import Beside, Link, Need, Node, Reasoning, Search, Searcher
from epistegraph.search.tree import NEAR, TOP, Spot, Tree, Way
from epistegraph.sources.passage import Place


def search_of(number, question, rests, words=None):
    """A search with a passage for each key of `rests`, which names those that each rests on. The
    question is 0. `words` are phrases that no passage gives, by the passage they are in.
    """
    search = Search(question, id=number)
    for page in list(rests)[1:]:
        named = " and ".join(f"term {to}" for to in rests[page])
        gaps = " ".join((words or {}).get(page, ()))
        place = Place(page, "s", 1)
        search.nodes.append(
            Node(
                f"Text {page} on {named}. {gaps}", f"Book, p. {page}", place, id=number * 100 + page
            )
        )
    at = {page: n for n, page in enumerate(rests)}
    for page, others in rests.items():
        search.nodes[at[page]].needs = [
            Need(f"term {to}", links=[Link(at[to], f"Text {to}")]) for to in others
        ] + [Need(some) for some in (words or {}).get(page, ())]
    return search


@pytest.fixture
def tree():
    """A question on three passages in a row, the first of which has a second phrase."""
    tree = Tree()
    question = "What are term 1 and term 5?"
    rests = {0: (1, 5), 1: (2, 6), 2: (3,), 3: (4,), 4: (), 5: (), 6: ()}
    tree.put(search_of(1, question, rests, {2: ["a gap"]}))
    tree.roots = [1]
    return tree


def way_in(tree, key=1):
    way = Way(tree)
    way.go(tree.route(key))
    return way


def page(way):
    node = way.tree.node(way.here)
    return node.place.page if node else 0


def test_reading_on_goes_three_texts_deep_and_then_to_what_is_left_above(tree):
    way = way_in(tree)
    read = []
    while way.read_on():
        read.append(page(way))
        assert len(way.spots) - 1 - way.question <= NEAR
    assert read == [1, 2, 3, 6, 5]  # not 4, which is one deeper
    assert way.here.kind == "question"


def test_what_the_person_enters_can_be_read_on_from_further_down(tree):
    way = way_in(tree)
    for _ in range(3):
        way.read_on()
    way.enter(way.chosen())
    assert page(way) == 4
    way.back()
    assert page(way) == 3


def test_known_passages_are_not_read_again(tree):
    tree.know(Spot("passage", 1, 1), True)
    way = way_in(tree)
    way.read_on()
    assert page(way) == 5


def test_a_text_that_stands_above_is_gone_back_to(tree):
    search = tree.searches[1]
    search.nodes[3].needs = [Need("term 3", links=[Link(1, "Text 1")])]
    way = way_in(tree)
    for _ in range(3):
        way.enter(way.chosen())
    assert way.position(way.chosen().to) == 2
    way.enter(way.chosen())
    assert (page(way), len(way.spots)) == (1, 3)


def test_the_chosen_words_stay_when_others_come(tree):
    way = way_in(tree)
    way.step(1)
    before = way.chosen()
    tree.searches[1].nodes[0].needs.insert(0, Need("What", links=[Link(6, "Text 6")]))
    assert way.chosen() == before
    assert way.at(way.here) == 2


def test_a_gap_that_is_filled_stays_chosen(tree):
    way = way_in(tree)
    way.enter(way.chosen())
    way.enter(way.chosen())
    way.step(1)
    gap = way.chosen()
    assert gap.is_gap and gap.words == "a gap"
    gap.need.links.append(Link(6, "Text 6"))
    assert way.chosen().to == Spot("passage", 1, 6)


def test_a_question_hangs_below_its_passage_before_and_after_it_is_kept(tree):
    above = Spot("passage", 1, 2)
    asked = tree.ask("And why?", above)
    assert tree.branches(above)[-1].to == asked
    assert tree.text(asked) == "And why?"
    new = search_of(2, "And why?", {0: (9,), 9: ()})
    new.parent, new.under, new.thread = 1, 102, [(1, "What?")]
    tree.grow(asked.search, new)
    assert [some.to for some in tree.branches(above)].count(asked) == 1
    assert tree.key(2) == asked.search
    spots = tree.route(asked.search, 1)
    assert spots[0] == TOP and above in spots and spots[-1] == Spot("passage", asked.search, 1)


def test_a_question_at_the_top_comes_first(tree):
    asked = tree.ask("New?", TOP)
    assert tree.branches(TOP)[0].to == asked
    tree.grow(asked.search, search_of(2, "New?", {0: ()}))
    assert [some.to.search for some in tree.branches(TOP)] == [asked.search, 1]


def test_a_question_that_came_to_nothing_is_gone(tree):
    asked = tree.ask("New?", TOP)
    tree.drop(asked)
    assert [some.to.search for some in tree.branches(TOP)] == [1]


def test_a_passage_has_the_words_that_a_question_about_it_found(tree):
    other = search_of(2, "Why?", {0: (1,), 1: (8,), 8: ()})
    other.nodes[1].text = tree.searches[1].nodes[1].text = "Text 1 on term 2, term 6 and term 8."
    tree.searches[1].further[1] = [(2, "Why?")]
    tree.put(other)
    some = tree.branches(Spot("passage", 1, 1))
    assert [one.words for one in some] == ["term 2", "term 6", "term 8", ""]
    assert tree.name(Spot("passage", 1, 1)) == tree.name(Spot("passage", 2, 1))


def test_a_reasoning_leads_to_what_stands_beside_it_and_what_it_leaves_out(tree):
    written = tree.write("It is so. Perhaps.", Spot("question", 1))
    assert tree.text(written) == "It is so. Perhaps."
    beside = [Beside("It is so", 2, "Text 2"), Beside("Perhaps")]
    tree.searches[1].reasonings.append(Reasoning(0, "It is so. Perhaps.", "now", beside, [3]))
    tree.drop(written)
    assert tree.text(written) == "It is so. Perhaps."
    first, gap, unused = tree.branches(written)
    assert first.to == Spot("passage", 1, 2)
    assert gap.is_gap and gap.looked and gap.need is None
    assert unused.unused


def test_any_keys_keep_the_way_whole():
    """No text stands twice on the way, each is a branch of the one above, and reading on ends."""
    chance = random.Random(4)
    for _ in range(20):
        rests = {0: (1, 2, 3)}
        rests |= {n: tuple(chance.sample(range(1, 40), chance.randrange(4))) for n in range(1, 40)}
        tree = Tree()
        tree.put(search_of(1, "What are term 1, term 2 and term 3?", rests))
        tree.roots = [1]
        way = way_in(tree)
        for _ in range(200):
            do = chance.choice("enter back step step on on".split())
            if do == "enter" and (some := way.chosen()):
                way.enter(some)
            elif do == "back":
                way.back()
            elif do == "step":
                way.step(chance.choice((-1, 1)))
            elif do == "on" and way.question is not None:
                way.read_on()
            names = [tree.name(spot) for spot in way.spots]
            assert len(names) == len(set(names))
            for above, spot in zip(way.spots, way.spots[1:], strict=False):
                assert way.chosen(above).to == spot
        way.go(tree.route(1))
        assert not all(way.read_on() for _ in range(len(rests)))


def test_what_is_open_is_found_without_the_sources(store, library, keep):
    first = keep("Why?", Place(1, "s", 1), "It rests on heat and on work.", ["heat", "work"])
    second = keep("How?", Place(2, "s", 1), "It rests on time.", ["time"])
    trail.know(store, "me", 1, True)
    found = trail.left(store, "me")
    assert [(some.search, some.words) for some in found] == [
        (second, ""),
        (second, "time"),
        (first, ""),
    ]
    assert found[1].title == "Book, p. 2" and found[1].looked


def test_reading_goes_down_first_and_then_to_the_next_beside_it(model_of):
    """The model puts the passages of the question in order. Below each, its words lead on."""
    model = model_of({0: (), 3: (4,), 1: (), 2: (), 4: ()})
    answer = model._answer

    def answered(prompt):
        said = answer(prompt)
        if "steps" in said:
            listed = re.findall(r"^\[(\d+)\] \(Book, p\. (\d+)\)", prompt, re.M)
            at = {int(page): int(n) for n, page in listed}
            said["steps"] = [{**model._choice(i, at[i]), "for": [0]} for i in (3, 1, 2)]
        return said

    model._answer = answered
    find = model.find
    model.find = lambda search, asked, wanted, n: (
        [model.passages[i] for i in (1, 2, 3)] if asked else find(search, asked, wanted, n)
    )
    search = Search("Why?")
    Searcher(
        model.ask, model.find, lambda *_: [], lambda _: False, lambda *_: None, lambda _: None
    ).run(search)
    search.id = 1
    tree = Tree()
    tree.put(search)
    way = Way(tree)
    way.go([TOP, Spot("question", 1)])
    read = []
    while way.read_on():
        read.append(search.nodes[way.here.at].place.page)
    assert read == [3, 4, 1, 2]
