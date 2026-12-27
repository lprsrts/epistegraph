"""A search follows what its passages rest on, until the sources have nothing new to give."""

from dataclasses import replace

import pytest

from epistegraph.models.reading import Unreadable
from epistegraph.search.backward import Need, Search, Searcher, _above


def searcher(model, keep=lambda search: None):
    return Searcher(
        model.ask, model.find, lambda *_: [], lambda place: False, lambda *_: None, keep
    )


def run(model, keep=lambda search: None):
    search = Search("Why?")
    searcher(model, keep).run(search)
    return search


def pages(search, nodes):
    return [search.nodes[i].place.page for i in nodes]


def circle(many):
    """A book in which every passage rests on three others, and the last ones on the first."""
    return {i: tuple(some % many for some in (2 * i + 1, 2 * i + 2, i + 7)) for i in range(many)}


def test_a_search_goes_on_until_nothing_new_turns_up(model_of):
    model = model_of({i: (i + 1,) for i in range(30)} | {30: ()})
    search = run(model)
    assert pages(search, search.path()) == list(range(30, -1, -1))
    assert model.looked == list(range(1, 31))
    assert search.open() == []
    assert search.note == ""


def test_a_search_ends_when_the_sources_go_round_in_circles(model_of):
    model = model_of(circle(40))
    search = run(model)
    assert sorted(pages(search, search.path())) == list(range(40))
    assert all(need.looked for node in search.nodes for need in node.needs)


def test_a_passage_never_rests_on_itself(model_of):
    search = run(model_of({0: (1, 0), 1: (2,), 2: (0, 1)}))

    def below(node, above):
        for need in search.nodes[node].needs:
            for link in need.links:
                assert link.node not in above
                below(link.node, {*above, link.node})

    below(0, {0})
    assert pages(search, search.path()) == [2, 1, 0]
    left = [(search.nodes[node].place.page, need.words) for node, need in search.open()]
    assert sorted(left) == [(0, "term0x"), (2, "term0x"), (2, "term1x")]


def test_a_rejected_choice_stays_out_and_is_not_looked_for_again(model_of):
    model = model_of({0: (1, 2), 1: (), 2: (3,), 3: ()})
    model.rejects = {2}
    search = run(model)
    assert pages(search, search.path()) == [1, 0]
    assert [(need.words, need.looked) for _, need in search.open()] == [("term2x", True)]
    assert model.looked == [1, 2]


def test_an_answer_without_json_is_asked_for_once_more(model_of):
    model = model_of({0: ()})
    model.unreadable = lambda call: call == 1
    search = run(model)
    assert search.found
    assert "I cannot say that." in model.prompts[1]


def test_one_round_without_an_answer_does_not_end_the_search(model_of):
    rests = {0: (1, 2, 3), 1: (4, 5, 6), 2: (7, 8, 9), 3: (10, 11, 12)}
    model = model_of(rests | dict.fromkeys(range(4, 13), ()))
    model.unreadable = lambda call: call in (5, 6)  # the round with the phrases 4 to 9
    search = run(model)
    assert sorted(pages(search, search.path())) == [0, 1, 2, 3, 10, 11, 12]
    assert search.note == "The model gave no answer for 6 phrases."


def test_rounds_without_an_answer_end_the_search_and_keep_what_was_found(model_of):
    model = model_of(circle(40))
    model.unreadable = lambda call: call > 6
    search = run(model)
    assert len(pages(search, search.path())) == 10
    assert len(model.prompts) == 6 + 2 * 2  # two rounds, each asked twice
    assert search.note == "The model gave no answer for 12 phrases."


def test_a_question_without_any_answer_is_an_error(model_of):
    model = model_of({0: ()})
    model.unreadable = lambda call: True
    with pytest.raises(Unreadable):
        run(model)


def test_stopping_keeps_the_rounds_before(model_of):
    rounds = []

    def keep(search):
        rounds.append(len(search.path()))
        if len(rounds) == 3:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run(model_of({i: (i + 1,) for i in range(30)} | {30: ()}), keep)
    assert rounds == [1, 2, 3]


def test_weigh_puts_passages_beside_the_words(model_of):
    model = model_of({0: (1,), 1: (), 5: (), 6: ()})
    kept = []
    search = run(model)
    made = searcher(model, kept.append).weigh(search, 1, "I think term5x gives it.")
    assert search.reasonings == [made]
    assert (made.node, made.text) == (1, "I think term5x gives it.")
    (piece,) = made.beside
    assert (piece.words, piece.quote) == ("term5x", "Passage number5x says")
    assert pages(search, [piece.node]) == [5]
    assert sorted(pages(search, made.untouched)) == [0, 1]
    assert search.beside() == [piece.node]
    assert kept == [search]
    again = searcher(model).weigh(search, piece.node, "And that is term6x, not term5x.")
    assert pages(search, [some.node for some in again.beside]) == [6, 5]
    assert "It stands beside what they wrote: “term5x”" in model.prompts[-1]


def test_a_claim_without_a_passage_is_kept(model_of):
    model = model_of({0: ()})
    search = run(model)
    made = searcher(model).weigh(search, 0, "This is so by magic.")
    assert [(some.words, some.node) for some in made.beside] == [("This is so by magic.", None)]


def test_a_passage_never_rests_on_its_own_text_from_before(model_of):
    """The old and the new text of a passage are two nodes, until the store makes them one."""
    model = model_of({0: (1,), 1: (0,)})
    search = run(model)
    zero, one = (next(i for i in search.path() if pages(search, [i]) == [n]) for n in (0, 1))
    search.nodes[zero].gone = True
    (circle,) = search.nodes[one].needs
    searcher(model).look(search, [(one, circle)])
    assert circle.links == []


def test_what_rests_on_the_old_text_rests_on_the_new_one(model_of):
    model = model_of({0: (1,), 1: ()})
    search = run(model)
    zero = next(i for i in search.path() if pages(search, [i]) == [0])
    one = next(i for i in search.path() if pages(search, [i]) == [1])
    search.nodes[one].gone = True
    new = search.put(model.passages[1], "", lambda place: False)
    assert new != one
    need = Need("term0x")
    search.nodes[new].needs.append(need)
    searcher(model).look(search, [(new, need)])
    assert zero in _above(search, new)
    assert need.links == []


def test_a_passage_brings_its_kind(model_of):
    model = model_of({0: ()})
    model.passages[0] = replace(model.passages[0], kind="code")
    assert [node.kind for node in run(model).nodes] == ["", "code"]
