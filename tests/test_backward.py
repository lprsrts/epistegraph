"""A search follows what its passages rest on, until the sources have nothing new to give."""

from dataclasses import replace

import pytest

from epistegraph.models.reading import NoRoom, Unreadable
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


def test_phrases_without_an_answer_are_asked_for_in_smaller_rounds(model_of):
    rests = {0: (1, 2, 3), 1: (4, 5, 6), 2: (7, 8, 9), 3: (10, 11, 12)}
    model = model_of(rests | dict.fromkeys(range(4, 13), ()))
    model.unreadable = lambda call: call in (5, 6)  # the round with the phrases 4 to 9
    search = run(model)
    assert sorted(pages(search, search.path())) == list(range(13))
    assert search.note == ""


def test_rounds_without_an_answer_end_the_search_and_keep_what_was_found(model_of):
    model = model_of(circle(40))
    model.unreadable = lambda call: call > 6
    search = run(model)
    assert len(pages(search, search.path())) == 10
    # Each asked twice: a round with 6 phrases, with 3 and with 1, and the round after it with 1.
    assert len(model.prompts) == 6 + 4 * 2
    left = [need for _, need in search.open() if not need.looked]
    assert search.note == f"The model gave no answer for {len(left)} phrases."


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


def test_a_passage_that_the_model_names_again_is_judged_once(model_of):
    model = model_of({0: ()})
    answer = model._answer

    def answered(prompt):
        said = answer(prompt)
        return said | {"steps": said["steps"] * 6} if "steps" in said else said

    model._answer = answered
    search = run(model)
    (judged,) = [prompt for prompt in model.prompts if "Judge each choice" in prompt]
    assert "Choice 1." in judged and "Choice 2." not in judged
    assert pages(search, search.path()) == [0]


def small(model, most):
    """Let the model refuse every prompt that is longer than `most` characters."""
    answer, model.refused = model.ask, 0

    def ask(prompt):
        if len(prompt) > most:
            model.refused += 1
            raise NoRoom
        return answer(prompt)

    model.ask = ask
    return model


def test_a_model_with_little_room_finds_the_same(model_of):
    wide = model_of({0: tuple(range(1, 7))} | {i: () for i in range(1, 7)})
    everything = run(wide)
    longest = max(wide.prompts, key=len)
    assert "=== Phrase 2" in longest
    model = small(model_of(wide.rests), len(longest) - 1)
    search = run(model)
    assert pages(search, search.path()) == pages(everything, everything.path())
    assert 0 < model.refused <= 3  # it learns, and does not ask in vain every time
    assert search.note == ""


def test_long_passages_are_cut_for_a_model_with_little_room(model_of):
    model = model_of({i: () for i in range(20)})
    for passage in model.passages.values():
        object.__setattr__(passage, "text", passage.text + " And more." * 150)
    model.find = lambda *_: list(model.passages.values())
    search = run(small(model, 12000))
    assert pages(search, search.path()) == [0]


def test_a_model_without_room_says_what_to_do(model_of):
    with pytest.raises(NoRoom, match="larger context"):
        run(small(model_of({0: ()}), 500))


def test_a_choice_that_cannot_be_judged_does_not_lose_the_others(model_of):
    model = model_of({0: (1, 2, 3), 1: (), 2: (), 3: ()})
    answer = model.ask

    def ask(prompt):
        said = answer(prompt)
        return "Hm." if "Judge each" in prompt and "Passage (Book, p. 2):" in prompt else said

    model.ask = ask
    search = run(model)
    assert pages(search, search.path()) == [1, 3, 0]
