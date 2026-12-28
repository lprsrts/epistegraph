"""A search follows what its passages rest on, until the sources have nothing new to give."""

import math
import re
import threading
from dataclasses import replace

import pytest

from epistegraph.models.reading import NoRoom, Refused, Unreadable
from epistegraph.search.backward import Need, Queue, Search, Searcher, _above, _around
from epistegraph.sources.passage import Passage, Place


def searcher(model, keep=lambda search: None):
    return Searcher(
        model.ask,
        model.find,
        lambda *_: [],
        lambda place: False,
        lambda *_: None,
        keep,
        most=math.inf,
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
    model.unreadable = lambda call: call in (9, 10)  # the round with the phrases 4 to 9
    search = run(model)
    assert sorted(pages(search, search.path())) == list(range(13))
    assert search.note == ""


def test_rounds_without_an_answer_end_the_search_and_keep_what_was_found(model_of):
    model = model_of(circle(40))
    model.unreadable = lambda call: call > 16
    search = run(model)
    assert len(pages(search, search.path())) == 10
    # Each asked twice: a round with 6 phrases, with 3 and with 1, and the round after it with 1.
    assert len(model.prompts) == 16 + 4 * 2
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
        if len(search.path()) not in rounds:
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
    longest = max((some for some in wide.prompts if "=== Phrase 2" in some), key=len)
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
        return "Hm." if "Judge each choice" in prompt and "] (Book, p. 2)" in prompt else said

    model.ask = ask
    search = run(model)
    assert pages(search, search.path()) == [1, 3, 0]


def test_as_much_is_taken_as_the_question_needs(model_of):
    many = tuple(range(1, 10))
    model = model_of({0: many, **{i: () for i in many}})
    search = Search("Why?")
    Searcher(
        model.ask,
        model.find,
        lambda *_: [],
        lambda _: False,
        lambda *_: None,
        lambda _: None,
        most=math.inf,
    ).run(search)
    assert sorted(model.looked) == list(many)
    assert len(search.nodes) == 2 + len(many)


def far_down(model, page, before):
    """The passage on this page is found last, behind as many others that say nothing of it."""
    others = [
        replace(
            model.passages[page],
            place=Place(100 + n, "s", 1),
            title=f"Book, p. {100 + n}",
            text=f"Something else that is long enough to be a passage, with the number {n}.",
        )
        for n in range(before)
    ]
    find = model.find
    model.taken = 0

    def found(search, asked, wanted):
        (first,) = find(search, asked, wanted)
        for passage in [*others, first] if first.place.page == page else [first]:
            model.taken += passage in others
            yield passage

    model.find = found


def judges(model, page, silent=False):
    """The model finds only this passage for the phrase, and says so of the others or nothing."""
    answer = model._answer

    def answered(prompt):
        if "=== Phrase" not in prompt:
            return answer(prompt)
        listed = re.findall(r"^\[(\d+)\] \(Book, p\. (\d+)\)", prompt, re.M)
        found = [model._choice(page, int(n)) for n, there in listed if int(there) == page]
        others = [int(n) for n, there in listed if int(there) != page]
        return {"found": [found]} | ({} if silent else {"others": [others]})

    model._answer = answered


def batches(model):
    return [some for some in model.prompts if "=== Phrase" in some]


def test_the_model_gets_the_next_passages_without_asking_for_them(model_of):
    model = model_of({0: (1,), 1: ()})
    far_down(model, 1, 10)  # in the second batch
    judges(model, 1)
    search = run(model)
    assert pages(search, search.path()) == [1, 0]
    assert len(batches(model)) == 2  # there are no more


def test_two_batches_that_bring_nothing_end_it(model_of):
    model = model_of({0: (1,), 1: ()})
    far_down(model, 1, 10_000)
    judges(model, 1)
    search = run(model)
    assert pages(search, search.path()) == [0]
    assert [(need.words, need.looked) for _, need in search.open()] == [("term1x", True)]
    assert len(batches(model)) == 2 and model.taken < 20


def test_a_model_that_leaves_passages_out_sees_them_once_more(model_of):
    model = model_of({0: (1,), 1: ()})
    far_down(model, 1, 10_000)
    judges(model, 1, silent=True)
    run(model)
    shown = [re.findall(r"^\[\d+\] \(Book, p\. (\d+)\)", some, re.M) for some in batches(model)]
    assert shown[0] == shown[1] and shown[2] == shown[3] and len(shown) == 4


def test_what_was_chosen_before_is_said_and_not_shown_again(model_of):
    model = model_of({0: (1,), 1: ()})
    far_down(model, 1, 3)
    judges(model, 1)
    find = model.find

    def found(*asked):
        yield from find(*asked)
        for n in range(200, 209):
            yield replace(model.passages[1], place=Place(n, "s", 1), title=f"Book, p. {n}")

    model.find = found
    run(model)
    first, second = batches(model)
    assert "Chosen before" not in first and "Chosen before" in second
    assert "[3] (Book, p. 1)" in first and "] (Book, p. 1)\n" not in second


def test_a_question_gets_further_passages_until_two_batches_bring_nothing(model_of):
    model = model_of({n: () for n in range(200)})
    model.find = lambda *_: list(model.passages.values())
    answer = model._answer

    def answered(prompt):
        if "Judge each of these" not in prompt:
            return answer(prompt)
        listed = re.findall(r"^\[(\d+)\] \(Book, p\. (\d+)\)", prompt, re.M)
        fits = [(int(n), int(page)) for n, page in listed if int(page) in (0, 45, 199)]
        steps = [{**model._choice(page, n), "for": [0]} for n, page in fits]
        return {"steps": steps, "others": [n for n in range(len(listed)) if n not in dict(fits)]}

    model._answer = answered
    search = run(model)
    assert pages(search, search.path()) == [45, 0]
    assert len([some for some in model.prompts if "Judge each of these" in some]) == 5


def test_a_passage_is_asked_about_until_nothing_new_is_named(model_of):
    """A model names one thing at a time, and stops each time."""
    model = model_of({0: (1, 2, 3), 1: (), 2: (), 3: ()})
    answer = model._answer

    def answered(prompt):
        if "=== Text 1 " not in prompt:
            return answer(prompt)
        named = []
        for text in prompt.split("=== Text ")[1:]:
            page = int(re.search(r"\(Book, p\. (\d+)\)", text)[1])
            had = text.partition("Named already:")[2].split("\n")[0]
            words = [f"term{n}x" for n in model.rests[page] if f"term{n}x" not in had]
            named.append([{"words": some} for some in words[:1]])
        return {"named": named}

    model._answer = answered
    search = run(model)
    assert sorted(model.looked) == [1, 2, 3]
    assert sorted(pages(search, search.path())) == [0, 1, 2, 3]


def test_a_limit_of_the_person_ends_it_and_says_so(model_of):
    model = model_of(circle(40))
    search = Search("Why?")
    kept = []
    made = searcher(model, kept.append)
    made._most = 9
    made.run(search)
    assert len(model.prompts) == made.calls and made.calls in (8, 9)  # one is kept for the check
    assert len(search.nodes) > 1 and kept[-1] is search
    assert "Stopped after 9 calls" in search.stopped and not search.note
    assert not run(model_of(circle(40))).stopped


def test_what_a_model_has_no_room_for_comes_in_the_next_batch():
    passages = [Passage(Place(n, "s", 1), f"p. {n}", "text") for n in range(9)]
    queue = Queue([passages], 4, [Place(1, "s", 1)])
    batch = queue.take()
    assert [some.place.page for some in batch] == [0, 2, 3, 4]
    queue.back(batch, seen=2, judged={0, 1})
    assert [some.place.page for some in queue.take()] == [3, 4]
    assert [some.place.page for some in queue.take()] == [5, 6, 7, 8]
    assert queue.take() == []


def test_a_question_is_one_step_and_grows_where_the_person_asks(model_of):
    model = model_of({0: (1, 2), 1: (3,), 2: (), 3: ()})
    search = Search("Why?")
    made = searcher(model)
    made._most = None
    made.run(search)
    assert pages(search, search.path()) == [0] and not search.stopped
    assert [need.looked for _, need in search.open()] == [False, False]
    assert made.calls == 3  # to judge the passages, to name their phrases, and to check it all
    made.look(search, search.open()[:1])
    assert pages(search, search.path()) == [1, 0]
    assert [need.words for _, need in search.open()] == ["term2x", "term3x"]


def test_with_few_calls_the_phrases_come_before_further_passages(model_of):
    model = model_of({0: (1,), 1: (2,), 2: (3,), 3: ()})
    search = Search("Why?")
    made = searcher(model)
    made._most = 12  # three for the question and for each phrase
    made.run(search)
    assert pages(search, search.path()) == [3, 2, 1, 0]
    assert not any("Named already" in prompt for prompt in model.prompts)


def test_a_phrase_that_the_limit_cut_off_is_not_said_to_be_missing(model_of):
    model = model_of({0: (1,), 1: ()})
    far_down(model, 1, 10)
    judges(model, 1)
    search = Search("Why?")
    made = searcher(model)
    made._most = 4
    made.run(search)
    ((node, need),) = search.open()
    assert not need.looked
    search.stopped, made = "", searcher(model)
    made._most = 6
    made.look(search, [(node, need)])
    assert need.looked and pages(search, search.path()) == [1, 0]
    assert not search.stopped


def together(model, order, gives):
    """The model finds these passages for the question at once, in this order, and says of the
    phrases which of the passages give them.
    """
    model.find = lambda *_: [model.passages[i] for i in sorted(model.passages)]
    model.gives = {
        at: [(n, f"it speaks of {quote}" if quote else "") for n, quote in some]
        for at, some in gives.items()
    }
    answer = model._answer

    def answered(prompt):
        if "Judge each of these" not in prompt:
            return answer(prompt)
        steps = [{**model._choice(page, page), "for": [0]} for page in order]
        return {"steps": steps, "others": [], "open": []}

    model._answer = answered


def one_step(model):
    search = Search("Why?")
    made = searcher(model)
    made._most = None
    made.run(search)
    return search


def below(search, need):
    return [search.nodes[link.node].place.page for link in need.links]


def test_a_passage_hangs_below_the_one_that_rests_on_it(model_of):
    model = model_of({0: (), 1: (0,), 2: ()})
    together(model, (1, 2, 0), {(1, 0): [(0, "nothing else")]})
    search = one_step(model)
    assert below(search, search.nodes[0].needs[0]) == [1, 2]
    (need,) = search.nodes[1].needs
    assert below(search, need) == [0] and need.looked
    quote = "it speaks of nothing else"  # the one for the phrase, and that is what was checked
    assert need.links[0].quote == quote and f"Quote: {quote}" in model.prompts[-1]
    assert pages(search, search.path()) == [2, 0, 1]  # the most direct one is nearest


def test_the_more_direct_one_stays_below_the_question_too(model_of):
    model = model_of({0: (), 1: (0,)})
    together(model, (0, 1), {(1, 0): [(0, "nothing else")]})
    search = one_step(model)
    assert below(search, search.nodes[0].needs[0]) == [0, 1]
    assert below(search, search.nodes[2].needs[0]) == [0]


def test_passages_that_name_each_other_do_not_go_round_in_circles(model_of):
    model = model_of({0: (1,), 1: (0,)})
    together(model, (0, 1), {(0, 1): [(1, "term0x")], (1, 0): [(0, "term1x")]})
    search = one_step(model)
    assert below(search, search.nodes[0].needs[0]) == [0]
    assert pages(search, search.path()) == [1, 0]


def test_a_passage_that_does_not_give_the_phrase_stays_beside_it(model_of):
    model = model_of({0: (), 1: (0,)})
    together(model, (1, 0), {(1, 0): [(0, "nothing else"), (7, "nothing else"), ("x", "")]})
    answer = model._answer

    def answered(prompt):
        said = answer(prompt)
        if "Looked for: “term0x”" in prompt:
            said["holds"] = [False]
        return said

    model._answer = answered
    search = one_step(model)
    assert below(search, search.nodes[0].needs[0]) == [1, 0]
    ((_, need),) = search.open()
    assert need.words == "term0x" and not need.looked


@pytest.mark.parametrize("quote", ["", "what does not stand there"])
def test_without_a_quote_of_its_own_there_is_no_link(model_of, quote):
    model = model_of({0: (), 1: (0,)})
    together(model, (1, 0), {(1, 0): [(0, quote)]})
    search = one_step(model)
    assert below(search, search.nodes[0].needs[0]) == [1, 0]
    assert [need.looked for _, need in search.open()] == [False]


def test_the_check_sees_what_stands_around_the_phrase():
    text = "word " * 300 + "by the lemma of Zorn it ends " + "more " * 300
    shown = _around(text, "lemma of Zorn")
    assert "by the lemma of Zorn it ends" in shown and "… word" in shown and len(shown) < 540
    assert _around("short text", "text") == "<passage>\nshort text\n</passage>"


def side_by_side(model, sign, many):
    """Let the calls with this sign wait until so many are there at the same time."""
    ask, all_there = model.ask, threading.Barrier(many, timeout=5)

    def asked(prompt):
        if sign in prompt:
            all_there.wait()
        return ask(prompt)

    model.ask = asked


def test_what_each_passage_rests_on_is_asked_at_the_same_time(model_of):
    model = model_of({0: (3,), 1: (4,), 2: (5,)})
    together(model, (0, 1, 2), {})
    side_by_side(model, "What matters in it:", 3)
    search = one_step(model)
    assert [need.words for _, need in search.open()] == ["term3x", "term4x", "term5x"]
    assert sum("Judge each choice" in prompt for prompt in model.prompts) == 1


def test_a_passage_whose_phrases_are_not_named_comes_without_them(model_of):
    model = model_of({0: (3,), 1: (4,)})
    together(model, (0, 1), {})
    ask = model.ask
    model.ask = lambda prompt: "Hm." if "=== Text 1 (Book, p. 1)" in prompt else ask(prompt)
    search = one_step(model)
    assert below(search, search.nodes[0].needs[0]) == [0, 1]
    assert [need.words for _, need in search.open()] == ["term3x"]
    assert search.note == "The model did not say what 1 passage rests on."


def test_a_provider_that_refuses_calls_at_once_gets_them_one_after_the_other(model_of):
    model = model_of({0: (3,), 1: (4,), 2: (5,)})
    together(model, (0, 1, 2), {})
    ask, busy = model.ask, threading.Lock()
    waited = threading.Event()

    def asked(prompt):
        if not busy.acquire(blocking=False):
            waited.set()
            raise Refused("asked too often")
        try:
            if "What matters in it:" in prompt:
                waited.wait(1)
            return ask(prompt)
        finally:
            busy.release()

    model.ask = asked
    search = one_step(model)
    assert waited.is_set()
    assert [need.words for _, need in search.open()] == ["term3x", "term4x", "term5x"]


def test_phrases_are_looked_for_at_the_same_time(model_of):
    model = model_of({0: (1, 2, 3), 1: (), 2: (), 3: ()})
    search = one_step(model)
    side_by_side(model, "=== Phrase 1", 3)
    made = searcher(model)
    made._most = None
    made.look(search, search.open())
    assert pages(search, search.path()) == [1, 2, 3, 0] and not search.open()


def test_a_phrase_without_an_answer_stays_open_and_the_others_are_found(model_of):
    model = model_of({0: (1, 2, 3), 1: (), 2: (), 3: ()})
    search = one_step(model)
    ask = model.ask
    model.ask = lambda prompt: "Hm." if "=== Phrase 1: “term2x”" in prompt else ask(prompt)
    made = searcher(model)
    made._most = None
    made.look(search, search.open())
    assert [(need.words, need.looked) for _, need in search.open()] == [("term2x", False)]
    assert pages(search, search.path()) == [1, 3, 0]
    assert search.note == "The model gave no answer for 1 phrase."


def test_the_passages_come_before_their_phrases(model_of):
    model = model_of({0: (3,), 1: (4,)})
    together(model, (0, 1), {})
    ask, seen, kept = model.ask, threading.Event(), []

    def asked(prompt):
        if "What matters in it:" in prompt:
            assert seen.wait(5)  # until the passages are kept
        return ask(prompt)

    def keep(search):
        kept.append((len(search.nodes) - 1, sum(len(node.needs) for node in search.nodes[1:])))
        if len(search.nodes) == 3:
            seen.set()

    model.ask = asked
    made = searcher(model, keep)
    made._most = None
    made.run(Search("Why?"))
    assert (2, 0) in kept and kept[-1] == (2, 2)
