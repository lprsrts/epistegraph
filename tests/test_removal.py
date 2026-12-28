"""What is removed goes with what hangs only below it, and comes back as it was."""

import random

import pytest
from test_desk import RESTS, Stubbed, on_page, quiet
from test_trail import OLD, PHOTONS, PLACE, ask_from, load, write

from epistegraph import cli, config
from epistegraph.search import trail
from epistegraph.search.backward import Beside, Link, Need, Node, Reasoning, Search
from epistegraph.search.compute import Answer, Computation
from epistegraph.search.removal import Part, remove, restore
from epistegraph.search.tree import TOP, Tree
from epistegraph.sources.figures import Figure
from epistegraph.sources.passage import Place
from epistegraph.store import Store

TABLES = ("search", "search_words", "search_library", "search_figure", "need", "link", "refused")
TABLES += ("reasoning", "computation", "node", "known_node")


def graph(store, library, rests, question="q"):
    """Keep a search whose passages rest on each other. Return its number."""
    search = Search(question, full=question)
    for page in list(rests)[1:]:
        place = Place(page, "s", 1)
        library.texts[place] = f"Text {page} is long enough to be told from others."
        search.nodes.append(Node(library.texts[place], f"Book, p. {page}", place, "statement"))
    for page, others in rests.items():
        search.nodes[page].needs = [
            Need(f"term {to}", looked=True, links=[Link(to, f"Text {to}")]) for to in others
        ]
    trail.save(store, search, "me")
    return search.id


def whole(store):
    return {name: sorted(store.db.execute(f"SELECT * FROM {name}"), key=repr) for name in TABLES}


def pages(search):
    return sorted(search.nodes[i].place.page for i in search.path())


def leads(search, page, to):
    """The part that is the passage on page `to`, below the one on `page` (0: the question)."""
    at = {node.place.page if node.place else 0: node for node in search.nodes}
    need = next(
        need for need in at[page].needs for link in need.links if search.nodes[link.node] is at[to]
    )
    return Part("passage", search.id, need.id, at[to].id)


def test_a_passage_goes_with_what_only_it_rests_on(store, library):
    number = graph(store, library, {0: (1, 2), 1: (3, 4), 2: (4,), 3: (5,), 4: (), 5: (3,)})
    other = graph(store, library, {0: (1,), 1: (2,), 2: ()}, "other")
    search, before = load(store, library, number), whole(store)
    gone = remove(store, "me", leads(search, 0, 1))
    left = load(store, library, number)
    assert pages(left) == [2, 4]
    first = left.nodes[0].needs[0]
    assert (first.words, first.links, first.looked) == ("term 1", [], False)
    assert first.refused == [Place(1, "s", 1)]
    assert pages(load(store, library, other)) == [1, 2]
    assert not store.db.execute(
        "SELECT 1 FROM link WHERE need NOT IN (SELECT id FROM need)"
    ).fetchall()
    restore(store, gone)
    assert whole(store) == before


def test_looking_changes_nothing_and_tells_what_would_go(store, library):
    number = graph(store, library, {0: (1,), 1: (2,), 2: ()})
    write(store, library, number, 2, "Text 2")
    child = ask_from(store, library, number, 1)
    ask_from(store, library, child, 0)
    before = whole(store)
    would = remove(store, "me", leads(load(store, library, number), 0, 1), only_look=True)
    assert would.with_it == " with 2 questions and 1 reasoning below it"
    assert whole(store) == before


def test_a_question_goes_with_all_that_was_asked_from_it(store, library):
    number = graph(store, library, {0: (1,), 1: ()})
    child = ask_from(store, library, number, 1)
    grandchild = ask_from(store, library, child, 0)
    trail.keep_computation(store, "me", grandchild, Computation("1", Answer("1")))
    trail.know(store, "me", load(store, library, number).nodes[1].id, True)
    before = whole(store)
    gone = remove(store, "me", Part("question", child))
    assert gone.touched == [number] and set(gone.searches) == {child, grandchild}
    assert [some.id for some in trail.kept(store, "me")] == [number]
    assert not load(store, library, number).further
    restore(store, gone)
    assert whole(store) == before
    remove(store, "me", Part("question", number))
    left = {name for name, rows in whole(store).items() if rows}
    assert left == {"node", "known_node"}


def test_a_new_question_never_takes_the_number_of_a_removed_one(store, library):
    gone = remove(store, "me", Part("question", graph(store, library, {0: (1,), 1: ()})))
    new = graph(store, library, {0: (1,), 1: ()}, "new")
    restore(store, gone)
    assert {some.question for some in trail.kept(store, "me")} == {"q", "new"}
    assert new not in gone.searches


def test_nobody_removes_what_another_person_asked(store, library):
    number = graph(store, library, {0: (1,), 1: ()})
    with pytest.raises(ValueError, match="no search"):
        remove(store, "you", Part("question", number))


def test_a_passage_that_a_reasoning_does_not_use_does_not_stay_for_that(store, library):
    number = graph(store, library, {0: (1, 2), 1: (), 2: ()})
    search = load(store, library, number)
    search.reasonings.append(
        Reasoning(0, "so it is", beside=[Beside("so", 1, "Text 1")], untouched=[2])
    )
    trail.save(store, search, "me")
    before = whole(store)
    second = remove(store, "me", leads(search, 0, 2))
    assert load(store, library, number).reasonings[0].untouched == []
    first = remove(store, "me", leads(search, 0, 1))
    left = load(store, library, number)
    assert left.reasonings[0].beside[0].quote == "Text 1"  # there it stands for the reasoning
    beside = remove(store, "me", Part("beside", number, search.reasonings[0].id, n=0))
    left = load(store, library, number)
    assert left.reasonings[0].text == "so it is" and len(left.nodes) == 1
    for gone in (beside, first, second):
        restore(store, gone)
    assert whole(store) == before


def test_a_reasoning_goes_with_what_was_done_with_the_passages_beside_it(store, library, keep):
    number = keep("q", PLACE, OLD)
    search = load(store, library, number)
    place = Place(9, "s", 0)
    library.texts[place] = PHOTONS
    search.nodes.append(Node(PHOTONS, "Book, p. 9", place))
    search.reasonings.append(Reasoning(0, "light", beside=[Beside("light", 2, "P")]))
    trail.save(store, search, "me")
    ask_from(store, library, number, 2)
    write(store, library, number, 2, "Photons")
    before = whole(store)
    gone = remove(store, "me", Part("reasoning", number, search.reasonings[0].id))
    assert (gone.questions, gone.reasonings) == (1, 1)
    left = load(store, library, number)
    assert len(left.nodes) == 2 and not left.reasonings and not left.further
    restore(store, gone)
    assert whole(store) == before


def test_figures_go_one_by_one_and_do_not_double(store, library):
    search = Search("q")
    search.figures = [Figure(id, Place(id, "", 0), "", "", "") for id in (7, 8, 9)]
    trail.save(store, search, "me")
    gone = remove(store, "me", Part("figure", search.id, 8))
    del search.figures[1]
    trail.save(store, search, "me")
    assert trail.figures_of(store, search.id) == [7, 9]
    restore(store, gone)
    assert trail.figures_of(store, search.id) == [7, 8, 9]


def test_a_search_with_shared_phrases_gets_its_own(store, library):
    rests = {0: (1,), 1: (2,), 2: ()}
    first, second = graph(store, library, rests), graph(store, library, {0: (1,), 1: ()}, "other")
    with store.db as db:  # as an earlier version kept them
        db.execute("UPDATE need SET node = NULL WHERE node = 0")
        db.execute("UPDATE need SET search = NULL WHERE node IS NOT NULL")
    gone = remove(store, "me", leads(load(store, library, first), 1, 2))
    assert pages(load(store, library, first)) == [1]
    assert pages(load(store, library, second)) == [1, 2]
    restore(store, gone)
    assert pages(load(store, library, first)) == [1, 2]


def test_another_screen_does_not_save_it_again(store, library):
    number = graph(store, library, {0: (1, 2), 1: (3,), 2: (), 3: ()})
    stale = load(store, library, number)
    remove(store, "me", leads(stale, 0, 1))
    trail.save(store, stale, "me")
    assert pages(load(store, library, number)) == [2]
    assert not store.db.execute(
        "SELECT 1 FROM link WHERE need NOT IN (SELECT id FROM need)"
    ).fetchall()
    remove(store, "me", Part("question", number))
    with pytest.raises(ValueError, match="removed"):
        trail.save(store, stale, "me")


def test_the_same_passage_is_not_found_again_for_the_phrase(tmp_path, library, model_of):
    model = model_of(RESTS)
    library.texts |= {some.place: some.text for some in model.passages.values()}
    desk = Stubbed(tmp_path, library, model)
    made = desk.ask("why?", quiet)
    search = desk.load(made.id)
    gone = desk.remove(_first(search))
    search = desk.load(made.id)
    need = search.nodes[0].needs[0]
    assert not need.links
    model.find = lambda *_: [model.passages[0], model.passages[2]]
    asked = []
    answer = model.ask
    desk._ask = lambda prompt: (
        asked.append(prompt) or ('{"found": [[]]}' if "=== Phrase" in prompt else answer(prompt))
    )
    desk.grow(search, [(0, need)], quiet)
    assert "(Book, p. 2)" in asked[0] and "(Book, p. 0)" not in asked[0]
    assert not need.links and need.looked
    desk.restore(gone)
    assert on_page(desk.load(made.id), 0)


def _first(search):
    need = search.nodes[0].needs[0]
    return Part("passage", search.id, need.id, search.nodes[need.links[0].node].id)


def test_removing_at_random_and_bringing_all_back(store, library):
    """Whatever goes in whatever order: the tree finds each part, and nothing is left hanging."""
    for seed in range(25):
        dice = random.Random(seed)
        size = 7
        rests = {n: tuple(dice.sample(range(1, size), dice.randint(0, 3))) for n in range(size)}
        rests[0] = tuple(dice.sample(range(1, size), 3))
        number = graph(store, library, rests, f"q{seed}")
        for _ in range(3):
            there = [0, *load(store, library, number).path()]
            node = dice.choice(there)
            if dice.random() < 0.5:
                ask_from(store, library, number, node)
            elif node:
                write(store, library, number, node, "Text")
        before, gone = whole(store), []
        while True:
            tree = Tree()
            tree.put(load(store, library, number))
            tree.take(trail.kept(store, "me"))
            todo, seen, branches = [TOP], set(), []
            while todo:
                spot = todo.pop()
                if spot in seen or (spot.search and spot.search != number):
                    continue
                seen.add(spot)
                some = [one for one in tree.branches(spot) if one.to]
                branches += [(spot, one) for one in some if spot != TOP]
                todo += [one.to for one in some]
            if not branches:
                break
            gone.append(remove(store, "me", tree.part(*dice.choice(branches))))
        for some in reversed(gone):
            restore(store, some)
        assert whole(store) == before
        remove(store, "me", Part("question", number))
        assert not store.db.execute("SELECT * FROM need").fetchall()
        assert not store.db.execute("SELECT * FROM link").fetchall()
        assert not store.db.execute("SELECT * FROM refused").fetchall()


def test_the_command_removes_only_after_a_yes(tmp_path, library, capsys):
    settings = config.Settings(
        home=tmp_path,
        auth=tmp_path / "auth.json",
        settings=tmp_path / "settings.toml",
        embed_url="",
        embed_ssh=None,
        embed_model="",
        rerank_url="",
        vision_url="",
        read_model=None,
        reader=tmp_path / "python",
    )
    with Store(settings.state, settings.map.stem) as store:
        number = graph(store, library, {0: (1,), 1: ()})
        child = ask_from(store, library, number, 1)
    asked = []
    cli.remove_searches("me", [number], settings, lambda some: bool(asked.append(some)))
    assert "with 1 question below it" in asked[0]
    with pytest.raises(ValueError, match="nothing was removed"):
        cli.remove_searches("me", [number, 99], settings, lambda _: True)
    capsys.readouterr()
    cli.show_searches("me", (), settings)
    assert "child" in capsys.readouterr().out
    cli.remove_searches("me", [number, child], settings, lambda _: True)
    capsys.readouterr()
    cli.show_searches("me", (), settings)
    assert "no searches yet" in capsys.readouterr().out
