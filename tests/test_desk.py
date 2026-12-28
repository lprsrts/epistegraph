"""A question can be asked about any passage on the screen, and is found again below it."""

import math
from contextlib import contextmanager
from dataclasses import replace

import pytest

from epistegraph import config
from epistegraph.config import Settings
from epistegraph.search import desk as desk_module
from epistegraph.search.desk import Desk, in_steps
from epistegraph.sources.passage import Passage, Place
from epistegraph.store import Store

RESTS = {0: (1,), 1: (), 2: (3,), 3: ()} | dict.fromkeys(range(4, 20), ())


class Stubbed(Desk):
    """A desk that takes its passages from the stub library and has no servers."""

    def __init__(self, home, library, model) -> None:
        settings = Settings(
            home=home,
            auth=home / "auth.json",
            settings=home / "settings.toml",
            embed_url="",
            embed_ssh=None,
            embed_model="",
            rerank_url="",
            vision_url="",
            read_model=None,
            reader=home / "python",
            most_calls=math.inf,
        )
        super().__init__(settings, "me", self._no_server, self._no_server, model.ask)
        self._library, self._model = library, model

    @staticmethod
    def _no_server():
        raise AssertionError("a test wanted a model server")

    @contextmanager
    def _open(self):
        with Store(self._settings.home / "state.sqlite", "map") as store:
            yield self._library, store

    def _figures(self, *_):
        return []

    def _worker(self, map, store, report):
        worker = super()._worker(map, store, report)
        worker._find = self._model.find
        return worker


@pytest.fixture
def desk(tmp_path, library, model_of):
    model = model_of(RESTS)
    library.texts |= {some.place: some.text for some in model.passages.values()}
    return Stubbed(tmp_path, library, model)


def quiet(*_):
    pass


def on_page(search, page):
    return next(i for i, node in enumerate(search.nodes) if i and node.place.page == page)


def test_a_question_is_kept_with_its_passages(desk):
    made = desk.ask("Why?", quiet)
    search = desk.load(made.id)
    assert [node.place.page for node in search.nodes[1:]] == [0, 1]
    assert (search.parent, search.under) == (None, None)
    assert [some.question for some in desk.kept()] == ["Why?"]


def test_a_question_about_a_passage_names_it_and_its_search(desk):
    first = desk.ask("Why?", quiet)
    at = on_page(first, 1)
    second = desk.ask("What is that?", quiet, first, at)
    assert (second.parent, second.under) == (first.id, first.nodes[at].id)
    assert second.under is not None
    assert second.about == first.nodes[at].text
    assert any(f"They ask about passage [{at}]." in some for some in desk._model.prompts)
    again = desk.load(second.id)
    assert (again.parent, again.under) == (second.parent, second.under)
    assert desk.load(first.id).further == {at: [(second.id, "What is that?")]}


def test_a_question_that_goes_on_from_nothing_stands_alone(desk):
    first = desk.ask("Why?", quiet)
    second = desk.ask("Something else?", quiet, first)
    assert (second.parent, second.under) == (None, None)


def test_a_question_about_a_passage_that_stands_only_beside_a_reasoning(desk):
    first = desk.ask("Why?", quiet)
    desk.weigh(first, 0, "I think term5x gives it.", quiet)
    first = desk.load(first.id)
    (at,) = first.beside()
    assert first.nodes[at].place.page == 5
    second = desk.ask("What is that?", quiet, first, at)
    assert (second.parent, second.under) == (first.id, first.nodes[at].id)
    assert desk.load(first.id).further == {at: [(second.id, "What is that?")]}


def test_a_passage_that_was_never_kept_gets_a_number_when_it_is_asked_about(desk):
    first = desk.ask("Why?", quiet)
    desk.weigh(first, 0, "I think term5x gives it.", quiet)
    with desk._open() as (_, store), store.db as db:  # as an earlier version left it
        db.execute("DELETE FROM node WHERE page = 5")
        db.execute("UPDATE reasoning SET read_with = replace(read_with, '\"node\":', '\"was\":')")
    first = desk.load(first.id)
    (at,) = first.beside()
    assert first.nodes[at].id is None
    second = desk.ask("What is that?", quiet, first, at)
    assert second.under == first.nodes[at].id is not None
    assert desk.load(first.id).further == {at: [(second.id, "What is that?")]}


def test_reasoning_goes_on_from_reasoning_to_any_depth(desk):
    first = desk.ask("Why?", quiet)
    at = 0
    for depth in range(4, 12):
        desk.weigh(first, at, f"I think term{depth}x gives it.", quiet)
        first = desk.load(first.id)
        assert first.reasonings[-1].node == at
        at = first.reasonings[-1].beside[0].node
        assert first.nodes[at].place.page == depth
    second = desk.ask("What is that?", quiet, first, at)
    assert desk.load(first.id).further == {at: [(second.id, "What is that?")]}


def test_questions_go_on_from_questions_to_any_depth(desk):
    search = desk.ask("Question 0?", quiet)
    asked = [search.id]
    for depth in range(1, 8):
        at = on_page(search, 1)
        below = desk.ask(f"Question {depth}?", quiet, search, at)
        assert (below.parent, below.under) == (search.id, search.nodes[at].id)
        search = desk.load(below.id)
        asked.append(search.id)
    assert search.thread == [(id, f"Question {n}?") for n, id in enumerate(asked[:-1])]
    assert len(search.given) == 7
    assert [some.depth for some in desk.kept()] == list(range(8))
    for above, below in zip(asked, asked[1:], strict=False):
        (further,) = desk.load(above).further.values()
        assert [id for id, _ in further] == [below]


def test_a_passage_is_marked_as_known_and_not_followed(desk):
    first = desk.ask("Why?", quiet)
    desk.know(first, first.nodes[on_page(first, 0)])
    second = desk.ask("Why again?", quiet)
    assert second.nodes[1].known
    assert [need.looked for _, need in second.open()] == [False]


def test_another_model_reads_the_next_question(tmp_path, library, model_of, monkeypatch):
    desk = Stubbed(tmp_path, library, model_of({0: ()}))
    before = desk._ask
    settings = replace(desk._settings, read_model="test:other")
    monkeypatch.setattr(desk_module.reading, "reader", lambda some: some.read_model)
    desk.read_with(settings)
    assert desk._ask == "test:other" != before and desk._settings is settings


def test_the_ranking_goes_on_to_the_last_passage_and_sorts_only_what_is_taken():
    book = [Passage(Place(n, "s", 1), "", "") for n in range(3000)]
    sorted_, asked = [], []

    def near(most):
        asked.append(most)
        return book[:most], most > len(book)

    def sort(some):
        sorted_.append(len(some))
        return some[::-1]

    row = in_steps(near, sort)
    assert next(row).place.page == 59
    assert (sorted_, asked) == ([60], [240])
    rest = [some.place.page for some in row]
    assert sorted([59, *rest]) == list(range(3000))
    assert len(asked) == 3


def test_the_number_of_calls_can_be_set_and_be_without_an_end(tmp_path):
    def read(**more):
        return config.read({"XDG_CONFIG_HOME": str(tmp_path), **more})

    assert read().most_calls is None and config.shown(read(), "most_calls") is None
    assert read(EPISTEGRAPH_MOST_CALLS="200").most_calls == 200
    endless = read(EPISTEGRAPH_MOST_CALLS="endless")
    assert endless.most_calls == math.inf and config.shown(endless, "most_calls") == "endless"
    for wrong in ("0", "-3", "many"):
        with pytest.raises(ValueError, match="MOST_CALLS"):
            read(EPISTEGRAPH_MOST_CALLS=wrong)
