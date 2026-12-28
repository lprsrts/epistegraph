"""A small library and a model with fixed answers, so that the tests need no network."""

import json
import re
import socket

import pytest

from epistegraph.search import trail
from epistegraph.search.backward import Link, Need, Node, Search
from epistegraph.sources.passage import Passage, Place
from epistegraph.store import Store


class Library:
    """Stands in for the map: the passages that the sources have now, by their places."""

    away = query_prefix = ""

    def __init__(self) -> None:
        self.texts: dict[Place, str] = {}
        self.kinds: dict[Place, str] = {}  # of those that are not text

    def passages(self, places):
        return {
            place: Passage(
                place, f"Book, p. {place.page}", self.texts[place], self.kinds.get(place, "text")
            )
            for place in places
            if place in self.texts
        }

    def unsure(self, place):
        return False

    def around(self, *_):
        return []

    named = around

    def get_figures(self, ids):
        return []


class Model:
    """Stands in for the search and the reading model, over passages that name each other.

    `rests` says which numbers each passage rests on. `term7x` in a text stands for passage 7, which
    `find` gives for it and the model then chooses. A choice of one of `rejects` does not hold, and
    `unreadable` says for which calls, counted from 1, no JSON comes back. `gives` has, for a
    passage and a number that it rests on, the passages found with it that give that, each with a
    quote.
    """

    def __init__(self, rests: dict[int, tuple[int, ...]]) -> None:
        self.rests = rests
        self.rejects: set[int] = set()
        self.unreadable = lambda call: False
        self.gives: dict[tuple[int, int], list[tuple[object, str]]] = {}
        self.prompts: list[str] = []
        self.looked: list[int] = []  # the phrases that the model was asked about
        self.passages = {
            i: Passage(Place(i, "s", 1), f"Book, p. {i}", self._text(i)) for i in rests
        }

    def _text(self, i: int) -> str:
        named = " and of ".join(f"term{n}x" for n in self.rests[i]) or "nothing else"
        return f"Passage number{i}x says something, and it speaks of {named} at some length."

    def _choice(self, i: int, at: int = 0) -> dict:
        return {"passage": at, "quote": f"Passage number{i}x says", "role": "statement"}

    def _names(self, prompt: str) -> list[list[dict]]:
        """What the chosen passages rest on, and which of the others give it, as `gives` says."""
        texts, _, others = prompt.partition("The numbered passages:")
        listed = re.findall(r"^\[(\d+)\] \(Book, p\. (\d+)\)", others, re.M)
        at = {int(page): int(number) for number, page in listed}
        named = []
        for page in map(int, re.findall(r"^=== Text \d+ \(Book, p\. (\d+)\)", texts, re.M)):
            named.append([])
            for n in self.rests[page]:
                given = [
                    {"passage": at.get(some, some), "quote": quote}
                    for some, quote in self.gives.get((page, n), ())
                ]
                words = {"words": f"term{n}x", "search": f"what term{n}x is"}
                named[-1].append({**words, "by": given})
        return named

    def find(self, search, asked, wanted):
        texts = " ".join([*asked, *(some for some, _ in wanted)])
        numbers = [int(some) for some in re.findall(r"term(\d+)x", texts)] or [min(self.rests)]
        return [self.passages[i] for i in numbers]

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.unreadable(len(self.prompts)):
            return "I cannot say that."
        return json.dumps(self._answer(prompt))

    def _answer(self, prompt: str) -> dict:
        if prompt.startswith("Prepare this question"):
            return {"other": "", "wanted": [], "parts": []}
        if "Now they type:" in prompt:
            return {"goes_on": False, "full": "Asked in full?", "other": "", "parts": []}
        if "Judge each of these passages" in prompt:
            first, *others = re.findall(r"^\[\d+\] \(Book, p\. (\d+)\)", prompt, re.M)
            if "Chosen before" in prompt:
                return {"steps": [], "others": list(range(len(others) + 1)), "open": []}
            steps = [{**self._choice(int(first)), "for": [0]}]
            return {"steps": steps, "others": list(range(1, len(others) + 1)), "open": []}
        if "Judge each choice" in prompt:
            page = dict(re.findall(r"^\[(\d+)\] \(Book, p\. (\d+)\)", prompt, re.M))
            chosen = re.findall(r"^Passage: \[(\d+)\]", prompt, re.M)
            return {"holds": [int(page[some]) not in self.rejects for some in chosen]}
        if "What matters in it:" in prompt:
            return {"named": self._names(prompt)}
        if "=== Text 1 " in prompt:
            return {"named": [[] for _ in re.findall(r"^=== Text \d+ ", prompt, re.M)]}
        if "Their own reasoning:" in prompt:
            return self._beside(prompt)
        phrases = [int(some) for some in re.findall(r"=== Phrase \d+: “term(\d+)x”", prompt)]
        assert phrases, prompt
        self.looked += phrases
        return {"found": [[self._choice(i)] for i in phrases]}

    def _beside(self, prompt: str) -> dict:
        text = re.search("Their own reasoning: (.*)", prompt)[1]
        listed = re.findall(r"^\[(\d+)\](\*?) \(Book, p\. (\d+)\)", prompt, re.M)
        at = {int(number): int(i) for i, _, number in listed}
        beside = [
            {
                "words": f"term{some}x",
                "passage": at[int(some)],
                "quote": f"Passage number{some}x says",
            }
            for some in re.findall(r"term(\d+)x", text)
        ]
        beside = beside or [{"words": text, "passage": None, "quote": None}]
        return {"beside": beside, "untouched": [int(i) for i, own, _ in listed if own]}


@pytest.fixture(autouse=True)
def alone(tmp_path, monkeypatch):
    """Keep every test away from the network and from the library of the person."""

    def refuse(*_):
        raise AssertionError("a test wanted to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        monkeypatch.setenv(name, str(tmp_path / "home"))


@pytest.fixture
def model_of():
    """Make a model for a book, by what each of its passages rests on."""
    return Model


@pytest.fixture
def library() -> Library:
    return Library()


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "state.sqlite", "map") as some:
        yield some


@pytest.fixture
def keep(store, library):
    """Save a search with one passage, as if the sources had this text now. Return its number."""

    def one(question: str, place: Place, text: str, phrases=(), quote: str = "") -> int:
        library.texts[place] = text
        search = Search(question, full=question)
        search.nodes[0].needs = [Need("", looked=True, links=[Link(1, quote or text)])]
        needs = [Need(words, looked=True) for words in phrases]
        search.nodes.append(Node(text, f"Book, p. {place.page}", place, "statement", needs))
        trail.save(store, search, "me")
        return search.id

    return one
