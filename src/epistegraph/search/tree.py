"""The one tree of everything that a person asked, over the searches in the store.

A text is a question, a passage, something that the person wrote, figures or a computation. Words in
it lead to other texts, and more texts can hang below it: a question that was asked about it, a
reasoning. So searches are not places of their own: each hangs below the text that it was asked
about, to any depth.

`Tree` gives the texts and what goes on from each, and `Way` where the person is in it. Neither
knows a screen or a file. The searches come from the desk, one after the other as they are needed.
"""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field, replace

from ..sources.figures import Figure
from .backward import Need, Node, Reasoning, Search
from .compute import Computation
from .removal import Part
from .trail import Kept

NEAR = 3  # texts that reading on goes below the question, or below the last one that was chosen


@dataclass(frozen=True, slots=True)
class Spot:
    """A text of the tree. `search` is the key of its search in the tree, and `at` its number there.

    `kind`: "top" for all questions, "question", "passage", "reasoning", "figures" for all of a
    search, "figure" or "computation". Computations outside a search have the search 0.
    """

    kind: str
    search: int = 0
    at: int = 0


TOP = Spot("top")


@dataclass(frozen=True, slots=True)
class Branch:
    """What goes on from a text: the `words` in it, "" when it only hangs below, and where to.

    Without `to` it is a gap: `need` can be looked for, and `looked` says that it was, so that the
    sources do not have it. `quote` is the piece of the other text that the words lead to.
    `unused`: a passage that the person did not use in what they wrote. `node` is the passage that
    needs it, by its position in the search `search`.

    A question about a passage often finds that passage again. Then `beyond` is that passage, in the
    gap that says that there is nothing else, and `above` marks what goes on from its words, which
    stand there and not in the question.
    """

    to: Spot | None = None
    words: str = ""
    quote: str = ""
    looked: bool = False
    unused: bool = False
    need: Need | None = field(default=None, compare=False)
    search: int = 0
    node: int = 0
    n: int = 0  # tells two gaps with the same words apart
    beyond: Spot | None = None
    above: bool = False

    @property
    def key(self) -> Hashable:
        """The same before and after a gap was filled, so that it stays chosen."""
        if self.words or self.to is None:
            return self.search, self.node, self.words, self.n
        return self.to

    @property
    def is_gap(self) -> bool:
        return self.to is None


class Tree:
    """The texts, and what goes on from each. `roots` are the questions that stand on their own, the
    newest first, and `loose` the computations outside a search.

    A search has a key, which is its number in the store, or below 0 when it was asked since the
    start. It keeps its key when it gets its number, so that nothing on the screen changes its name.
    """

    def __init__(self) -> None:
        self.searches: dict[int, Search] = {}
        self.roots: list[int] = []
        self.loose: list[Computation] = []
        self.waiting: Computation | None = None  # the last one below `waits_at`, not agreed yet
        self.waits_at: int = 0
        self._questions: dict[int, str] = {}
        self._keys: dict[int, int] = {}  # of the searches that got their number here
        self._written: dict[Spot, str] = {}  # what the person wrote, until it is in its search
        self._new: list[tuple[Spot, Spot]] = []  # texts that are not in a search or the store yet

    def key(self, number: int) -> int:
        """The key of a search by its number in the store."""
        return self._keys.get(number, number)

    def take(self, kept: Iterable[Kept]) -> None:
        """Take the questions from the store."""
        some = list(kept)
        self._questions |= {self.key(one.id): one.question for one in some}
        self.roots = [self.key(one.id) for one in some if not one.depth]

    def put(self, search: Search) -> int:
        """Take a search that was read from the store. Return its key."""
        key = self.key(search.id)
        self.searches[key] = search
        self._note(search, key)
        return key

    def _note(self, search: Search, key: int) -> None:
        self._questions[key] = search.question
        for number, question in [*search.thread, *(s for f in search.further.values() for s in f)]:
            self._questions.setdefault(self.key(number), question)

    def forget(self) -> None:
        """Forget the searches, so that they are read again. Those without a number stay."""
        self.searches = {key: some for key, some in self.searches.items() if some.id is None}

    def is_missing(self, spot: Spot) -> bool:
        """Whether the search of a text has to be read first."""
        return spot.kind != "top" and bool(spot.search) and spot.search not in self.searches

    # What was just asked or written, and is not kept yet.

    def ask(self, question: str, above: Spot) -> Spot:
        """Hang a new question below a text. Its search comes with `grow`."""
        key = min([0, *self.searches]) - 1
        self.searches[key] = Search(question)
        self._questions[key] = question
        spot = Spot("question", key)
        self._new.append((above, spot))
        return spot

    def grow(self, key: int, search: Search) -> None:
        """Take the state of a running search. When it has got its number, it stands in the tree."""
        self.searches[key] = search
        new = next((some for some in self._new if some[1] == Spot("question", key)), None)
        if search.id is None or new is None:
            return
        self._keys[search.id] = key
        self._note(search, key)
        self._new.remove(new)
        above = new[0]
        if above.kind in ("question", "passage") and above.search in self.searches:
            asked = self.searches[above.search].further.setdefault(above.at, [])
            if search.id not in (number for number, _ in asked):
                asked.append((search.id, search.question))
        elif key not in self.roots:
            self.roots.insert(0, key)

    def write(self, text: str, above: Spot) -> Spot:
        """Hang what the person writes below a question or a passage, until it is in its search."""
        spot = Spot("reasoning", above.search, len(self.searches[above.search].reasonings))
        self._written[spot] = text
        self._new.append((above, spot))
        return spot

    def drop(self, spot: Spot) -> None:
        """Take away a new text that came to nothing, or note that it is in its search now."""
        self._new = [some for some in self._new if some[1] != spot]
        self._written.pop(spot, None)
        if spot.kind == "question" and self.searches[spot.search].id is None:
            del self.searches[spot.search]

    # What is removed and brought back.

    def number(self, key: int) -> int | None:
        """The number of a search in the store."""
        some = self.searches.get(key)
        return some.id if some else key if key > 0 else None

    def part(self, above: Spot, branch: Branch) -> Part | None:
        """What the store has to remove, so that a branch of the text `above` is not there."""
        spot = branch.to
        if spot is None or spot.kind == "top":
            return None
        number = self.number(spot.search)
        match spot.kind:
            case "question":
                return Part("question", number)
            case "passage" if branch.need:
                node = self.node(spot)
                return Part("passage", self.number(branch.search), branch.need.id, node.id)
            case "passage":
                made = self.reasoning(above)
                n = made.untouched.index(spot.at) if branch.unused else branch.n
                return Part("unused" if branch.unused else "beside", number, made.id, n=n)
            case "reasoning":
                return Part("reasoning", number, self.reasoning(spot).id)
            case "figure":
                return Part("figure", number, self.figure(spot).id)
            case "figures":
                return Part("figures", number)
        return Part("computation", number, self.computation(spot).id)

    def renew(
        self,
        found: Iterable[Search],
        gone: Iterable[int],
        kept: Iterable[Kept],
        loose: list[Computation],
    ) -> None:
        """Take what the store has now: the searches that changed and all questions. A spot can say
        another text then, so whoever keeps one takes its `mark` before, and `find`s it after.
        """
        for number in gone:
            key = self.key(number)
            self.searches.pop(key, None)
            self._questions.pop(key, None)
        for search in found:
            self.put(search)
        self.take(kept)
        self.loose = loose

    def mark(self, spot: Spot) -> Hashable:
        """What tells a text from all others, also after its search was read again."""
        return spot.kind, spot.search, self._marks(spot.kind, spot.search).get(spot.at)

    def find(self, mark: Hashable) -> Spot | None:
        """The text with this mark, if it is still in its search."""
        kind, key, name = mark
        there = self._marks(kind, key)
        return next((Spot(kind, key, at) for at, some in there.items() if some == name), None)

    def _marks(self, kind: str, key: int) -> dict[int, Hashable]:
        """What marks each text of a kind in a search, by its position."""
        some = self.searches.get(key)
        match kind:
            case "passage" if some:
                return {n: node.id or node.place for n, node in enumerate(some.nodes) if n}
            case "reasoning" if some:
                return {n: made.id for n, made in enumerate(some.reasonings)}
            case "figure" if some:
                return {n: figure.id for n, figure in enumerate(some.figures)}
            case "computation" if some or not key:
                done = some.computed if key else self.loose
                return {n: one.id for n, one in enumerate(done)}
            case "top":
                return {0: ""}
            case "question":
                return {0: ""} if key in self._questions else {}
            case "figures" if some and len(some.figures) > 1:
                return {0: ""}
        return {}

    def walk(self, marks: Iterable[Hashable]) -> list[Spot]:
        """Go down from the top along texts with these marks, as far as they are there."""
        way = [TOP]
        for mark in list(marks)[1:]:
            spot = self.find(mark)
            if spot is None or all(one.to != spot for one in self.branches(way[-1])):
                break
            way.append(spot)
        return way

    # The texts.

    def node(self, spot: Spot) -> Node | None:
        """The passage of a text."""
        some = self.searches.get(spot.search)
        return some.nodes[spot.at] if some and spot.kind == "passage" else None

    def reasoning(self, spot: Spot) -> Reasoning | None:
        some = self.searches.get(spot.search)
        if some is None or spot.kind != "reasoning" or spot.at >= len(some.reasonings):
            return None
        return some.reasonings[spot.at]

    def figure(self, spot: Spot) -> Figure:
        return self.searches[spot.search].figures[spot.at]

    def computation(self, spot: Spot) -> Computation | None:
        done = self.searches[spot.search].computed if spot.search else self.loose
        return done[spot.at] if spot.at < len(done) else self.waiting

    def text(self, spot: Spot) -> str:
        """What a text says, "" for the top."""
        match spot.kind:
            case "question":
                return self._questions.get(spot.search, "")
            case "passage":
                return self.node(spot).text
            case "reasoning":
                made = self.reasoning(spot)
                return made.text if made else self._written.get(spot, "")
            case "figures":
                return f"{len(self.searches[spot.search].figures)} figures"
            case "figure":
                return self.figure(spot).caption
            case "computation":
                some = self.computation(spot)
                return some.typed or some.line if some else ""
        return ""

    def title(self, spot: Spot) -> str:
        """The source of a passage or a figure, "" for the other texts."""
        if spot.kind == "figure":
            return self.figure(spot).title
        node = self.node(spot)
        return node.title if node else ""

    def is_known(self, spot: Spot) -> bool:
        node = self.node(spot)
        return node is not None and node.known

    def name(self, spot: Spot) -> Hashable:
        """The same for a passage in every search, because it is one text."""
        node = self.node(spot)
        return ("passage", node.place) if node and node.place and not node.gone else spot

    def know(self, spot: Spot, yes: bool) -> None:
        """Note in every search that the person knows a passage, or that they do not."""
        place = self.node(spot).place
        for some in self.searches.values():
            for node in some.nodes[1:]:
                if node.place == place:
                    node.known = yes

    # What goes on from them.

    def branches(self, spot: Spot) -> list[Branch]:
        """What goes on from a text, in the order of its words, and then what hangs below it."""
        if spot.kind == "top":
            found = [Branch(Spot("question", key)) for key in self.roots]
            found += self._computed(0, self.loose)
            return self._with_new(spot, found)
        some = self.searches.get(spot.search)
        if some is None:
            return []
        match spot.kind:
            case "question" | "passage":
                found = self._needs(spot, some) + self._below(spot, some)
            case "reasoning":
                found = self._beside(spot, some)
            case "figures":
                found = [Branch(Spot("figure", spot.search, n)) for n in range(len(some.figures))]
            case _:
                found = []
        return self._with_new(spot, found)

    def _with_new(self, spot: Spot, found: list[Branch]) -> list[Branch]:
        there = {some.to for some in found}
        new = [it for above, it in self._new if above == spot and it not in there]
        # Above the other questions, as it will stand there.
        return (
            [Branch(it) for it in new] + found
            if spot == TOP
            else [*found, *(Branch(it) for it in new)]
        )

    def _computed(self, key: int, done: list[Computation]) -> list[Branch]:
        many = len(done) + bool(self.waiting and self.waits_at == key)
        return [Branch(Spot("computation", key, n)) for n in range(many)]

    def _needs(self, spot: Spot, some: Search) -> list[Branch]:
        """The words that a text rests on, in their order. For a question about a passage that finds
        it again, what that one rests on stands in its place.
        """
        found = self._in_order(self._needs_in(spot.search, spot.at, some), self.text(spot))
        asked = self._asked_from(some) if spot.kind == "question" else None
        again = [one for one in found if asked and one.to and self._is_same(one.to, asked)]
        if not again:
            return found
        rest = [one for one in found if one not in again]
        if all(one.is_gap for one in rest):
            whole = [one for one in rest if one.words.strip(" ?!.") in ("", self._bare(spot))]
            need = (whole or again)[0].need
            nothing = Branch(looked=True, need=need, search=spot.search, beyond=asked)
            rest = [nothing, *(one for one in rest if one not in whole)]
        for to in dict.fromkeys(one.to for one in again):
            more = self._in_order(self._needs_in(to.search, to.at, some), self.text(to))
            rest += [replace(one, above=True) for one in more]
        return rest

    def _bare(self, spot: Spot) -> str:
        return self.text(spot).strip(" ?!.")

    def _in_order(self, found: list[Branch], text: str) -> list[Branch]:
        at = {one.key: text.find(one.words) if one.words else -1 for one in found}
        return sorted(found, key=lambda one: (at[one.key] < 0, at[one.key]))

    def _is_same(self, one: Spot, other: Spot) -> bool:
        return self.name(one) == self.name(other)

    def _asked_from(self, some: Search) -> Spot | None:
        """The passage that a question was asked about."""
        if some.parent is None or some.under is None:
            return None
        key = self.key(some.parent)
        nodes = self.searches[key].nodes if key in self.searches else []
        at = next((n for n, node in enumerate(nodes) if n and node.id == some.under), 0)
        return Spot("passage", key, at) if at else None

    def _needs_in(self, key: int, node: int, some: Search) -> list[Branch]:
        found: list[Branch] = []
        for need in list(some.nodes[node].needs):
            n = sum(one.words == need.words for one in found)
            for link in list(need.links):
                to = Spot("passage", key, link.node)
                found.append(
                    Branch(to, need.words, link.quote, need=need, search=key, node=node, n=n)
                )
                n += 1
            # Without words it is the whole question, which a new search looks for by itself.
            if not need.links and (need.words or need.looked or need.id is not None):
                found.append(
                    Branch(
                        words=need.words, looked=need.looked, need=need, search=key, node=node, n=n
                    )
                )
        return found

    def _below(self, spot: Spot, some: Search) -> list[Branch]:
        """What the person wrote and asked about a text, and for a question what fits it."""
        key, found = spot.search, []
        if spot.kind == "question" and some.figures:
            kind = "figures" if len(some.figures) > 1 else "figure"
            found.append(Branch(Spot(kind, key)))
        written = [n for n, made in enumerate(some.reasonings) if made.node == spot.at]
        found += [Branch(Spot("reasoning", key, n)) for n in written]
        asked = some.further.get(spot.at, [])
        found += [Branch(Spot("question", self.key(number))) for number, _ in asked]
        if spot.kind == "question":
            found += self._computed(key, some.computed)
        return found

    def _beside(self, spot: Spot, some: Search) -> list[Branch]:
        made = self.reasoning(spot)
        if made is None:
            return []
        found = []
        for n, piece in enumerate(made.beside):
            to = Spot("passage", spot.search, piece.node) if piece.node is not None else None
            found.append(Branch(to, piece.words, piece.quote, to is None, search=spot.search, n=n))
        for node in made.untouched:
            if node is not None:
                found.append(Branch(Spot("passage", spot.search, node), unused=True))
        return found

    # Ways to a text.

    def unlooked(self, key: int) -> list[tuple[int, Need]]:
        """The phrases of a search that were not looked for yet, each with the passage it stands
        in: those nearest to the question first.
        """
        some = self.searches.get(key)
        return [
            (node, need)
            for node, need in (some.open() if some else ())
            if need.words and not (need.looked or some.nodes[node].known)
        ]

    def route(self, key: int, node: int = 0) -> list[Spot]:
        """The way from the top down to a passage of a search, or with 0 to its question. The
        searches above it have to be there already.
        """
        some = self.searches[key]
        if some.parent is not None and (above := self.searches.get(self.key(some.parent))):
            at = next((n for n, it in enumerate(above.nodes) if n and it.id == some.under), 0)
            way = self.route(self.key(some.parent), at)
        else:
            way = [TOP]
        begin = Spot("question", key)
        todo, seen = [[begin]], {begin}
        while todo:
            way_here = todo.pop(0)
            here = way_here[-1]
            if here.at == node and here.kind in ("question", "passage"):
                return [*way, *way_here]
            for one in self.branches(here):
                there = one.to
                if there and there.search == key and there not in seen:
                    if there.kind in ("passage", "reasoning"):
                        seen.add(there)
                        todo.append([*way_here, there])
        return [*way, begin]


class Way:
    """Where the person is: the texts from the top down to the one that they read, and in each the
    branch that is chosen.

    Each function that moves returns whether anything changed. `read` has the names of the passages
    that were read since the question, so that reading on does not come to them again. When the
    person moves by hand, it goes on from there: what comes after that text counts as not read.
    """

    def __init__(self, tree: Tree) -> None:
        self.tree = tree
        self.spots: list[Spot] = [TOP]
        self.read: set[Hashable] = set()
        self._chosen: dict[Spot, Hashable] = {}
        self._base = 0  # the position of the text that was entered last by the person itself
        self._moved = self._picked = False  # by hand since the last reading on, and to a branch
        self._ahead: set[Hashable] | None = None  # what comes after that, once it is asked for

    @property
    def here(self) -> Spot:
        return self.spots[-1]

    def branches(self) -> list[Branch]:
        return self.tree.branches(self.here)

    def at(self, spot: Spot, some: list[Branch] | None = None) -> int:
        """The number of the chosen branch of a text. What the person chose stays that when more
        branches come. Until then it is the first new one, also when that comes later than others,
        so that reading begins at the beginning.
        """
        some = self.tree.branches(spot) if some is None else some
        key = self._chosen.get(spot)
        for n, one in enumerate(some):
            if one.key == key:
                return n
        return next((n for n, one in enumerate(some) if self._is_new(one)), 0)

    def chosen(self, spot: Spot | None = None) -> Branch | None:
        spot = spot or self.here
        some = self.tree.branches(spot)
        return some[self.at(spot, some)] if some else None

    def choose(self, spot: Spot, branch: Branch) -> None:
        self._chosen[spot] = branch.key

    def pick(self, branch: Branch) -> None:
        """Take the branch that the person points at."""
        self.choose(self.here, branch)
        self._by_hand(picked=True)

    def _by_hand(self, picked: bool = False) -> None:
        self._moved, self._picked, self._ahead = True, picked, None

    def changed(self) -> None:
        """Take note that the tree has other texts now."""
        self._ahead = None

    def _comes_after(self) -> set[Hashable]:
        """The names of all passages that reading on comes to from here, read or not."""
        if self.question is None:
            return set()
        todo: list[Spot | None] = []
        for n in range(self.question, len(self.spots)):
            spot = self.spots[n]
            some = self.tree.branches(spot)
            keys = [one.key for one in some]
            key = self._chosen.get(spot)
            first = keys.index(key) if key in keys else 0
            todo += [one.to for one in some[first + (n < len(self.spots) - 1) :]]
        found: set[Hashable] = set()
        while todo:
            spot = todo.pop()
            if spot is None or spot.kind != "passage" or self.tree.name(spot) in found:
                continue
            found.add(self.tree.name(spot))
            todo += [one.to for one in self.tree.branches(spot)]
        return found

    def _is_read(self, spot: Spot) -> bool:
        name = self.tree.name(spot)
        if name not in self.read or not self._moved:
            return name in self.read
        if self._ahead is None:
            self._ahead = self._comes_after()
        return name not in self._ahead

    def led(self, at: int = -1) -> Branch | None:
        """The branch that led to the text at a position of the way, None for the top."""
        at %= len(self.spots)
        if not at:
            return None
        above, name = self.spots[at - 1], self.tree.name(self.spots[at])
        some = self.tree.branches(above)
        fits = [one for one in some if one.to and self.tree.name(one.to) == name]
        chosen = self.chosen(above)
        return chosen if chosen in fits else next(iter(fits), None)

    def marks(self) -> tuple[list[Hashable], dict[Hashable, tuple[Hashable, int]]]:
        """Where the person is and what is chosen, in a form that outlasts `Tree.renew`."""
        chosen = {}
        for spot, key in self._chosen.items():
            mark = self.tree.mark(spot)
            if mark[-1] is None:
                continue
            keys = [one.key for one in self.tree.branches(spot)]
            place = keys.index(key) if key in keys else 0
            if isinstance(key, Spot):
                key = "text", self.tree.mark(key)
            else:
                search, node, *rest = key
                owner = Spot("passage", search, node) if node else Spot("question", search)
                key = "words", self.tree.mark(owner), *rest
            chosen[mark] = key, place
        return [self.tree.mark(spot) for spot in self.spots], chosen

    def follow(self, marks: tuple[list[Hashable], dict[Hashable, tuple[Hashable, int]]]) -> None:
        """Stay at the same text after `Tree.renew`, or go to the last one above that is there.
        Where the chosen branch went, the one that has its place now is chosen.
        """
        spots, chosen = marks
        self.spots = self.tree.walk(spots)
        self._base = min(self._base, len(self.spots) - 1)
        self._chosen = {}
        self.changed()
        for mark, (key, place) in chosen.items():
            if (spot := self.tree.find(mark)) is None:
                continue
            if (there := self.tree.find(key[1])) and key[0] == "words":
                there = there.search, there.at, *key[2:]
            some = self.tree.branches(spot)
            if some and there not in (one.key for one in some):
                there = some[min(place, len(some) - 1)].key
            if there:
                self._chosen[spot] = there

    def step(self, by: int) -> bool:
        """Choose the next branch of the text, or the one before."""
        some = self.branches()
        now = self.at(self.here, some)
        new = min(max(now + by, 0), len(some) - 1)
        if not some:
            return False
        self.pick(some[new])
        return new != now

    def position(self, spot: Spot | None) -> int | None:
        """Where a text stands on the way already."""
        if spot is None:
            return None
        name = self.tree.name(spot)
        return next((n for n, some in enumerate(self.spots) if self.tree.name(some) == name), None)

    def back(self, to: int | None = None) -> bool:
        """Go up to the text before, or to the one at a position of the way."""
        to = len(self.spots) - 2 if to is None else to
        if not 0 <= to < len(self.spots) - 1:
            return False
        self._up(to)
        self._by_hand()
        return True

    def _up(self, to: int) -> None:
        self.spots = self.spots[: to + 1]
        self._base = min(self._base, to)

    def enter(self, branch: Branch, above: int | None = None, by_hand: bool = True) -> None:
        """Go down to the text of a branch, from the last text or the one at `above`."""
        above = len(self.spots) - 1 if above is None else above
        if (there := self.position(branch.to)) is not None and there <= above:
            self.back(there)
            return
        self._up(above)
        self.choose(self.here, branch)
        self.spots.append(branch.to)
        self.read.add(self.tree.name(branch.to))
        if by_hand:
            self._base = above + 1
            self._by_hand()

    def go(self, spots: list[Spot]) -> None:
        """Take a whole way, with the branches that lead along it."""
        self.spots = spots
        self._base = len(spots) - 1
        self._by_hand()
        for spot, there in zip(spots, spots[1:], strict=False):
            name = self.tree.name(there)
            for one in self.tree.branches(spot):
                if one.to and self.tree.name(one.to) == name:
                    self.choose(spot, one)
                    break

    @property
    def question(self) -> int | None:
        """The position of the question that the text belongs to."""
        found = [n for n, spot in enumerate(self.spots) if spot.kind == "question"]
        return found[-1] if found else None

    def _is_new(self, branch: Branch) -> bool:
        return (
            branch.to is not None
            and branch.to.kind == "passage"
            and not self.tree.is_known(branch.to)
            and not self._is_read(branch.to)
            and self.position(branch.to) is None
        )

    def next(self) -> tuple[int, Branch] | None:
        """Where reading on goes: what the chosen words lead to, else the next words that were not
        followed, in this text or the nearest one above. None when all near ones are read.

        What the person has just marked or come back from is read also when it was read before.
        """
        question, last = self.question, len(self.spots) - 1
        if question is None:
            return None
        own = max(question, min(self._base, last))
        for n in range(last, question - 1, -1):
            if n >= (own if n >= own else question) + NEAR:
                continue
            some = self.tree.branches(self.spots[n])
            if not some:
                continue
            at = self.at(self.spots[n], some)
            if n == last and self._moved and self.here in self._chosen:
                there = some[at].to
                if there and (self._picked or there.kind == "passage"):
                    if self.position(there) is None:
                        return n, some[at]
            some = some[at:] + some[:at]
            if one := next((one for one in some if self._is_new(one)), None):
                return n, one
        return None

    def read_on(self) -> bool:
        """Go to the next text. At the end go back to the question and return False."""
        found = self.next()
        if self._moved:
            self.read -= self._comes_after()
            self._moved = self._picked = False
        if found:
            self.enter(found[1], found[0], by_hand=False)
            return True
        if self.question is not None:
            self._up(self.question)
            self._chosen.pop(self.here, None)  # it begins again at the first words
        self.read.clear()
        return False
