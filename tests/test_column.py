"""The tree on the screen: what is read stays where it is, and each key does one thing."""

import asyncio
import random
import threading
from contextlib import contextmanager
from dataclasses import replace

import pytest
from test_desk import Stubbed
from test_quotes import Pictures
from test_tree import search_of

from epistegraph.screen import looks, tui
from epistegraph.screen.column import Column, cut
from epistegraph.screen.originals import _SIGN, Original
from epistegraph.search import trail
from epistegraph.search.backward import Beside, Link, Node, Reasoning
from epistegraph.search.compute import Answer, Computation
from epistegraph.search.tree import NEAR, TOP
from epistegraph.sources.passage import Place
from epistegraph.store import Store

RESTS = {0: (1, 2), 1: (3,), 2: (4,), 3: (5,), 4: (), 5: (6,), 6: (), 7: (), 8: ()}
FILL = " It holds under the conditions named before, whatever the choice was that was made there."


@pytest.fixture
def screen(tmp_path, library, model_of, monkeypatch):
    """The app with the stub library, which finds passages without a network."""
    for name in tui.config.NAMES:
        monkeypatch.delenv(tui.config.variable_of(name), raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("EPISTEGRAPH_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(looks, "ask_terminal", lambda: looks.Terminal(True, "", (10, 21)))
    monkeypatch.setattr(tui, "can_show", lambda *_: False)
    monkeypatch.setattr(tui.setup, "lacks", lambda _: [])
    monkeypatch.setattr(type(tui.config.read()), "has_library", True)
    model = model_of(RESTS)
    library.texts |= {some.place: some.text for some in model.passages.values()}
    desk = Stubbed(tmp_path, library, model)
    monkeypatch.setattr(desk, "check", lambda: [])

    @contextmanager
    def at_desk(*_):
        yield desk

    monkeypatch.setattr(tui, "at_desk", at_desk)
    made = tui.Tui("me")
    made.model, made.shelf = model, library
    made.state_file = tmp_path / "state.sqlite"
    return made


def keep(app, search):
    """Put a search into the store of the app."""
    for node in search.nodes[1:]:
        node.id = None
        app.shelf.texts[node.place] = node.text
    search.id = None
    with Store(app.state_file, "map") as store:
        trail.save(store, search, "me")
    return search


def drive(app, run, size=(120, 34)):
    """Run the app, and `run` with something that presses keys and waits for the work."""

    async def go():
        async with app.run_test(size=size) as pilot:

            async def press(*keys):
                for key in keys:
                    await pilot.press("space" if key == " " else key)
                await rest()

            async def rest():
                for _ in range(200):
                    await pilot.pause()
                    column = app.column
                    if not (app.growth or app._loading or column._sliding):
                        return
                    await asyncio.sleep(0.01)
                raise AssertionError("the work does not end")

            await pilot.pause(0.25)
            await rest()
            await run(press, pilot)

    asyncio.run(go())


def seen(app) -> list[str]:
    """What stands in the column."""
    return [strip.text.rstrip() for strip in app.column._lines]


def shown(app) -> str:
    return "\n".join(seen(app))


def below_line(app) -> str:
    line = app.query_one("#line" if app.query_one("#line").display else "#state")
    return str(line.render())


def beside_bar(app) -> str:
    return "\n".join(row.split("▌", 1)[1].strip() for row in seen(app) if "▌" in row)


def test_a_question_grows_and_is_read_on(screen):
    async def run(press, _):
        await press(*"why 1", "enter")
        assert "? why 1" in beside_bar(screen)
        assert "Book, p. 0" in shown(screen)
        assert "Space read on" in below_line(screen)
        await press("space")
        assert beside_bar(screen).startswith("Book, p. 0")
        assert "Passage number1x says" in shown(screen)  # what its first words lead to
        await press("space", "left", "left", "left")
        assert screen.column.way.here == TOP and "? why 1" in shown(screen)

    drive(screen, run)


def test_a_question_is_one_step_and_the_person_grows_it(screen):
    async def run(press, _):
        screen.desk._settings = replace(screen.desk._settings, most_calls=None)
        await press(*"why 1", "enter", "space")
        assert beside_bar(screen).startswith("Book, p. 0")
        assert "not looked for yet" in shown(screen)
        assert "→ look for it" in below_line(screen)
        assert "Passage number1x says" not in shown(screen)
        await press("space")
        assert "All read, 2 phrases are open" in str(screen.line.placeholder)
        await press("tab", "right", "right")
        assert "Passage number1x says" in shown(screen)
        assert "Passage number3x says" not in shown(screen)

    drive(screen, run)


def test_space_ends_in_a_line_for_the_own_words(screen):
    keep(screen, search_of(1, "What is term 1?", {0: (1,), 1: ()}))

    def label():
        return str(screen.query_one("#mode").render()).strip()

    async def run(press, _):
        await press("right")
        assert label() == "Ask" and "Space read on" in below_line(screen)
        await press("space")
        assert label() == "Ask" and "Space write your own words" in below_line(screen)
        await press("space")
        for _ in range(3):  # more of them do not start all over
            assert label() == "Reason" and screen.column.way.here.kind == "question"
            assert "You have read it all" in str(screen.line.placeholder)
            assert "Tab ask a question instead" in below_line(screen)
            await press("space")
        await press("tab")
        assert label() == "Ask" and "Space read on" in below_line(screen)
        await press("tab", "right")
        assert label() == "Ask" and beside_bar(screen).startswith("Book, p. 1")
        await press("left", "right", "space", *"it is so by term 1", "enter")
        assert screen.column.way.here.kind == "reasoning"

    drive(screen, run)


def test_another_model_is_ready_at_once(screen, monkeypatch):
    """Without opening anything again, and while a search goes on."""
    keep(screen, search_of(1, "What is term 1?", {0: (1,), 1: ()}))
    monkeypatch.setattr(screen, "reopen", lambda: pytest.fail("it was opened again"))
    monkeypatch.setattr(screen.desk, "read_with", lambda some: used.append(some.read_model))
    used, said, say = [], [], screen.say
    monkeypatch.setattr(screen, "say", lambda line: said.append(line) or say(line))

    async def choose(press, pilot, name):
        await press(*"/model", "enter")
        while screen._picker is None or screen._picker.loading:
            await pilot.pause(0.02)
        await press(*name, "enter")
        for _ in range(100):
            if used and used[-1] == name and screen._said:
                return
            await pilot.pause(0.02)

    async def run(press, pilot):
        await press("right")
        await choose(press, pilot, "claude-agent:claude-opus-5-6")
        assert below_line(screen) == "Ready. Your next question uses claude-opus-5-6."
        assert not any("…" in line for line in said)
        assert screen.settings.read_model == used[-1] == "claude-agent:claude-opus-5-6"
        assert beside_bar(screen) == "? What is term 1?"
        await press("left")
        assert "all sources · claude-opus-5-6" in shown(screen)

    drive(screen, run)


def test_a_server_of_ones_own_is_added_by_its_address(screen, monkeypatch):
    from epistegraph.models import providers

    def ready(kept):
        there = kept.get("ollama").get("base_url")
        return [("ollama", "address", ["tiny"])] if there == "http://localhost:1/v1" else []

    monkeypatch.setattr(providers, "ready", ready)

    async def run(press, pilot):
        async def chosen(text):
            while screen._picker is None or screen._picker.loading:
                await pilot.pause(0.02)
            await press(*text, "enter")

        await press(*"/model", "enter")
        for text in ("another", "ollama", "http://localhost:1/v1", "tiny"):
            await chosen(text)
        for _ in range(100):
            if screen.settings.read_model == "ollama:tiny" and screen._said:
                break
            await pilot.pause(0.02)
        assert below_line(screen) == "Ready. Your next question uses tiny."

    drive(screen, run)


def test_a_note_of_something_that_is_over_does_not_come_back(screen):
    async def run(press, _):
        screen.say("Opening it …")
        screen.pick(tui.Picker("Which?", lambda _: None, choices=[tui.Choice(1, "one")]))
        screen.say("It is open.")
        await press("escape")
        assert "Opening it" not in below_line(screen)

    drive(screen, run)


def test_all_of_a_text_below_is_pale(screen):
    """Pale says one thing: that the text is not the one that is read."""
    search = search_of(1, "What is term 1?", {0: (1,), 1: ()})
    keep(screen, search)

    async def run(press, _):
        await press("right")
        first, end = screen.column._below
        rows = screen.column._rows[first:end]
        colours = {seg.style.color for row in rows for seg in row if seg.text.strip()}
        assert colours == {screen._look.soft.color}

    drive(screen, run)


def test_a_question_asked_in_a_passage_hangs_below_it(screen):
    async def run(press, _):
        await press(*"why 1", "enter", "right", *"and why", "enter")
        kinds = [spot.kind for spot in screen.column.way.spots]
        assert kinds == ["top", "question", "passage", "question"]
        assert screen.typed == ""
        await press("left")
        assert "? and why" in beside_bar(screen)  # also when nothing else goes on from there
        assert "→ open" in below_line(screen)
        await press("right")
        assert "? and why" in beside_bar(screen)
        assert screen.column.way.here.kind == "question"
        await press("ctrl+n")
        assert len(screen.texts.branches(TOP)) == 1

    drive(screen, run)


def test_a_reasoning_gets_its_sources(screen):
    async def run(press, _):
        await press(*"why 1", "enter", "tab")
        assert isinstance(screen.line, tui.Thought)
        await press(*"it is so by term3x alone", "enter")
        assert screen.column.way.here.kind == "reasoning"
        assert "✎ it is so by term3x alone" in shown(screen)
        assert "Passage number3x says" in shown(screen)
        assert screen._mode == "Ask"

    drive(screen, run)


def test_what_fails_gives_the_words_back(screen, monkeypatch):
    def fail(*_):
        raise ValueError("the model is away")

    monkeypatch.setattr(screen.desk, "ask", fail)

    async def run(press, _):
        await press(*"why 1", "enter")
        assert screen.typed == "why 1"
        assert "the model is away" in below_line(screen)
        assert screen.column.way.here == TOP and not screen.texts.branches(TOP)

    drive(screen, run)


def test_the_sign_of_a_job_goes_away_when_it_is_done(screen):
    async def run(press, pilot):
        screen.job = tui.Job("Reading a book", None)
        await pilot.pause(0.4)
        assert "Reading a book" in shown(screen)
        screen.job.ended = screen.job.began
        await pilot.pause(0.4)
        assert "Reading a book" not in shown(screen)

    drive(screen, run)


def test_a_search_goes_on_when_the_person_walks_away(screen, monkeypatch):
    go_on = asyncio.Event()
    real = screen.desk.ask

    def ask(question, report, *more):
        def slow(search, line):
            while not go_on.is_set():
                tui.time.sleep(0.01)
            report(search, line)

        return real(question, slow, *more)

    async def run(press, pilot):
        await press(*"why 1", "enter")
        monkeypatch.setattr(screen.desk, "ask", ask)
        await pilot.press("ctrl+n", *"why 7", "enter")
        await pilot.pause()
        await pilot.press("left", "down", "right", "right")
        await pilot.pause()
        assert beside_bar(screen).startswith("Book, p. 0")
        assert "Finding passages" in shown(screen).split("\n")[1]
        go_on.set()
        await press("down")
        assert beside_bar(screen).startswith("Book, p. 0")
        assert len(screen.texts.branches(TOP)) == 2

    drive(screen, run)


def test_a_gap_is_looked_for_once_the_person_says_so(screen):
    search = search_of(1, "What is term 1?", {0: (1,), 1: ()}, {1: ["term8x"]})
    keep(screen, search)

    async def run(press, _):
        await press("right", "right")
        assert "○ not looked for yet" in shown(screen)
        assert "→ look for it" in below_line(screen)
        await press("right")
        assert len(screen.column.way.spots) == 3
        assert "Passage number8x says" in shown(screen), below_line(screen)

    drive(screen, run)


def test_a_known_passage_says_so(screen):
    keep(screen, search_of(1, "What is term 1?", {0: (1,), 1: ()}))

    async def run(press, _):
        await press("right", "right", "ctrl+k")
        assert "Book, p. 1 ✓" in shown(screen)
        await press("ctrl+k")
        assert "Book, p. 1 ✓" not in shown(screen)

    drive(screen, run)


def test_a_short_title_keeps_its_page():
    assert cut("Mathematics and Its History, p. 404", 24) == "Mathematics and…, p. 404"
    assert cut("Notes on waves and more, line 12", 20) == "Notes on w…, line 12"
    assert cut("why is it so, and what then", 10) == "why is it…"


def test_many_questions_are_a_wheel(screen):
    for n in range(30):
        keep(screen, search_of(1, f"Question {n}?", {0: ()}))

    async def run(press, _):
        assert "1 / 30" in shown(screen)
        rows = [n for n, row in enumerate(seen(screen)) if "/ 30" in row]
        await press(*["down"] * 9)
        assert "10 / 30" in shown(screen) and "Question 20?" in shown(screen)
        assert sum("Question" in row for row in seen(screen)) == 9
        assert [n for n, row in enumerate(seen(screen)) if "/ 30" in row] == rows

    drive(screen, run)


def test_the_whole_tree_finds_a_text(screen):
    keep(screen, search_of(1, "What is term 1?", {0: (1,), 1: (2,), 2: ()}, {2: ["a gap here"]}))
    keep(screen, search_of(1, "And what else?", {0: (7,), 7: ()}))

    async def run(press, _):
        await press("ctrl+t")
        assert "Everything you asked" in shown(screen)
        await press("tab")
        assert "a gap here" in shown(screen) and "What is" not in shown(screen)
        await press("enter")
        assert screen.column.way.chosen().words == "a gap here"
        await press("ctrl+t", *"text 7", "enter")
        assert beside_bar(screen).startswith("Book, p. 7")
        assert screen.typed == ""

    drive(screen, run)


def test_a_computation_waits_for_a_yes_and_stands_below_its_question(screen, monkeypatch):
    keep(screen, search_of(1, "What is term 1?", {0: (1,), 1: ()}))
    answer = Answer("the asked", result="one third", checks=["It was tested."])

    def compute(line, typed, *_):
        if line != "f(x)":
            raise tui.Unreadable("no")
        return Computation(line, answer, typed, True)

    monkeypatch.setattr(screen.desk, "compute", compute)
    offered = Computation("f(x)", Answer("the asked"), "the area")
    monkeypatch.setattr(screen.desk, "translate", lambda *_: offered)

    async def run(press, _):
        await press("right", *"/compute", "enter", *"the area", "enter")
        assert "Is it this?" in shown(screen) and screen.typed == "f(x)"
        await press("enter")
        assert "one third" in shown(screen) and "It was tested." in shown(screen)
        assert [spot.kind for spot in screen.column.way.spots][1:] == ["question", "computation"]
        await press("enter")
        assert screen.typed == "f(x)" and screen._mode == "Compute"
        await press("escape", "escape", "left")
        assert "= the area" in shown(screen)

    drive(screen, run)


def test_a_tall_text_keeps_room_for_what_its_words_lead_to(screen):
    search = search_of(1, "What is term 1?", {0: (1,), 1: (2,), 2: ()})
    search.nodes[1].text += FILL * 40
    keep(screen, search)

    async def run(press, _):
        await press("right", "right")
        rows = seen(screen)
        assert any(row.strip().startswith("╌╌") for row in rows)
        assert "Text 2" in "\n".join(rows[-4:])
        assert "Space more of this text" in below_line(screen)
        before = seen(screen)
        await press("space")
        assert seen(screen) != before and len(screen.column.way.spots) == 3
        while screen.column.more:
            await press("space")
        await press("space")
        assert beside_bar(screen).startswith("Book, p. 2")

    drive(screen, run, (100, 24))


@pytest.mark.parametrize("size", [(120, 40), (80, 24), (46, 30)])
def test_the_arrows_show_every_line_of_a_long_text(screen, size):
    """Down to its end and up to its beginning, whether words are marked in it or not."""
    search = search_of(1, "What is term 1?", {0: (1, 2), 1: (), 2: (3, 4), 3: (), 4: ()})
    lines = " ".join(f"line{n} of the text goes on until its end." for n in range(130))
    search.nodes[1].text += " " + lines
    search.nodes[2].text = f"It rests on term 3. {lines} And at last on term 4."
    for need, words in zip(search.nodes[2].needs, ("term 3", "term 4"), strict=True):
        need.words = words
    keep(screen, search)
    numbers = {f"line{n}" for n in range(130)}

    async def read(press, key, column):
        found, before = set(), None
        for _ in range(150):
            found |= numbers & set(shown(screen).split())
            state = column._goal, column.way.chosen()
            if state == before:
                return found
            before = state
            await press(key)
        raise AssertionError("it does not end")

    async def run(press, _):
        screen.animation_level = "none"
        column = screen.column
        await press("right")
        for words in (None, "term 4"):
            await press("right")
            assert "↑↓ scroll" in below_line(screen)
            assert await read(press, "down", column) == numbers
            assert not column.more
            assert words is None or column.way.chosen().words == words
            assert "more of this text" not in below_line(screen)
            assert await read(press, "up", column) == numbers
            assert beside_bar(screen).startswith("Book, p.")
            await press("pagedown")
            assert column._goal > column._ends[-1][0] + 3
            at = column._goal
            await press("?", "escape")
            assert column._goal == at  # it stays where the person reads
            await press("left", "down")

    drive(screen, run, size)


def test_gone_and_odd_passages_are_shown(screen):
    search = search_of(1, "What is term 1?", {0: (1,), 1: ()})
    search.nodes.append(Node("| a | b |\n| --- | --- |\n| c | d |", "Notes", Place(9, "s", 1)))
    beside = [Beside("It is so", 2, "c"), Beside("Perhaps")]
    search.reasonings = [Reasoning(0, "It is so. Perhaps.", beside=beside, untouched=[1])]
    keep(screen, search)
    del screen.shelf.texts[Place(1, "s", 1)]

    async def run(press, _):
        await press("right", "right")
        assert "not in the source any more" in shown(screen)
        await press("left", "down", "right")
        assert "✎ It is so. Perhaps." in shown(screen)
        assert "a" in shown(screen) and "| ---" not in shown(screen)
        await press("down")
        assert "○ not in your sources" in shown(screen)
        await press("down")
        assert "not used" in shown(screen)

    drive(screen, run)


def test_a_print_takes_the_place_of_the_text_with_the_next_step(screen):
    """And it comes with every choice of words, so that a step only changes their colours."""
    search = search_of(1, "What is term 1?", {0: (1,), 1: (2, 3), 2: (), 3: ()})
    keep(screen, search)
    pictures = screen.reader.originals = Pictures()

    async def run(press, _):
        await press("right", "right")
        column = screen.column
        assert "Text 1 on" in beside_bar(screen)
        now, asked = column.wants[0], [*column.wants, *column.ahead]
        for n, some in enumerate(dict.fromkeys(asked)):
            at = tuple(range(len(some.marks)))
            pictures.made[some] = Original(0x200000 + n, 60, 5, "", at=at)
        column.refresh_texts()
        assert "Text 1 on" in beside_bar(screen)  # it is being read
        assert _SIGN in shown(screen)  # but not what stands below it
        first = column._ends[-1][0]
        await press("down")
        assert "Text 1 on" not in shown(screen)
        assert column.wants[0] in pictures.made and column.wants[0] != now
        assert column.wants[0].marks[-1][0] == "term 3"
        assert column._ends[-1][0] == first

    drive(screen, run)


@pytest.mark.parametrize("size", [(160, 42), (120, 34), (80, 24), (46, 30)])
def test_a_step_never_moves_what_is_read(screen, size):
    """Random keys in a tree with circles: the text is always seen, stays at its place in the
    column, stands there once, and other words do not scroll what fits on the screen.
    """
    chance = random.Random(size[0])
    rests = {0: (1, 2, 3)}
    rests |= {n: tuple(chance.sample(range(1, 40), chance.randrange(4))) for n in range(1, 40)}
    search = search_of(1, "What are term 1, term 2 and term 3?", rests)
    for node in search.nodes[1:]:
        node.text += FILL * chance.choice((0, 0, 1, 2, 9))
    search.reasonings = [
        Reasoning(0, f"I think {n} is so.", beside=[Beside(f"{n} is so", 1 + n, "Text")])
        for n in range(7)
    ]
    keep(screen, search)
    column: Column = screen.column
    screen.animation_level = "none"
    keys = ["up", "down", "right", "left", "space", "space", "right", "down", "home", "pagedown"]

    async def run(press, _):
        await press("right")
        is_scrolled = False
        for _ in range(100):
            was_scrolled, key = is_scrolled, chance.choice(keys)
            is_scrolled = key == "pagedown" or key == "space" and column.more > 0
            spots, ends, goal = column.way.spots, column._ends, column._goal
            chosen, below = column.way.chosen(), column._below
            await press(key)
            first, end, row = column._ends[-1]
            view, top = column._view, column._cam
            names = [column.texts.name(spot) for spot in column.way.spots]
            assert len(names) == len(set(names)), key
            same = [a == b for a, b in zip(spots, column.way.spots, strict=False)]
            for n, (is_same, was, now) in enumerate(zip(same, ends, column._ends, strict=False)):
                assert not is_same or not all(same[:n]) or was[0] == now[0], (key, n)
            if key == "right" and below and len(column.way.spots) > len(spots) > 1:
                assert column._ends[-1][0] == below[0]
            if key in ("up", "down"):
                assert spots == column.way.spots
                is_scrolled = column.way.chosen() == chosen and goal != column._goal
                if end - first <= view - 2:
                    assert goal == column._goal or was_scrolled or is_scrolled
                    assert top <= first and end <= top + view, key
            if not is_scrolled:
                assert top <= row < top + view, (key, row, top, view)
                if end - first <= view - 2:
                    assert top <= first and end <= top + view, key
            assert len(column._lines) == column.size.height
            question = column.way.question
            if key == "space" and question is not None and chosen:
                assert len(column.way.spots) - 1 - question <= NEAR + len(spots)

    drive(screen, run, size)


def texts_in(app):
    """What the store has, without the passages, which always stay."""
    with Store(app.state_file, "map") as store:
        names = ("search", "need", "link", "reasoning", "refused")
        return [sorted(store.db.execute(f"SELECT * FROM {name}"), key=repr) for name in names]


def test_a_passage_is_removed_and_comes_back(screen):
    keep(screen, search_of(1, "What is term 1?", {0: (1, 2), 1: (3,), 2: (), 3: ()}))
    before = texts_in(screen)

    async def run(press, _):
        await press("right", "right", "right")
        assert "Text 3 on" in beside_bar(screen)
        await press("ctrl+d")
        assert "Text 1 on" in beside_bar(screen) and "not looked for yet" in shown(screen)
        assert "Removed Book, p. 3. Ctrl+Z brings it back." in below_line(screen)
        await press("ctrl+d")
        assert "? What is term 1?" in beside_bar(screen)
        assert texts_in(screen) != before
        await press("ctrl+z", "ctrl+z")
        assert "Text 3 on" in beside_bar(screen)
        assert "Book, p. 3 is back." in below_line(screen)
        assert texts_in(screen) == before
        await press("ctrl+z")
        assert "Nothing was removed" in below_line(screen)

    drive(screen, run)


def test_a_question_is_removed_with_the_next_one_chosen(screen):
    for n in range(12):
        keep(screen, search_of(1, f"Question {n}?", {0: (1,), 1: ()}))

    async def run(press, _):
        await press("down", "down", "ctrl+d")  # from 11, the newest, to 9
        assert "Removed “Question 9?”." in below_line(screen)
        assert "Question 9?" not in shown(screen)
        assert screen.texts.text(screen.column.way.chosen().to) == "Question 8?"
        await press("ctrl+z")
        assert "? Question 9?" in beside_bar(screen)

    drive(screen, run)


def test_the_own_words_are_only_removed_after_a_yes(screen):
    search = search_of(1, "What is term 1?", {0: (1,), 1: ()})
    search.reasonings = [Reasoning(1, "I think it is so.", beside=[Beside("so")])]
    keep(screen, search)
    before = texts_in(screen)

    async def run(press, _):
        await press("right", "right", "ctrl+d")
        assert "Remove Book, p. 1 with 1 reasoning below it?" in str(
            screen.query_one("#title").render()
        )
        await press("enter")
        assert texts_in(screen) == before and "Text 1 on" in beside_bar(screen)
        await press("ctrl+d", "escape")
        assert texts_in(screen) == before
        await press("ctrl+d", "down", "enter")
        assert "? What is term 1?" in beside_bar(screen)
        await press("ctrl+z")
        assert texts_in(screen) == before and "Text 1 on" in beside_bar(screen)

    drive(screen, run)


def test_the_whole_tree_and_the_list_of_questions_remove_too(screen):
    keep(screen, search_of(1, "What is term 1?", {0: (1, 2), 1: (), 2: ()}))
    keep(screen, search_of(1, "Another one?", {0: (1,), 1: ()}))

    async def run(press, _):
        await press("ctrl+t", *"Text 2")
        assert "“term 2”" in shown(screen)
        await press("ctrl+d")
        assert "“term 2”" not in shown(screen)
        assert "Removed Book, p. 2." in below_line(screen)
        assert screen.typed == "Text 2"
        await press("ctrl+z", "escape", "ctrl+o", "down", "ctrl+d")
        assert [some.title for some in screen._shown] == ["Another one?"]
        assert "Removed “What is term 1?”" in str(screen.query_one("#state").render())
        await press("ctrl+z")
        assert [some.title for some in screen._shown] == ["Another one?", "What is term 1?"]

    drive(screen, run)


def test_the_keys_still_change_what_is_typed(screen):
    keep(screen, search_of(1, "What is term 1?", {0: (1,), 1: ()}))
    before = texts_in(screen)

    async def run(press, _):
        await press("right", *"why", "home", "ctrl+d")
        assert screen.typed == "hy"
        await press("escape", "tab", *"my words", "home", "ctrl+d")
        assert screen.typed == "y words"
        await press("ctrl+z")
        assert screen.typed.endswith("y words") and texts_in(screen) == before

    drive(screen, run)


@pytest.mark.parametrize("seed", range(2))
def test_removing_with_any_keys_keeps_the_way_whole(screen, seed):
    dice = random.Random(seed)
    for n in range(4):
        rests = {0: (1, 2), 1: (3, 4), 2: (4,), 3: (5,), 4: (1,), 5: ()}
        search = search_of(1, f"Question {n}?", rests, {3: ["a gap"]})
        search.reasonings = [
            Reasoning(1, "It is so.", beside=[Beside("so", 5, "Text")], untouched=[2])
        ]
        keep(screen, search)
    before = texts_in(screen)

    async def run(press, _):
        moves = ["right"] * 3 + ["left", "up", "down", "space", "ctrl+t", "ctrl+z"]
        for _ in range(45):
            key = dice.choice([*moves, "ctrl+d", "ctrl+d"])
            await press(key)
            if screen._picker:
                await press("down", "enter")
            way = screen.column.way
            for above, below in zip(way.spots, way.spots[1:], strict=False):
                names = [
                    screen.texts.name(one.to) for one in screen.texts.branches(above) if one.to
                ]
                assert screen.texts.name(below) in names
        while screen._removed:
            if screen.is_typing:
                await press("escape")
            await press("ctrl+z")
        assert texts_in(screen) == before

    drive(screen, run)


@pytest.mark.parametrize("size", [(170, 40), (80, 24)])
def test_a_long_question_stays_as_wide_as_the_texts(screen, size):
    keep(screen, search_of(1, "What is term 1?", {0: (1,), 1: ()}))
    asked = "why does the energy of a photon rest on its frequency " * 3

    async def run(press, _):
        await press("right", *asked)
        line, column = screen.line, screen.column
        assert screen.typed == asked
        assert line.region.right <= column.region.x + column.left + column.room
        assert line.size.height >= 2 and line.wrapped_document.height == line.size.height
        await press("up")
        assert screen.typed == asked and line.cursor_location[1] < len(asked)

    drive(screen, run, size)


def test_a_command_has_the_line_until_it_is_gone(screen):
    async def run(press, _):
        await press(*"/the")
        assert screen.typed == "/the" and isinstance(screen.line, tui.Composer)
        assert screen._shown[0].title == "/theme"
        await press("escape", *"why")
        assert screen.typed == "why" and isinstance(screen.line, tui.Thought)
        await press("escape", *"/t", "backspace", "backspace", *"so")
        assert screen.typed == "so" and isinstance(screen.line, tui.Thought)
        assert not screen._shown

    drive(screen, run)


def test_a_pasted_text_is_one_question(screen):
    async def run(press, pilot):
        screen.line.insert("why 1\nand more")
        await press("enter")
        assert "? why 1 and more" in shown(screen)
        screen.line.insert("/theme")
        await pilot.pause()
        await press()
        assert isinstance(screen.line, tui.Composer) and screen._shown[0].title == "/theme"

    drive(screen, run)


@pytest.mark.parametrize("asked", ["short?", "a long question " * 12])
def test_what_alone_hangs_below_a_text_is_always_seen(screen, asked):
    search = search_of(1, "What is term 1?", {0: (1,), 1: ()})
    search.reasonings = [Reasoning(1, asked, beside=[Beside("so")])]
    keep(screen, search)

    async def run(press, _):
        await press("right", "right")
        assert f"✎ {asked[:6]}" in beside_bar(screen)

    drive(screen, run)


def test_space_waits_for_a_search_and_then_begins_at_its_first_passage(screen, monkeypatch):
    step = threading.Semaphore(0)

    def ask(question, report, *_):
        search = search_of(0, question, {0: (1, 2), 1: (), 2: ()})
        search.id = None
        needs = search.nodes[0].needs
        links = [need.links for need in needs]
        for need in needs:
            need.links = []
        for n in (None, 1, 0):  # the passage for the first words comes last
            if n is not None:
                needs[n].links = links[n]
            report(search, "")
            step.acquire()
        keep(screen, search)
        report(search, "")
        return search

    monkeypatch.setattr(screen.desk, "ask", ask)

    def chosen():
        return screen.column.way.chosen().words

    async def run(press, pilot):
        async def until(there):
            for _ in range(200):
                await pilot.pause(0.01)
                if there():
                    return
            raise AssertionError(shown(screen))

        await pilot.press(*["space" if c == " " else c for c in "term 1 and term 2"], "enter")
        await until(lambda: "Esc stop the search" in below_line(screen))
        await pilot.press("space")
        assert "still being found" in below_line(screen)
        step.release()
        await until(lambda: chosen() == "term 2")
        assert "Space read on" in below_line(screen)
        step.release()
        await until(lambda: chosen() == "term 1")
        step.release()
        await press("space")
        assert "Text 1 on" in beside_bar(screen)
        await press("space")
        assert "Text 2 on" in beside_bar(screen)
        assert "Space write your own words" in below_line(screen)

    drive(screen, run)


def test_a_question_that_finds_its_own_passage_shows_what_is_new(screen):
    asked = search_of(2, "And why?", {0: (1,), 1: (8,), 8: ()}, {0: ["And why"], 1: ["a gap"]})
    first = search_of(1, "What is term 1?", {0: (1,), 1: ()})
    first.nodes[1].text = asked.nodes[1].text
    keep(screen, first)
    asked.parent, asked.under = first.id, first.nodes[1].id
    keep(screen, asked)

    async def run(press, _):
        await press("right", "right", "right")
        assert screen.column.way.here.kind == "question"
        text = beside_bar(screen)
        assert "○ nothing found beyond p. 1, which rests on:" in text
        assert "¶ “term 8”  → p. 8" in text
        assert "○ “a gap”  not found" in text or "○ “a gap”  not looked for yet" in text
        assert "“And why”" not in text
        await press("space")
        assert screen.column.texts.node(screen.column.way.here).place.page == 8

    drive(screen, run)


def one_step(app, rests, opened):
    """A kept search in which only the phrases that lead to `opened` were looked for."""
    search = search_of(1, "Why?", rests)
    for node in search.nodes:
        for need in node.needs:
            if any(search.nodes[link.node].place.page not in opened for link in need.links):
                need.links, need.looked = [], False
    return keep(app, search)


@pytest.fixture
def lookups(screen, monkeypatch):
    """Lets the test say when a phrase is found, and notes the phrases in their order."""
    step, asked = threading.Semaphore(0), []

    def grow(search, some, report):
        asked.append(" + ".join(need.words for _, need in some))
        report(search, "")
        while not step.acquire(timeout=0.01):
            report(search, "")  # it raises when the person stops it
        for _, need in some:
            page = int(need.words.split()[-1])
            if page != 4:  # the sources do not have this one
                place = Place(page, "s", 1)
                search.nodes.append(Node(f"Text {page}.", f"Book, p. {page}", place))
                need.links.append(Link(len(search.nodes) - 1, "Text"))
            need.looked = True
        report(search, "")

    monkeypatch.setattr(screen.desk, "grow", grow)
    return step, asked


def test_the_phrases_that_wait_are_looked_for_together(screen, lookups):
    step, asked = lookups
    one_step(screen, {0: (1,), 1: (2, 3, 4), 2: (), 3: (), 4: ()}, {1})

    async def run(press, pilot):
        await press("right", "space")
        for key in ("right", "down", "right", "down", "right", "right"):
            await pilot.press(key)
            await pilot.pause(0.05)
        assert asked == ["term 2"]
        assert "looked for already" in below_line(screen)
        assert "waits for its turn" in shown(screen)
        await pilot.pause(0.15)
        assert "2 more wait" in screen.column.doing
        step.release()
        await pilot.pause(0.2)
        assert asked == ["term 2", "term 3 + term 4"] and not screen.column.waiting
        assert "Looking for 2 phrases" in screen.column.doing
        assert "waits for its turn" not in shown(screen)
        step.release()
        await press("up")
        assert "Text 3." in shown(screen)
        await press("down")
        assert "not in your sources" in shown(screen)

    drive(screen, run)


def test_escape_stops_the_phrases_that_wait_too(screen, lookups):
    step, asked = lookups
    one_step(screen, {0: (1,), 1: (2, 3), 2: (), 3: ()}, {1})

    async def run(press, pilot):
        await press("right", "space")
        for key in ("right", "down", "right"):
            await pilot.press(key)
            await pilot.pause(0.05)
        await press("escape")
        assert asked == ["term 2"] and not screen.column.waiting
        assert "not looked for yet" in shown(screen)
        await pilot.pause(0.1)
        assert screen.growth is None
        step.release()
        await press("right")  # and it can be looked for again
        assert asked == ["term 2", "term 3"] and "Text 3." in shown(screen)

    drive(screen, run)


def test_at_the_end_a_key_leads_to_an_open_phrase(screen, lookups):
    step, asked = lookups
    one_step(screen, {0: (1, 2), 1: (), 2: (3, 5), 3: (), 5: ()}, {1, 2})

    async def run(press, _):
        await press("right", "space", "space", "space")
        assert "2 phrases are open" in str(screen.line.placeholder)
        assert "→ to an open phrase" in below_line(screen)
        await press("right")
        assert beside_bar(screen).startswith("Book, p. 2") and not asked
        assert screen.column.way.chosen().words == "term 3"
        assert "→ look for it" in below_line(screen)
        step.release()
        await press("right")
        assert asked == ["term 3"] and "Text 3." in shown(screen)

    drive(screen, run)


def test_open_phrases_have_another_mark_than_those_that_lead_on(screen):
    one_step(screen, {0: (1,), 1: (2, 3, 4), 2: (), 3: (), 4: ()}, {1, 2})

    async def run(press, _):
        await press("right", "space", "down")
        column = screen.column
        some = column.way.branches()
        marks = dict(column._marks(some, column.way.chosen(), "at"))
        look = column.look
        assert marks["term 2"].color == look.link.color and marks["term 2"].underline
        assert marks["term 4"].color == look.text.color and marks["term 4"].underline
        assert look.link.color != look.text.color

    drive(screen, run)


def test_the_commands_are_a_short_list_that_explains_the_marked_one(screen):
    async def run(press, pilot):
        await press("/")
        choices = screen.query_one("#choices")

        def said():
            return [str(option.prompt).split() for option in choices.options]

        assert choices.size.height == tui._QUIET < len(said())
        assert not screen.query_one("#title").display and not screen.query_one("#hint").display
        assert [n for n, words in enumerate(said()) if len(words) > 1] == [0]
        await press("down", "down")
        assert [n for n, words in enumerate(said()) if len(words) > 1] == [2]
        await press(*"theme")
        assert said()[0][:2] == ["/theme", "change"]
        assert choices.region.x == screen.column.left
        await press("enter")  # what it opens says what it asks
        assert screen.query_one("#title").display and screen.query_one("#hint").display

    drive(screen, run)
