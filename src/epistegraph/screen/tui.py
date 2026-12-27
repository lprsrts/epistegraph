"""The screen of `epistegraph tui`: a composer at the bottom, and a search above it.

A search shows passages of the sources: as a path, in the order to read them, or as a graph, in
which each passage opens to the phrases it needs and the passages that give them. What a model
wrote is never shown. Before the first question it lists the earlier searches. A slash in the
composer opens the commands, and their pickers stand between the search and the composer.
"""

import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import batched
from pathlib import Path
from typing import Any, ClassVar

from rich.console import Group, RenderableType
from rich.padding import Padding
from rich.rule import Rule
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.fuzzy import Matcher
from textual.timer import Timer
from textual.widgets import DirectoryTree, Input, OptionList, SelectionList, Static
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

from .. import config, system
from ..models import jobs, manage, setup
from ..search.backward import Node, Search
from ..search.compute import Computation, Unreadable
from ..search.desk import at_desk
from ..sources import far, sending, source
from ..sources.cuttings import Wanted
from ..sources.link import source_of
from ..sources.passage import Place
from ..wording import why_failed
from . import looks, markdown, tables, typeset
from .commands import Commands
from .originals import Formula, Original, Originals, Sized, can_show
from .picker import Choice, Line, Picker, closest, laid_out

# The layout follows the window. All of its width is used.
_NARROW = 90  # columns of a window in which each depth moves less to the right
_BESIDE = 110  # columns of text from which a passage stands beside the words that it speaks to
_SHORT = 30  # rows of a window in which no row is left empty
_MORE = " …"  # where a text goes on
_STEPS = 6  # of the running search that are shown, the last ones
_FIGURE = 44  # columns of a figure at least, when more than one stand side by side
_PRINTED = 120  # columns of a printed passage at most, which is wider than a page is printed
_ASK = "Ask in plain words, or type / for the commands"
_PROGRAM = """
import sys
from epistegraph.cli import main
try:
    main()
except KeyboardInterrupt:
    sys.exit("It was given up. The same command goes on with it.")
"""
_AGREE = "Run it again with --yes to agree."


@dataclass(frozen=True, slots=True)
class _Typed:
    """What was typed, as the answer to a picker that takes any text."""

    text: str


class Stopped(Exception):
    """The person asked something else or left, so the work must not go on."""


type Way = tuple[int | tuple[int, int], ...]
"""Leads from the question (0) down to a passage, by turns over a step and to a passage, by its
position in the search. A step is a phrase that the passage above needs, by its number there, or a
reasoning, by its number in the search, with the number of the passage beside it."""


@dataclass(frozen=True, slots=True)
class Row:
    """A line of the list.

    `path` leads to a passage, or ends with the phrase of the line. Whatever stands beside a
    reasoning is such a passage too, so that all keys work on it at any depth. `search` is the
    number of a search that the line opens instead, `figures` are the numbers of those that stand
    side by side in it, and `line` is one to compute.
    """

    path: Way = ()
    search: int | None = None
    figures: tuple[int, ...] = ()
    line: str = ""

    @property
    def node(self) -> int:
        """The passage of the line, or the one with the phrase of the line."""
        return self.path[-1] if len(self.path) % 2 else self.path[-2]

    @property
    def phrase(self) -> int | None:
        return self.path[-1] if self.path and len(self.path) % 2 == 0 else None


@dataclass(slots=True)
class Job:
    """Work on the sources. It is a program of its own, so that it can be stopped at any time."""

    title: str
    process: subprocess.Popen[str]
    began: float = field(default_factory=time.monotonic)
    ended: float | None = None
    stopped: bool = False
    lines: list[str] = field(default_factory=list)

    def state(self) -> str:
        spent = _time((self.ended or time.monotonic()) - self.began)
        if self.ended is None:
            return f"running for {spent}"
        if self.stopped:
            return f"stopped after {spent}"
        return f"done in {spent}" if not self.process.returncode else f"ended with errors, {spent}"

    def stop(self) -> None:
        if self.ended is None:
            self.stopped = True
            system.interrupt(self.process)  # the reader of a PDF file ends too

    def leave(self) -> None:
        """End it with the screen. A reading on the other computer goes on."""
        if self.ended is None and any(line.endswith(sending.GOES_ON) for line in self.lines):
            self.process.kill()  # so that it cannot tell the other computer to stop
        else:
            self.stop()


def _short(text: str, most: int = 160) -> str:
    """The beginning of a text, on one line."""
    return _beginning(" ".join(text.split()), most)


def _beginning(text: str, most: int = 160) -> str:
    """The beginning of a text as it is written. A formula is not cut apart, unless the text begins
    with it, and no row of a table.
    """
    if len(text) <= most:
        return text
    end = max(text.rfind(" ", 0, most), text.rfind("\n", 0, most), 0) or most
    for first, last, _, _ in typeset.formulas(text):
        if 0 < first < end < last:
            end = first
    for table in tables.find(text):
        if table.start < end < table.end:
            end = text.find("\n", max(end, table.rows[0][0][0] if table.rows else end))
            end = end if 0 <= end < table.end else table.end
    return text if end >= len(text) else text[:end].rstrip() + _MORE


def _is_as_typed(style: Style | str) -> bool:
    return isinstance(style, Style) and markdown.AS_TYPED in style.meta


def _spinner() -> str:
    return "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.monotonic() * 5) % 10]


def _time(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds // 60:.0f} min {seconds % 60:.0f} s"


class Graph(OptionList):
    """The lines. Going up from the composer leads here, typing leads back."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("right", "app.open"),
        Binding("left", "app.close"),
        Binding("ctrl+r", "app.reason"),
        Binding("ctrl+k", "app.know"),
        Binding("escape", "app.compose_question"),
    ]

    def on_click(self, event: events.Click) -> None:
        """Choose the figure below the mouse, before the list opens the line."""
        if (at := event.style.meta.get("option")) is not None:
            self.app.choose_figure(at, event.x)

    def on_key(self, event: events.Key) -> None:
        if event.is_printable and event.character:
            event.stop()
            if event.character != "/":
                self.app.point()
            composer = self.app.query_one(Composer)
            composer.focus()
            composer.insert_text_at_cursor(event.character)


class Files(DirectoryTree):
    """The files of the computer. Enter chooses, Space opens a folder, typing leads back."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "app.stop", "Back")]
    auto_expand = False

    def filter_paths(self, paths: Any) -> Any:
        return [path for path in paths if not path.name.startswith(".")]

    def on_key(self, event: events.Key) -> None:
        if event.is_printable and event.character and event.character != " ":
            event.stop()
            composer = self.app.query_one(Composer)
            composer.focus()
            composer.insert_text_at_cursor(event.character)


class Composer(Input):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "submit", "Ask"),
        Binding("up", "app.up", "Up"),
        Binding("down", "app.down", "Down", show=False),
        Binding("tab", "app.complete", "Complete", show=False),
        Binding("escape", "app.stop", "Stop"),
    ]

    def on_key(self, event: events.Key) -> None:
        if event.key == "space" and self.app.tick():
            event.stop()
            event.prevent_default()


class Tui(App[None]):
    """The screen of a person. The work is done by `desk`, in threads of their own."""

    TITLE = "Epistegraph"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Graph {
        height: 1fr; border: none; padding: 1 1 0 1; background: transparent;
        scrollbar-size-vertical: 1; scrollbar-background: $background;
        scrollbar-background-hover: $background; scrollbar-background-active: $background;
        scrollbar-color: $line; scrollbar-color-hover: $soft;
        scrollbar-color-active: $primary;
        & > .option-list--option-disabled { color: $text; }
        & > .option-list--option-hover { background: $near; }
        & > .option-list--option-highlighted {
            color: $foreground; background: $near; text-style: none;
        }
        &:focus { background-tint: transparent; }
        &:focus > .option-list--option-highlighted {
            color: $foreground; background: $chosen; text-style: none;
        }
    }
    #foot { height: auto; }
    #steps { height: auto; padding: 0 2; margin-top: 1; }
    #picker { height: auto; border: round $line; padding: 0 1; }
    #picker OptionList, #picker SelectionList, #picker Files {
        border: none; padding: 0; background: transparent;
        text-wrap: nowrap; text-overflow: ellipsis; scrollbar-size-vertical: 1;
        scrollbar-background: $background; scrollbar-background-hover: $background;
        scrollbar-color: $line; scrollbar-color-hover: $soft; scrollbar-color-active: $primary;
    }
    #picker .option-list--option-highlighted {
        color: $foreground; background: $chosen; text-style: none;
    }
    #picker SelectionList > .selection-list--button { color: $ground; background: $ground; }
    #picker SelectionList > .selection-list--button-highlighted {
        color: $ground; background: $ground;
    }
    #picker SelectionList:ansi > .selection-list--button-selected { background: $line; }
    #picker SelectionList:ansi > .selection-list--button-selected-highlighted {
        background: $line;
    }
    #title { text-style: bold; }
    #whole { height: auto; min-height: 2; max-height: 6; color: $soft; margin-top: 1; }
    #hint { color: $soft; }
    #state { height: auto; padding: 0 2; margin-top: 1; color: $soft; }
    #line {
        height: auto; padding: 0 2; color: $soft;
        link-style: none; link-color: $soft; link-background: transparent;
        link-background-hover: $chosen;
        link-color-hover: $foreground; link-style-hover: none;
    }
    #bar { height: auto; padding: 0 2; margin-bottom: 1; color: $soft; }
    .short Graph { padding-top: 0; }
    .short #steps, .short #whole, .short #state { margin-top: 0; }
    .short #bar { margin-bottom: 0; }
    Composer { border: round $line; background: transparent; }
    Composer > .input--placeholder { color: $soft; text-style: none; }
    Composer:ansi > .input--cursor {
        color: ansi_default; background: ansi_default; text-style: reverse;
    }
    Composer:focus { border: round $primary; background-tint: transparent; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+n", "new", "", priority=True),
        Binding("ctrl+o", "searches", "", priority=True),
        Binding("ctrl+p", "turn", "", priority=True),
        Binding("ctrl+q", "leave", "", priority=True),
        # Sent by the terminal, not by a person.
        Binding(looks.DARK_KEY, "daylight(False)", "", priority=True),
        Binding(looks.LIGHT_KEY, "daylight(True)", "", priority=True),
    ]

    def __init__(self, person: str) -> None:
        self._look = looks.Look.of(looks.NIGHT)  # needed for the first CSS
        self._terminal = looks.ask_terminal()
        self._dark = self._terminal.is_dark
        self._light = not self._dark  # what it has said last
        self._listener = looks.Listener()
        self._turning: Timer | None = None  # runs until the terminal has its new colours
        super().__init__()
        for some in looks.THEMES.values():
            self.register_theme(some)
        self._person = person
        self._originals: Originals | None = None  # when the terminal can show pictures
        self._one_at_a_time = threading.Lock()  # for the pictures
        self.search: Search | None = None  # the one on the screen
        self.job: Job | None = None  # the last work on the sources
        self._figure = 0  # the number of the chosen one, among those that stand side by side
        self._opened: set[Way] = set()
        self._told: set[int] = set()  # the passages whose branches the path shows already
        self._deep: set[Wanted] = set()  # passages and quotes to show as printed
        self._formulas: set[Formula] = set()  # those of the texts on the screen
        self._kinds: dict[int, str] = {}  # what the sources with lines are, by their numbers
        self._unknown: set[int] = set()  # those of which only the other computer can say it
        self._rows: list[Row] = []
        self._width, self._height = 104, 40  # of the window
        self._resized: Timer | None = None  # runs while the size of the window changes
        self._listed: list[tuple[Row | None, RenderableType, int]] = []  # the earlier searches
        self._work = 0  # the number of the last work; one with another number is not wanted
        self._working = False
        self._pointed: int | None = None  # the passage that the question in the composer is about
        self._offered: Way | None = None  # the line where Right would search
        self._as_path = True  # or as a graph
        self._aim: int | None = None  # the phrase to go to when the search is open
        self._from: int | None = None  # the search that the person comes back from
        self._writing: int | None = None  # the passage that the person writes about
        self._summing = False  # what is typed is to be computed
        self._sum: Computation | None = None  # the one that waits for the person to agree
        self._sums: list[Computation] = []  # those outside a search, on the screen
        self._doing: tuple[str, float] | None = None  # the computing that runs, and since when
        self._picker: Picker | None = None
        self._shown: list[Choice] = []  # the choices in the list
        self._lines: list[Line] = []  # and how they are drawn
        self._asked = 0.0  # when the picker came
        self._draft = ""  # what was in the composer before the picker
        self._said = self._said_before = ""  # the line above the composer, now and before it
        self._servers: list[tuple[str, str]] = []  # each with what is wrong, none before the look
        self._open_desk()
        self.dress(self.settings.theme)
        self._commands = Commands(self)

    def get_theme_variable_defaults(self) -> dict[str, str]:
        return self._look.variables

    def dress(self, name: str) -> None:
        """Take on a look. A name that is not known counts as `looks.AUTO`."""
        if name not in looks.NAMES:
            name = self.settings.theme_dark if self._dark else self.settings.theme_light
        if name not in looks.NAMES:  # set by hand, and wrong
            name = looks.TERMINAL
        if name == looks.TERMINAL:
            theme = looks.native(self._terminal)
        else:
            theme = looks.THEMES[name]
        if theme == self.current_theme:
            return
        if name == looks.TERMINAL:
            self._look = looks.Look.native(self._terminal)
            self.register_theme(theme)
        else:
            self._look = looks.Look.of(theme)
        self.theme = theme.name
        if self.is_running:
            self.show_bar()
            self._tell_line()
            if self._working:  # what is found comes with its colours
                return
            if self.search is None:
                self._list_searches()
            else:
                self._show()
            if self._resized:
                self._resized.stop()
            self._resized = self.set_timer(0.4, self._show_originals)  # once, when the look stays

    def action_daylight(self, light: bool) -> None:
        """The terminal says that it is light or dark, at the start and when it turns."""
        self._light = light
        if self._turning:
            self._turning.stop()
        self._turning = self.set_timer(0.3, self._turn)  # when it has its new colours

    def _turn(self) -> None:
        """Ask the terminal for its colours, when it is not as the screen is."""
        if self._light != self._dark:
            return
        if self._listener.waits:  # for what it was before
            self._turning = self.set_timer(0.1, self._turn)
        else:
            self._listener.ask(self._send, partial(self.call_later, self._turned))

    def _turned(self, new: looks.Terminal) -> None:
        """Take on the colours of the terminal. Its background counts more than what it says: one
        with the same colours by day and by night can say how the computer is.
        """
        self._dark = new.is_dark if new.ground else not self._light
        self._terminal = replace(
            new, is_dark=self._dark, name=self._terminal.name, cell=self._terminal.cell
        )
        if self._picker is None or self._picker.seen is None:
            self.dress(self.settings.theme)

    def _open_desk(self) -> None:
        self.settings = config.read()
        self._at_desk = at_desk(self.settings, self._person)
        self.desk = self._at_desk.__enter__()
        if self.settings.has_library:
            try:
                self.desk.remember()
            except (OSError, ValueError, sqlite3.Error):
                pass  # the list of searches says why, and the screen can repair it
        self._forget_originals()
        if can_show(self._terminal.name):
            some = self.settings
            self._originals = Originals(
                some.map,
                some.figures,
                some.sources,
                some.reader,
                self.desk.there,
                self._terminal.cell,
            )

    def _forget_originals(self) -> None:
        if self._originals:
            self._send(self._originals.drop())

    def compose(self) -> ComposeResult:
        yield Graph()
        with Vertical(id="foot"):
            yield Static(id="steps")
            with Vertical(id="picker"):
                yield Static(id="title", markup=False)
                yield OptionList(id="choices")
                yield SelectionList(id="ticks")
                yield Files("~")
                yield Static(id="whole", markup=False)
                yield Static(id="hint", markup=False)
            yield Static(id="state", markup=False)
            # Without `select_on_focus`, which would let the second letter replace the first.
            yield Composer(placeholder=_ASK, select_on_focus=False)
            yield Static(id="line")
            yield Static(id="bar", markup=False)

    def on_mount(self) -> None:
        self.query_one("#choices").can_focus = False
        self.query_one("#ticks").can_focus = False
        self.query_one("#picker").display = False
        self.query_one("#steps").display = False
        self.query_one(Composer).focus()
        self._send(looks.TELL)
        self._list_searches()
        self.set_interval(0.2, self._show_steps)
        self.show_bar()
        self.later(self.look_at_servers)
        self.later(lambda: setup.lacks(self.settings), self._welcome)

    def _welcome(self, lacks: list[jobs.Job]) -> None:
        """Offer the setup on the first start, unless the person is doing something already."""
        if lacks and self._picker is None and not self.query_one(Composer).value:
            self._commands.setup()

    def on_unmount(self) -> None:
        self._work += 1  # so that work does not go on
        if self.job:
            self.job.leave()
        self._forget_originals()
        self._send(looks.TELL_NO_MORE)
        self._at_desk.__exit__(None, None, None)

    # What the commands use.

    def reopen(self) -> None:
        """Take over changed settings."""
        if self._working:
            self._work += 1
            self._working = False
        self._at_desk.__exit__(None, None, None)
        self._open_desk()
        self._servers = []
        self.show_bar()
        self.relist()
        self.later(self.look_at_servers)

    def look_at_servers(self) -> list[tuple[str, str]]:
        """Try the servers. This takes a moment, so it belongs into a thread."""
        self._servers = self.desk.check()
        if self.is_running:
            self.call_from_thread(self.show_bar)
        return self._servers

    def later(self, look: Callable[[], Any], then: Callable[[Any], None] | None = None) -> None:
        """Do `look` in a thread, and then `then` on the screen with its result."""

        def work() -> None:
            found = look()
            if then and self.is_running:
                self.call_from_thread(self._guarded, lambda: then(found))

        self._start(work)

    def _guarded(self, run: Callable[[], None]) -> bool:
        try:
            run()
        except Exception as error:
            self.say(why_failed(error))
            return False
        return True

    def pick(self, picker: Picker) -> None:
        """Ask with a picker, in place of the one that is there."""
        composer = self.query_one(Composer)
        if self._picker is None:
            self._said_before = self._said
            self._draft = "" if composer.value.startswith("/") else composer.value
        self._picker, self._asked = picker, time.monotonic()
        composer.password = picker.secret
        composer.value = picker.start
        composer.cursor_position = len(picker.start)
        composer.placeholder = "Type the path, or choose above" if picker.files else "Type to find"
        if picker.secret or (picker.free and not picker.choices and not picker.loading):
            composer.placeholder = "Type it here"
        self.refresh_picker()
        self.query_one(Files if picker.files else Composer).focus()

    def _close_picker(self) -> None:
        if self._picker is None:
            return
        seen, self._picker = self._picker.seen, None
        if seen:
            seen(None)
        self.say(self._said_before)
        composer = self.query_one(Composer)
        composer.value = self._draft  # first, so that a key is never shown
        composer.password = False
        composer.cursor_position = len(self._draft)
        composer.placeholder = _ASK
        composer.focus()
        self.refresh_picker()

    def refresh_picker(self, picker: Picker | None = None, at: int = 0) -> None:
        """Show the choices for what is typed, the one `at` marked. A picker that is not there any
        more is left out.
        """
        if picker is not None and picker is not self._picker:
            return
        text = self.query_one(Composer).value
        picker, typed = self._picker, text
        if picker is None and text.startswith("/"):
            picker, typed = self._commands.menu, text.partition(" ")[0]
        self.query_one("#picker").display = picker is not None
        self.query_one("#line").display = picker is None
        if picker is None:
            self._shown = []
            return
        ticking = picker.ticks is not None
        choices, ticks = self.query_one("#choices", OptionList), self.query_one("#ticks")
        choices.display = not ticking and not picker.files
        ticks.display, self.query_one(Files).display = ticking, picker.files
        self._shown = picker.shown(typed)
        exact = any(some.title == typed for some in self._shown)
        if picker.free and typed.strip() and typed != picker.start and not exact:
            if not picker.secret:
                own = Choice(_Typed(typed.strip()), f"Use “{typed.strip()}”")
                self._shown.insert(0 if picker.start else len(self._shown), own)
        # The border, the padding and the scrollbar take 6, and a box to tick 4 more.
        room = max(self._width - (10 if ticking else 6), 20)
        most = max(min(int(self._height * 0.4), self._height - 19), 3)  # what is around it takes 19
        self._lines = laid_out(self._shown, room, len(self._shown) if ticking else most)
        # Textual counts every row of a list for what is around it, not only those that are seen.
        rows = min(sum(len(line.rows) for line in self._lines), most)
        choices.styles.height = ticks.styles.height = rows
        self.query_one(Files).styles.height = most
        lines = [self._line(some, typed) for some in self._lines]
        if ticking:
            at = ticks.highlighted
            ticks.clear_options()
            ticks.add_options(
                Selection(line, some.value, some.value in picker.ticks)
                for some, line in zip(self._shown, lines, strict=True)
            )
            ticks.highlighted = min(at or 0, len(lines) - 1) if lines else None
        else:
            choices.clear_options()
            choices.add_options(lines)
            choices.highlighted = min(at, len(lines) - 1) if lines else None
        self.query_one("#title", Static).update(picker.title)
        self.query_one("#hint", Static).update(self._hint(picker))
        self._show_whole()

    def _line(self, line: Line, typed: str) -> Content:
        rows = []
        for title, detail in line.rows:
            shown = Content(title)
            if typed.strip("/ ") and "[" not in title:  # which would be read as markup
                shown = Matcher(
                    typed.strip().removeprefix("/"), match_style="bold underline"
                ).highlight(title)
            rows.append(Content.assemble(shown, "  ", (detail, "$soft")) if detail else shown)
        return Content("\n").join(rows)

    def _show_whole(self) -> None:
        """Show the marked choice below the list when its line is cut."""
        whole, choices = self.query_one("#whole", Static), self._list()
        some = any(line.is_cut for line in self._lines)
        whole.display = self._shown != [] and some and not (self._picker and self._picker.files)
        at = choices.highlighted if choices is not None else None
        if not whole.display or at is None or at >= len(self._lines):
            whole.update("")
            return
        chosen = self._shown[at]
        text = f"{chosen.title.strip()}\n{chosen.detail}".strip()
        whole.update(text if self._lines[at].is_cut else "")

    def _hint(self, picker: Picker) -> str:
        if picker.loading:
            spent = time.monotonic() - self._asked
            return f"{_spinner()} {picker.loading}" + (f" {spent:.0f} s" if spent > 3 else "")
        back = "Escape goes back" if picker.back else "Escape closes"
        if picker.files:
            return f"Space opens a folder · Enter takes it · type to give the path · {back}"
        if picker.ticks is not None:
            return f"{len(picker.ticks)} ticked · Space ticks · Enter is done · {back}"
        if picker.secret or (picker.free and not self._shown):
            return f"Enter takes it · {back}"
        if not self._shown:
            return f"{'Nothing fits.' if picker.choices else picker.none or 'Nothing here.'} {back}"
        return f"{len(self._shown)} · Enter chooses · {back}"

    def tick(self) -> bool:
        """Tick the chosen line when the picker is for ticking."""
        if self._picker is None or self._picker.ticks is None:
            return False
        self.query_one("#ticks", SelectionList).action_select()
        return True

    def on_selection_list_selection_toggled(self, event: SelectionList.SelectionToggled) -> None:
        ticks, value = self._picker.ticks, event.selection.value
        if value in ticks:
            ticks.remove(value)
        else:
            ticks.append(value)
        self.query_one("#hint", Static).update(self._hint(self._picker))

    def _take(self, at: int | None) -> None:
        """Answer the picker with the line `at`, or with what is typed."""
        text = self.query_one(Composer).value
        picker, rest = self._picker, ""
        if picker is None:
            picker = self._commands.menu
            name, _, rest = text.partition(" ")
            if not closest(name, picker.choices):  # only a guess, which must not run at once
                self.action_complete()
                return
            self.query_one(Composer).clear()
        chosen = self._shown[at].value if at is not None and at < len(self._shown) else None
        if picker.ticks is not None:
            run = lambda: picker.done(picker.ticks)  # noqa: E731
        elif picker.files or picker.secret:
            if not text.strip():
                return
            run = lambda: self._typed(picker, text.strip())  # noqa: E731
        elif at is None:
            return
        elif isinstance(chosen, _Typed):
            run = lambda: picker.free(chosen.text)  # noqa: E731
        else:
            run = lambda: picker.done(chosen)  # noqa: E731
        self._answer(picker, run)
        if rest.strip() and self._summing:
            self.query_one(Composer).value = rest.strip()
            self._submit_sum(rest.strip())
        elif rest.strip() and self._picker is not None:
            self.query_one(Composer).value = rest.strip()

    def _typed(self, picker: Picker, text: str) -> None:
        if not picker.files:
            picker.free(text)
            return
        path = Path(text).expanduser().absolute()
        if not path.exists():
            raise ValueError(f"{path} is not there")
        picker.done(path)

    def _answer(self, picker: Picker, run: Callable[[], None]) -> None:
        """Close the picker and use its answer. One that cannot be used is asked for again."""
        self._close_picker()
        if not self._guarded(run) and picker is not self._commands.menu and self._picker is None:
            self.pick(picker)

    def on_input_changed(self, event: Input.Changed) -> None:
        self.refresh_picker()

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        self._chosen_file(event.path)

    def on_directory_tree_directory_selected(self, event: DirectoryTree.DirectorySelected) -> None:
        self._chosen_file(event.path)

    def _chosen_file(self, path: Path) -> None:
        picker = self._picker
        if picker is not None and picker.files:  # the tree can speak while it is hidden
            self._answer(picker, lambda: picker.done(path.absolute()))

    def run_job(self, title: str, args: list[str]) -> None:
        """Run a command of the CLI beside the screen, and follow its lines."""
        if self.job and self.job.ended is None:
            self.say(f"{self.job.title} is not done yet. /stop stops it.")
            return
        process = subprocess.Popen(
            [sys.executable, "-P", "-u", "-c", _PROGRAM, *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            **system.apart(),
        )
        job = self.job = Job(title, process)
        self.say("")  # the steps show it

        def follow() -> None:
            for line in process.stdout:
                if line := line.strip():
                    job.lines.append(line)
            process.wait()
            job.ended = time.monotonic()
            if self.is_running:
                self.call_from_thread(self._job_ended, job, args)

        self._start(follow)

    def _job_ended(self, job: Job, args: list[str]) -> None:
        asked = [line for line in job.lines if line.endswith(_AGREE)]
        if args[0] == "models" and not asked:
            self.reopen()  # the settings can have changed
        if self.desk.there:
            self.desk.there.forget()
        self.show_bar()
        last = job.lines[-1] if job.lines else ""
        self.say(f"{job.title}: {job.state()}. {last}  (/status has every line)")
        if asked and not job.stopped:
            question = " ".join(line.removesuffix(_AGREE).strip() for line in asked)

            def done(yes: bool) -> None:
                if yes:
                    self.run_job(job.title, [*args, "--yes"])

            choices = [Choice(False, "No", "leave it as it is"), Choice(True, "Yes")]
            self.pick(Picker(question, done, choices))
        elif self.desk.library and self.settings.has_library:
            self.desk.remember()  # a source that was removed is out of the library too
            self.show_bar()

    def open_file(self, file: Path) -> None:
        self.say(f"Opening {file.name} …")

        def work() -> str:
            system.open_file(file)
            return f"Opened {file.name}."

        self.later(work, self.say)

    def show_bar(self) -> None:
        """Say below the composer what is searched, which model reads, and what is ready."""
        look = self._look
        library, model = self.desk.library, self.settings.read_model
        parts = ["all sources"]
        if library:
            many = "" if len(library.sources) == 1 else "s"
            parts = [f"{library.name}, {len(library.sources)} source{many}"]
        bar = Text(parts[0])
        bar.append(" · ")
        bar.append(
            model.partition(":")[2] if model else "no model, /model",
            "" if model else look.bad,
        )
        told = False
        for name, trouble in self._servers or [("servers", None)]:
            if trouble is None:
                bar.append(" · looking at the servers …")
            elif trouble:
                job = {"search": jobs.SEARCH, "reranker": jobs.RERANK}.get(name)
                new = job is not None and not manage.is_chosen(self.settings, job)
                if not new:
                    bar.append(f" · {name} does not work, /models", style=look.bad)
                elif not told:  # once for both
                    bar.append(" · not set up, /setup", style=look.bad)
                    told = True
            else:
                bar.append(" · ")
                bar.append("●", style=look.good)
                bar.append(f" {name}")
        if self._originals is None:
            bar.append("\nFormulas are plain text here. ", style=look.gap)
            bar.append("Ghostty and kitty show them as printed.", style=look.gap)
        self.query_one("#bar", Static).update(bar)

    def _show_steps(self) -> None:
        """Show what the running work is doing, what it found and how long it took."""
        look = self._look
        if not self.query("#steps"):  # the screen is being closed
            return
        now = time.monotonic()
        if self._picker and self._picker.loading:
            self.query_one("#hint", Static).update(self._hint(self._picker))
        table = Table.grid(padding=(0, 2, 0, 0))
        spinner = _spinner()
        steps = self.search.steps if self._working and self.search else []
        if len(steps) > _STEPS:  # a long search must leave room for what it found
            table.add_row("", Text(f"{len(steps) - _STEPS} steps before", look.soft))
        for step in steps[-_STEPS:]:
            table.add_row(
                Text("✓", look.good) if step.ended else Text(spinner, look.question),
                Text(step.text, look.soft if step.ended else ""),
                Text(f"{(step.ended or now) - step.began:.1f} s", look.soft),
                Text(step.found, look.soft, no_wrap=True, overflow="ellipsis"),
            )
        if steps:
            spent = _time(now - steps[0].began)
            calls = self.search.calls
            said = f"{calls} {'call' if calls == 1 else 'calls'} to the model"
            table.add_row("", Text(said), Text(spent), Text("Escape stops", look.soft))
        if self._doing:
            what, began = self._doing
            spent = Text(f"{now - began:.1f} s", look.soft)
            table.add_row(
                Text(spinner, look.question),
                Text(what),
                spent,
                Text("Escape stops", look.soft),
            )
        running = self.job is not None and self.job.ended is None
        if running:
            table.add_row(
                Text(spinner, look.question),
                Text(self.job.title),
                Text(_time(now - self.job.began), look.soft),
                Text("/stop stops it", look.soft),
            )
        panel = self.query_one("#steps", Static)
        if panel.display or steps or running or self._doing:
            # Its last line stands below, so that it has the whole width.
            last = self.job.lines[-1] if running and self.job.lines else ""
            below = [Padding(Text(last, look.soft), (0, 0, 0, 3))] if last else []
            panel.update(Group(table, *below))
        panel.display = bool(steps or running or self._doing)

    # What the keys do.

    def action_compose_question(self) -> None:
        self.query_one(Composer).focus()
        if self._working:
            self.action_stop()

    def action_up(self) -> None:
        if (choices := self._list()) is not None:
            choices.action_cursor_up()
        elif self._rows:
            self.query_one(Graph).focus()

    def action_down(self) -> None:
        if (choices := self._list()) is not None:
            choices.action_cursor_down()

    def _list(self) -> OptionList | None:
        """The list of the picker that is open."""
        if not self.query_one("#picker").display:
            return None
        ticking = self._picker is not None and self._picker.ticks is not None
        return self.query_one("#ticks" if ticking else "#choices", OptionList)

    def action_complete(self) -> None:
        composer, choices = self.query_one(Composer), self._list()
        if choices is None:
            if self._rows:
                self.query_one(Graph).focus()
        elif self._picker is None and choices.highlighted is not None:
            composer.value = self._shown[choices.highlighted].title
            composer.cursor_position = len(composer.value)
        elif self._picker is not None and self._picker.files:
            self.query_one(Files).focus()

    def action_leave(self) -> None:
        if self.job is None or self.job.ended is not None:
            self.exit()
            return
        choices = [
            Choice(False, "Stay"),
            Choice(True, "Leave", "it stops, and the same command goes on with it later"),
        ]

        def done(leave: bool) -> None:
            if leave:
                self.exit()

        self.pick(Picker(f"{self.job.title} is not done yet.", done, choices))

    def action_stop_all(self) -> None:
        """Stop the search, and the work on the sources too."""
        if self.job and self.job.ended is None:
            self.job.stop()
            self.say(f"Stopping: {self.job.title} …")
        elif self._working:
            self.action_stop()
        else:
            self.say("Nothing is running.")

    def action_stop(self) -> None:
        """Go back from a picker, or stop the search."""
        if (picker := self._picker) is not None:
            self._close_picker()
            if picker.back:
                self._guarded(picker.back)
        elif self.query_one(Composer).value.startswith("/"):
            self.query_one(Composer).clear()
        elif self._working:
            self._work += 1
            self._working = False
            if self._doing:
                self._doing = None
                self.say("Stopped.")
                return
            if self.search:
                self.search.end()
            self.say("Stopped. What was found until then is kept.")
        elif self._summing:
            self.query_one(Composer).clear()
            self._sum = None
            self._end_writing()
            self._draw()
            self.say("")
        elif self._writing is not None:
            self.query_one(Composer).clear()
            self._end_writing()
            self.say("")
        elif self._pointed is not None:
            self._pointed = None
            self.say("")

    def action_new(self) -> None:
        """Leave the search, so that the next question is not read with it."""
        self._leave()
        self._draw()
        self.say("The next question starts a new search.")
        self.query_one(Composer).focus()

    def action_searches(self) -> None:
        self._leave()
        self._list_searches()
        self.query_one(Graph).focus()

    def action_turn(self) -> None:
        """Show the passages as a path in place of a graph, or the other way round."""
        if self.search is None:
            self.say("Open a search first.")
            return
        self._as_path = not self._as_path
        self._draw()
        if self.search and self.search.found:
            self.query_one(Graph).focus()

    def show_as(self, path: bool) -> None:
        """Show the passages as a path, or as a graph."""
        self._as_path = not path
        self.action_turn()

    def action_open(self) -> None:
        """Open the chosen passage, or look for what the chosen phrase stands for. Among figures
        go to the next one.
        """
        row, search = self._row(), self.search
        if row and row.figures:
            self._step_figure(row, 1)
            return
        if row is None or not (row.path or row.search):
            return
        if row.search is not None:
            self.load(row.search)
            return
        if row.phrase is None:
            if not self._as_path:
                self._opened.add(row.path)
                self._draw()
            return
        need = search.nodes[row.node].needs[row.phrase]
        if need.links:
            return
        if self._working:
            self.say("Still searching.")
        elif self._offered != row.path:
            self._offered = row.path
            again = "again " if need.looked else ""
            self.say(f"Press it once more to look for “{need.words}” {again}in your sources.")
        else:
            self._offered = None
            self._begin(lambda report: self.desk.grow(search, row.node, need, report))

    def action_close(self) -> None:
        """Close the chosen passage, or go to the line above it. Among figures go to the one
        before.
        """
        if (row := self._row()) and row.figures:
            self._step_figure(row, -1)
            return
        if (row := self._row()) is None or not row.path or self._as_path:
            return
        if row.path in self._opened:
            self._opened.discard(row.path)
            self._draw()
        elif len(row.path) > 1:
            above = row.path[:-1]
            while Row(above) not in self._rows and len(above) > 1:
                above = above[:-1]
            self.query_one(Graph).highlighted = self._rows.index(Row(above))

    def _figure_of(self, row: Row) -> int:
        """The number of the chosen figure of a line."""
        return self._figure if self._figure in row.figures else row.figures[0]

    def _step_figure(self, row: Row, step: int) -> None:
        at = row.figures.index(self._figure_of(row)) + step
        if 0 <= at < len(row.figures):
            self._figure = row.figures[at]
            self._show()

    def choose_figure(self, at: int, x: int) -> None:
        """Choose the figure that stands in the column `x` of a line."""
        if at < len(self._rows) and (row := self._rows[at]).figures:
            _, wide = self._figure_room()
            place = max(x - 2, 0) // (wide + 3)  # after the room at the left edge
            self._figure = row.figures[min(place, len(row.figures) - 1)]
            self._show()

    def action_know(self) -> None:
        if (row := self._row()) is None or not row.path:
            return
        node = self.search.nodes[row.node]
        if row.node == 0 or row.phrase is not None:
            self.say("Mark a passage that you know, not the question or a phrase.")
        elif self._guarded(lambda: self.desk.know(self.search, node)):
            self._draw()
            self.say("Noted as known." if node.known else "Not noted as known any more.")

    def action_reason(self) -> None:
        """Let the person write their own reasoning about the chosen passage or the question."""
        if self.search is None or self.search.id is None:
            self.say("Open a search first: a reasoning belongs to its question or to a passage.")
            return
        row = self._row()
        self._end_writing()
        self._writing = row.node if row and row.path else 0
        self._pointed = None
        composer = self.query_one(Composer)
        composer.placeholder = "Write your own reasoning, Enter puts your sources beside it"
        composer.focus()
        about = _short(self._whole_in_line(self._writing))
        self.say(f"Your reasoning about: {about}   (Escape: leave it)")

    def _end_writing(self) -> None:
        self._writing, self._summing = None, False
        self.query_one(Composer).placeholder = _ASK
        self._tell_line()

    def start_sum(self) -> None:
        """Let the person type what is to be computed."""
        self._end_writing()
        self._summing, self._pointed, self._sum = True, None, None
        composer = self.query_one(Composer)
        composer.placeholder = "In words, in LaTeX, or as in integrate(exp(-x**2), (x, -oo, oo))"
        composer.focus()
        self.say("What do you want to compute?")
        self._tell_line()

    def _submit_sum(self, text: str) -> None:
        """Compute an expression. Other words become one first, for the person to agree with."""
        if not text:
            return
        if self._working:
            self.say("Still working. Escape stops it.")
            return
        self._work += 1
        number, self._working = self._work, True
        agreed = self._sum if self._sum and self._sum.line == text else None
        typed = agreed.typed if agreed else ""
        search = self.search.id if self.search else None
        row = self._row()
        passage = self.search.nodes[row.node].text if self.search and row and row.path else ""

        def wait() -> None:
            if number != self._work or not self.is_running:
                raise Stopped

        def show(change: Callable[..., None], *values: object) -> None:
            wait()
            self.call_from_thread(change, *values)

        def work() -> None:
            try:
                done = self.desk.compute(text, typed, search, wait)
            except Unreadable:
                if agreed:
                    raise
                show(self._now, "Writing it as an expression")
                show(self._offer, self.desk.translate(text, passage, wait))
            else:
                show(self._computed, done)

        self._now("Computing")
        self._start(work, number)

    def _now(self, what: str) -> None:
        self._doing = what, time.monotonic()
        self.say("")

    def _offer(self, some: Computation) -> None:
        """Show the expression that the model wrote, and put it into the composer."""
        self._working, self._doing, self._sum = False, None, some
        composer = self.query_one(Composer)
        composer.value = some.line
        composer.cursor_position = len(some.line)
        composer.focus()
        self._draw()
        self._go_to(some.line)
        self.say("Is this what you mean? Enter computes it. Change it below if it is not.")

    def _computed(self, done: Computation) -> None:
        self._working, self._doing, self._sum = False, None, None
        (self.search.computed if self.search else self._sums).append(done)
        self.query_one(Composer).clear()
        self._draw()
        self._go_to(done.line)
        self.say("")

    def _go_to(self, line: str) -> None:
        """Choose the last line of the list that is about this computation."""
        at = [i for i, row in enumerate(self._rows) if row.line == line]
        if at:
            self.query_one(Graph).highlighted = at[-1]

    def point(self) -> None:
        """Let the question that is being typed be about the chosen passage."""
        row = self._row()
        if self._writing is None and row and row.path and row.node and self.search.id is not None:
            self._pointed = row.node
            about = _short(self._whole_in_line(row.node))
            self.say(f"About: {about}   (Escape: not about this)")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if (choices := self._list()) is not None:
            self._take(choices.highlighted)
        elif self._writing is not None:
            self._submit_reasoning(event.value.strip())
        elif self._summing:
            self._submit_sum(event.value.strip())
        elif question := event.value.strip():
            on = self.search if self.search and self.search.id is not None else None
            pointed = self._pointed
            event.input.clear()
            self._leave()
            self._draw()
            self._begin(lambda report: self._ask(question, on, pointed, report), question)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id is None:
            self._tell_line()
            return
        self._show_whole()
        if self._picker and self._picker.seen and event.option_index < len(self._shown):
            self._picker.seen(self._shown[event.option_index].value)

    def on_descendant_focus(self) -> None:
        self._tell_line()

    def _tell_line(self) -> None:
        """Say what the keys do on the chosen line, or in the composer. A click does it too."""
        row = self._row() if isinstance(self.focused, Graph) else None
        room, lines, used = self._width - 6, [[]], 0
        for key, does, action in self._keys_for(row):
            wide = len(f"{key} {does}   ")
            if used + wide > room + 3 and lines[-1]:  # so that no key stands apart from its words
                lines.append([])
                used = 0
            used += wide
            does = f"[@click=app.{action}]{does}[/]" if action else does
            lines[-1].append(f"[$key]{key}[/] {does}")
        self.query_one("#line", Static).update("\n".join("   ".join(line) for line in lines))

    def _keys_for(self, row: Row | None) -> list[tuple[str, str, str]]:
        """The keys that do something now: each with what it does, and the action for a click."""
        reason = ("^R", "my reasoning", "reason")
        turn = ("^P", "as graph" if self._as_path else "in reading order", "turn")
        away = [("^N", "new", "new"), ("^O", "searches", "searches")]
        if row is None:
            if self._writing is not None:
                return [("Enter", "put my sources beside it", ""), ("Esc", "leave it", "stop")]
            if self._summing:
                return [("Enter", "compute", ""), ("Esc", "done computing", "stop")]
            commands = ("/", "commands", "")
            if self.search is None:
                return [("Enter", "ask", ""), ("↑", "earlier searches", "up"), commands]
            ask = ("Enter", "ask on from this question", "")
            return [ask, ("↑", "passages", "up"), *away, commands]
        if row.search is not None:
            above = self.search and any(number == row.search for number, _ in self.search.thread)
            return [("Enter", "go back to it" if above else "open it", ""), *away]
        if row.figures:
            step = [("← →", "other figure", "")] if len(row.figures) > 1 else []
            return [("Enter", "open the page", ""), *step, *away]
        if row.line:
            return [("Enter", "change it and compute again", ""), *away]
        if not row.path:
            return away
        if row.phrase is not None:
            if self.search.nodes[row.node].needs[row.phrase].links:
                return [turn, *away]
            return [("Enter", "twice: look for it", "open"), turn, *away]
        if row.node == 0:
            return [reason, turn, *away]
        known = self.search.nodes[row.node].known
        keys = [("Enter", "open the page", ""), ("Type", "ask about it", "")]
        if not self._as_path:
            opened = row.path in self._opened
            does = "what it needs" if self.search.nodes[row.node].needs else "read it whole"
            keys.append(("←", "close", "close") if opened else ("→", does, "open"))
        keys.append(("^K", "I do not know this" if known else "I know this", "know"))
        return [*keys, reason, turn, *away]

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id == "choices":  # by the mouse
            self._take(event.option_index)
            return
        if event.option_list.id == "ticks":
            return
        row = self._rows[event.option_index]
        if row.search is not None:
            self.load(row.search)
            return
        if row.figures:
            chosen = self._figure_of(row)
            figure = next(some for some in self.search.figures if some.id == chosen)
            self._open_at(figure.place, figure.title)
            return
        if row.line:
            self.start_sum()
            composer = self.query_one(Composer)
            composer.value = row.line
            composer.cursor_position = len(row.line)
            return
        if not row.path:
            return
        node = self.search.nodes[row.node]
        if row.phrase is not None and not node.needs[row.phrase].links:
            self.action_open()
        elif node.place is None:
            self.say("Choose a passage to open its source.")
        elif node.gone:
            self.say("This passage does not stand in its source any more.")
        else:
            self._open_at(node.place, node.title)

    def _submit_reasoning(self, text: str) -> None:
        if len(text) < 15:
            self.say("Write a full sentence, so that there is something to compare.")
            return
        if self._working:
            self.say("Still searching.")
            return
        search, node = self.search, self._writing
        self.query_one(Composer).clear()
        self._end_writing()
        self._begin(lambda report: self.desk.weigh(search, node, text, report), text, node)

    def _open_at(self, place: Place, title: str) -> None:
        self.say(f"Opening {title} …")
        self._start(lambda: self.call_from_thread(self.say, self.desk.show(place, title)))

    # The work, in threads.

    def _begin(
        self, work: Callable[..., None], text: str | None = None, about: int | None = None
    ) -> None:
        """Start work that can be stopped. `work` gets the `report` for the desk.

        When it fails, `text` goes back into the composer. `about` is the passage that a reasoning
        is about, None for a question.
        """
        self._work += 1
        self._working = True
        number = self._work

        def on_screen(change: Callable[..., None], *values: object) -> None:
            if number != self._work or not self.is_running:
                raise Stopped
            self.call_from_thread(change, *values)

        def report(search: Search, line: str) -> None:
            on_screen(self._progress, search, line)

        def guarded() -> None:
            work(report)
            on_screen(self._finish)

        self._start(guarded, number, text, about)

    def _start(
        self,
        work: Callable[[], None],
        number: int | None = None,
        text: str | None = None,
        about: int | None = None,
    ) -> None:
        """Do the work in a daemon thread, which does not keep the program from ending as a worker
        of Textual does. An error is shown, unless the work `number` is not the last any more.
        """

        def guarded() -> None:
            try:
                work()
            except Stopped:
                pass
            except Exception as error:
                if self.is_running and number in (None, self._work):
                    self.call_from_thread(self._failed, why_failed(error), number, text, about)

        threading.Thread(target=guarded, daemon=True).start()

    def _ask(self, question: str, on: Search | None, pointed: int | None, report: Callable) -> None:
        self.desk.ask(question, report, on, pointed)

    def load(self, number: int, need: int | None = None) -> None:
        """Open a kept search, at the phrase with the number `need` when one is given."""
        before = self.search
        self._leave()
        self._aim, self._from = need, before.id if before else None
        if need is not None:
            self._as_path = True  # there every phrase has its line
        self.say("Opening the search …")

        def work(report: Callable) -> None:
            search = self.desk.load(number)
            if before and before.id == number:  # the steps are not kept in the file
                search.steps, search.calls = before.steps, before.calls
            report(search, "")

        self._begin(work)

    # What the screen shows.

    def _progress(self, search: Search, line: str) -> None:
        if search is not self.search:
            self.search = search
            self._opened = set()
        if line:  # the steps say it
            self.say("")
        self._draw()
        if not line:
            if self._pointed is None and not self.query_one(Composer).value and not self._list():
                self.query_one(Graph).focus()

    def _finish(self) -> None:
        self._working = False
        self._draw()
        search = self.search
        self._go_to_aim()
        many, still = len(search.path()), len(search.open())
        said = f"{many} passages." if many != 1 else "1 passage."
        if not search.found:
            said = "Your sources have no passage that speaks to this question."
        elif still:
            said = f"{said} {still} phrases are" if still != 1 else f"{said} 1 phrase is"
            said += " still open."
        if self.search.note:
            said = f"{said} {self.search.note}"
            self.later(self.look_at_servers)
        if steps := self.search.steps:
            calls, spent = self.search.calls, _time(steps[-1].ended - steps[0].began)
            said = f"{said} {calls} calls, {spent}."
        self.say(said)

    def _go_to_aim(self) -> None:
        """Choose the line of the phrase that the search was opened for, or the one of the search
        that the person comes back from.
        """
        aim, self._aim = self._aim, None
        before, self._from = self._from, None
        for node, asked in self.search.further.items() if aim is None else ():
            if before in (number for number, _ in asked):
                way = self._way_to(node)
                self._opened |= {way[:end] for end in range(3, len(way) + 1, 2)}
                self._draw()
                if Row(search=before) in self._rows:
                    self.query_one(Graph).highlighted = self._rows.index(Row(search=before))
                return
        for i, row in enumerate(self._rows):
            if aim is not None and row.path and row.phrase is not None:
                if self.search.nodes[row.node].needs[row.phrase].id == aim:
                    self.query_one(Graph).highlighted = i
                    return

    def _failed(
        self, line: str, number: int | None, text: str | None, about: int | None = None
    ) -> None:
        if number is not None:
            self._working = False
        composer = self.query_one(Composer)
        empty = self._picker is None and not composer.value
        if text and empty and (about is not None or not (self.search and self.search.found)):
            if about is not None and self.search:
                self._writing = about
            composer.value = text  # so that it need not be typed again
        self.say(line)

    def _leave(self) -> None:
        self._close_picker()
        self._work += 1
        self._working = False
        self.search, self._pointed, self._offered = None, None, None
        self._doing, self._sum, self._sums = None, None, []
        self._end_writing()
        self._opened = set()
        self._listed = []

    def _row(self) -> Row | None:
        """The chosen line. A passage of a search that was left does not count any more."""
        at = self.query_one(Graph).highlighted
        row = self._rows[at] if at is not None and at < len(self._rows) else None
        return None if row and row.path and self.search is None else row

    def relist(self) -> None:
        """List the searches again when no search is on the screen."""
        if self.search is None and not self._working:
            self._list_searches()

    def reload(self) -> None:
        """Show the search on the screen as it is kept now."""
        if self.search and self.search.id is not None and not self._working:
            self.load(self.search.id)

    def _list_searches(self) -> None:
        if not self.settings.has_library:
            self._fill([])
            self.say("No source is read yet. /add reads your first files.")
            return
        try:
            kept = self.desk.kept()
        except Exception as error:
            unfinished = setup.is_unfinished(self.settings)
            later = "What you added cannot be searched yet. /setup does the rest."
            self.say(later if unfinished else why_failed(error))
            return
        lines = []
        for some in kept:
            entry = Text(some.question, style="" if some.depth else "bold")
            about = f"  {some.at[:10]}  {some.library}".rstrip()
            entry.append(about, style=self._look.soft)
            lines.append((Row(search=some.id), entry, some.depth))
        try:
            self._sums = self.desk.computed(5)
        except Exception as error:
            self.say(why_failed(error))
        self._listed = lines
        self._show()
        self._show_originals()
        where = f" in {self.desk.library.name}" if self.desk.library else ""
        self.say(f"Your searches{where}. Enter opens one." if kept else "Ask your first question.")

    def _draw(self) -> None:
        self._show()
        self._show_originals()

    def _show_originals(self) -> None:
        """Get the pictures of the passages on the screen, and show them when they are there."""
        if self._unknown:
            self.run_worker(self._ask_kinds, thread=True, group="kinds", exclusive=True)
        if self._originals is None:
            return
        room = self._room(0)
        search, places = self.search, []
        if search:
            places = [Wanted(n.place, room) for n in search.nodes if n.place and not n.gone]
            places += self._deep
        figures = [self._sized(figure.id) for figure in search.figures] if search else []
        formulas: list[Formula | str] = [*self._formulas]
        for some in self._computations():
            formulas += [some.shown.asked_latex, some.shown.latex]
        if not places and not figures and not any(formulas):
            return
        self.run_worker(
            partial(self._make_originals, places, figures, formulas, room, self._look.ink),
            thread=True,
            group="originals",
        )

    def _make_originals(
        self,
        places: list[Wanted],
        figures: list[Sized],
        formulas: list[Formula | str],
        room: int,
        ink: str,
    ) -> None:
        search = self.search
        # The passages first, because there can be many figures.
        for some in ((), *batched(figures, 4, strict=False)):
            if self.search is not search or not self.is_running:
                return
            with self._one_at_a_time:
                new = self._originals.make(places, some, formulas, room, ink, self._send)
            if new:
                self.call_from_thread(self._show)

    def _ask_kinds(self) -> None:
        """Ask the other computer once what its sources are."""
        try:
            cards = self.desk.there.cards() if self.desk.there else {}
        except (far.Away, OSError):
            return  # it is asked again with the next search or the next step on the screen
        asked, self._unknown = self._unknown, set()
        self._kinds |= {
            number: cards[number][0].kind if number in cards else "" for number in asked
        }
        if any(self._kinds[number] == "markdown" for number in asked) and self.is_running:
            self.call_from_thread(self._draw)

    def _send(self, signs: str) -> None:
        """Write to the terminal what is not text."""
        if signs and self._driver is not None:
            self._driver.write(signs)
            self._driver.flush()

    def on_resize(self, event: events.Resize) -> None:
        self._width, self._height = event.size  # `self.size` still has the one before
        self.screen.set_class(self._height < _SHORT, "short")
        self._tell_line()
        if (choices := self._list()) is not None:
            self.refresh_picker(at=choices.highlighted or 0)
        if self._resized:
            self._resized.stop()
        self._resized = self.set_timer(0.2, self._draw)  # once, when the size stays

    def _show(self) -> None:
        search = self.search
        self._deep, self._formulas = set(), set()
        if search is None:
            self._fill(self._listed + self._sum_lines())
            return
        if not search.found and search.id is None:
            self._fill([(None, Text(search.question, style="bold"), 0)])
            return
        lines = self._path_lines() if self._as_path else self._graph_lines()
        self._fill(lines + self._sum_lines())

    def _marked(self, mark: str, text: RenderableType, style: Style | None = None) -> Table:
        """The text with a mark before it, so that its later lines stand below the first."""
        line = Table.grid(padding=(0, 1, 0, 0))
        line.add_row(Text(mark, style=style or self._look.soft), text)
        return line

    def _section(self, title: str) -> Rule:
        return Rule(Text(title, style=self._look.soft), align="left", style=self._look.line)

    def _head_lines(self) -> list[tuple[Row | None, RenderableType, int]]:
        look = self._look
        search = self.search
        lines: list[tuple[Row | None, RenderableType, int]] = []
        for n, (number, question) in enumerate(search.thread):
            entry = Text("" if n else "You asked first  ", style=look.soft)
            entry.append(question, style=look.text)
            lines.append((Row(search=number), self._marked("↑", entry), 0))
        entry: RenderableType = Text(search.question, style=look.question)
        if search.under is not None:
            about = Text(
                f"about “{_short(tables.said(search.about, 0, len(search.about)), 90)}”",
                style=look.link,
            )
            entry = Group(entry, self._typeset(about, self._room(0)))
        lines.append((Row((0,)), self._marked("?", entry, look.node), 0))
        self._told = {0, *search.path()}
        lines += self._below_lines((0,), 1)
        if many := len(search.path()):
            said = "In your sources"
            if many > 1:
                said = f"{many} passages, " + (
                    "to be read in this order" if self._as_path else "each above what it needs"
                )
            lines.append((None, self._section(said), 0))
        return lines

    def _path_lines(self) -> list[tuple[Row | None, RenderableType, int]]:
        """The passages in the order to read them, each with what it is needed for."""
        search = self.search
        path = search.path()
        number = {node: n for n, node in enumerate(path, 1)}
        lines = self._head_lines()
        for node in path:
            some, uses = search.nodes[node], search.uses(node)
            entry = Text()
            for above, need, _ in uses:
                words = self._in_line(search.nodes[above], need.words)
                if above:
                    said = f"explains “{words}” in passage {number.get(above, '?')}"
                else:
                    said = f"for “{words}” in your question" if words else ""
                if said:
                    entry.append(f"{'\n' if entry else ''}→ {said}", style=self._look.link)
            room = self._room(0)
            original = self._original(some, room)
            quotes = [link.quote for _, _, link in uses]
            shown = original or self._read(some, room, self._text(0), quotes)
            pieces = [self._about(some), *self._gap(), shown]
            if entry:  # a picture ends with room
                pieces += [] if original else self._gap()
                pieces.append(self._typeset(entry, room))
            shown = Group(*pieces)
            row = Row(self._way_to(node))
            lines.append((row, self._marked(f"{number[node]:>2}", shown, self._look.node), 0))
            lines += self._open_lines(row.path, 1) + self._below_lines(row.path, 1)
        return lines + self._open_lines((0,), 0) + self._figure_lines()

    def _gap(self) -> list[RenderableType]:
        """An empty row, when the window has enough of them."""
        return [Text()] if self._height >= _SHORT else []

    def _way_to(self, node: int) -> Way:
        """The shortest way from the question down to a passage, over a reasoning only when no
        phrase leads there.
        """
        for over in (False, True):
            todo: list[Way] = [(0,)]
            seen = {0}
            while todo:
                way = todo.pop(0)
                if way[-1] == node:
                    return way
                steps = [
                    (n, link.node)
                    for n, need in enumerate(self.search.nodes[way[-1]].needs)
                    for link in need.links
                ]
                if over:
                    steps += [(step, there) for step, there, _ in self._beside(way[-1])]
                for step, there in steps:
                    if there not in seen:
                        seen.add(there)
                        todo.append((*way, step, there))
        return (0,)

    def _beside(self, node: int) -> list[tuple[tuple[int, int], int, str]]:
        """The passages beside what was written about one: the step, the passage and the quote."""
        found = []
        for r, some in enumerate(self.search.reasonings):
            if some.node == node:
                quotes = [(piece.node, piece.quote) for piece in some.beside]
                quotes += [
                    (there, _beginning(self.search.nodes[there].text)) for there in some.untouched
                ]
                found += [((r, i), *it) for i, it in enumerate(quotes) if it[0] is not None]
        return found

    def _graph_lines(self) -> list[tuple[Row | None, RenderableType, int]]:
        """The question, below it the passages for it, and below each the phrases it needs."""
        lines = self._head_lines()
        return lines + self._need_lines((0,), 1) + self._figure_lines()

    def _need_lines(self, path: Way, depth: int) -> list[tuple[Row | None, RenderableType, int]]:
        """The phrases that a passage needs, each with the passages that give it."""
        look = self._look
        lines: list[tuple[Row | None, RenderableType, int]] = []
        for n, need in enumerate(self.search.nodes[path[-1]].needs):
            if not need.links:
                continue
            below = depth
            if need.words:
                said = self._in_line(self.search.nodes[path[-1]], need.words)
                words = self._typeset(Text(f"“{said}”", style=look.link), self._room(depth))
                lines.append((Row((*path, n)), self._marked("↳", words, look.link), depth))
                below += 1
            for link in need.links:
                if link.node not in path[::2]:
                    lines += self._branch_lines((*path, n, link.node), link.quote, below)
        return lines + self._open_lines(path, depth)

    def _original(self, node: Node, room: int, quote: str = "") -> Original | None:
        """The passage, or a quote from it, as it is printed. One that has no picture yet for its
        room gets it soon.
        """
        if not self._originals or not node.place or node.gone:
            return None
        wanted = Wanted(node.place, room, quote)
        self._deep.add(wanted)
        return self._originals.get(wanted)

    def _is_markdown(self, node: Node) -> bool:
        """Whether a passage is from a Markdown file. Only a source with lines can be one."""
        if not node.place or not re.search(r", line \d+$", node.title):
            return False
        number = node.place.page // source.PAGES
        if number not in self._kinds:
            if far.is_far(number):
                self._unknown.add(number)
                return False
            try:
                self._kinds[number] = source_of(node.place, self.settings.sources)[1].kind
            except (OSError, ValueError):
                self._kinds[number] = ""
        return self._kinds[number] == "markdown"

    def _blocks(self, node: Node) -> tuple[markdown.Block, ...]:
        if not self._is_markdown(node):
            return markdown.as_typed(node.text)
        look = self._look
        return markdown.read(node.text, look.link, look.link, node.kind == "code")

    def _in_line(self, node: Node, words: str) -> str:
        """A piece of a passage for a place with only one line."""
        start = node.text.find(words) if words else -1
        if start < 0:
            return words
        pieces = []
        for block in self._blocks(node):
            first, last = block.span(start, start + len(words))
            pieces.append(tables.said(block.words.plain, first, last))
        return " ".join(filter(None, pieces)) or words

    def _whole_in_line(self, node: int) -> str:
        some = self.search.nodes[node]
        return self._in_line(some, some.text)

    def _read(
        self, node: Node, room: int, wide: int, quotes: Sequence[str] = (), only: str = ""
    ) -> RenderableType:
        """The text of a passage, with the quotes from it underlined, or `only` one quote.

        `wide` are all columns there are, for a table, and `room` those for a formula.
        """
        blocks, start, end = self._blocks(node), 0, len(node.text)
        goes_on = only.endswith(_MORE)
        if only:
            typed = only.removesuffix(_MORE)
            if (start := node.text.find(typed)) < 0:
                blocks, start = markdown.as_typed(typed), 0
            end = start + len(typed)
        used = [(block, *block.span(start, end)) for block in blocks]
        used = [some for some in used if some[1] < some[2]]
        found = [(at, at + len(quote)) for quote in quotes if (at := node.text.find(quote)) >= 0]
        is_words = only and not any(
            block.is_code
            or any(a.start < last and first < a.end for a in tables.find(block.words.plain))
            for block, first, last in used
        )
        pieces: list[RenderableType] = []
        for n, (block, first, last) in enumerate(used):
            before = "“" if is_words and not n else ""
            after = _MORE if goes_on and n + 1 == len(used) else ""
            after += "”" if is_words and n + 1 == len(used) else ""
            marks = [block.span(*some) for some in found]
            is_hanging = bool(block.first) and (len(used) > 1 or not only or block.is_code)
            less = len(block.first) * is_hanging
            rooms = max(room - less, 1), max(wide - less, 1)
            shown = self._block(block, (first, last), marks, rooms, (before, after))
            if is_hanging:
                shown = markdown.Hanging(shown, block.first, block.rest, self._look.soft)
            pieces += [Text(), shown] if n and block.gap else [shown]
        return pieces[0] if len(pieces) == 1 else Group(*pieces)

    def _block(
        self,
        block: markdown.Block,
        piece: tables.Span,
        marks: list[tables.Span],
        rooms: tuple[int, int],
        around: tuple[str, str],
    ) -> RenderableType:
        """A piece of a block, between the signs `around` it, with the `marks` underlined.

        `rooms` are the columns for a formula and those for a table.
        """
        words, (at, end) = block.words.copy(), piece
        room, wide = rooms
        for mark in marks:
            words.stylize("underline", *mark)
        pieces: list[RenderableType] = []

        def put(some: Text) -> None:
            if some.plain.strip():
                pieces.extend([Text()] * bool(pieces))
                pieces.append(some if block.is_code else self._typeset(some, room))

        line = Text(around[0])
        for table in tables.find(words.plain) if not block.is_code else ():
            if table.end <= at or end <= table.start:
                continue
            before = line.append_text(words[at : max(table.start, at)])
            before.rstrip()
            put(before)
            pieces.extend([Text()] * bool(pieces))
            cell = partial(self._typeset, room=room)
            look = self._look
            pieces.append(
                tables.drawn(block.words, table, wide, look.line, cell, (at, end), marks, look.node)
            )
            line, at = Text(), min(table.end, end)
            at += len(words.plain[at:end]) - len(words.plain[at:end].lstrip("\n"))
        put(line.append_text(words[at:end]).append(around[1]))
        return pieces[0] if len(pieces) == 1 else Group(*pieces)

    def _typeset(self, words: Text, room: int) -> RenderableType:
        """The words with their formulas in LaTeX typeset: in the line when they are low enough, and
        else on lines of their own. One that has no picture stays as it is written.
        """
        if not self._originals:
            return words
        pieces: list[RenderableType] = []
        line, at = words.blank_copy(), 0
        typed = [span for span in words.spans if _is_as_typed(span.style)]
        for first, last, latex, inside in typeset.formulas(words.plain):
            if any(span.start <= first < span.end for span in typed):
                continue
            formula = Formula(latex, room, inside)
            self._formulas.add(formula)
            if not (original := self._originals.get(formula)):
                continue
            line.append_text(words[at:first])
            at = last
            if original.inside:
                line.append_text(original.in_line())
                continue
            line.rstrip()
            pieces += [line, original] if line else [original]
            line = words.blank_copy()
            at += len(words.plain[at:]) - len(words.plain[at:].lstrip())
        if not at:
            return words
        line.append_text(words[at:])
        if not pieces:
            return line
        return Group(*pieces, line) if line else Group(*pieces)

    def _room(self, depth: int) -> int:
        """The columns for a picture, so that it is whole at this depth.

        Up to some depth it is the same number, so that one picture is enough.
        """
        return max(min(self._width - 22, self._text(depth), _PRINTED), 20)

    def _text(self, depth: int) -> int:
        """The columns for what stands after the mark at this depth."""
        return self._width - 8 - self._indent(depth)

    def _indent(self, depth: int) -> int:
        """How far a depth stands to the right. Very deep ones stand below each other, so that
        there is always room to read.
        """
        return min(self._step() * depth, self._width // 2, max(self._width - 48, 0))

    def _step(self) -> int:
        """How far each depth stands to the right of the one before."""
        return 2 if self._width < _NARROW else 4

    def _about(self, node: Node, more: str = "") -> Text:
        """The title of a passage, and what there is to say about it. `more` is said last."""
        found = re.fullmatch(r"(.*), ((?:p\.|slide|sheet|part) \d+)", node.title, re.DOTALL)
        title, spot = found.groups() if found else (node.title, "")
        entry = Text(title, style="bold")
        said = [spot, node.role, "you know this" if node.known else "", more]
        entry.append(f"   {' · '.join(filter(None, said))}", style=self._look.soft)
        if node.gone:
            entry.append(" · not in the source any more", style=self._look.gap)
        return entry

    def _open_lines(self, path: Way, depth: int) -> list[tuple[Row | None, RenderableType, int]]:
        """The phrases of a passage without a passage that gives them."""
        look = self._look
        lines: list[tuple[Row | None, RenderableType, int]] = []
        for n, need in enumerate(self.search.nodes[path[-1]].needs):
            if not need.links and (need.words or need.looked):
                entry = Text("it also uses " if path != (0,) else "", style=look.soft)
                words = self._in_line(self.search.nodes[path[-1]], need.words)
                entry.append(f"“{words}”" if words else "", style=look.link)
                said = "not found in your sources" if need.looked else "not looked for yet"
                entry.append(f"  {said}", style=look.gap if need.looked else look.soft)
                shown = self._typeset(entry, self._room(depth))
                lines.append((Row((*path, n)), self._marked("○", shown, look.gap), depth))
        return lines

    def _below_lines(self, path: Way, depth: int) -> list[tuple[Row | None, RenderableType, int]]:
        """What the person wrote about a passage, and the searches that they asked from it."""
        look, node = self._look, path[-1]
        lines: list[tuple[Row | None, RenderableType, int]] = []
        beside = {step: (there, quote) for step, there, quote in self._beside(node)}

        def branch(step: tuple[int, int], claim: Text | None = None) -> None:
            there, quote = beside[step]
            below = depth + 1 if claim else depth + 2
            lines.extend(self._branch_lines((*path, step, there), quote, below, claim))

        for r, some in enumerate(self.search.reasonings):
            if some.node != node:
                continue
            entry = Text("Your reasoning\n", style=look.own)
            entry.append(some.text, style=look.text)
            lines.append((None, self._marked("✎", entry, look.own), depth))
            wide = self._text(depth + 1) >= _BESIDE
            if wide and any(piece.node is not None for piece in some.beside):
                gap = "\n" * len(self._gap())
                names = (
                    Text(f"{gap}{name}", look.soft)
                    for name in ("Your words", "What your sources say")
                )
                lines.append((None, self._pair("", *names, depth + 1), depth + 1))
            for i, piece in enumerate(some.beside):
                words = Text(f"“{piece.words}”", style=look.own)
                if piece.node is None:
                    words.append("  no passage found that speaks to this", style=look.gap)
                elif wide:
                    branch((r, i), words)
                    continue
                lines.append((None, self._marked("↳", words, look.link), depth + 1))
                if piece.node is not None:
                    branch((r, i))
            if some.untouched:
                lines.append((None, Text("Not used in what you wrote", style=look.soft), depth + 1))
                for i in range(len(some.untouched)):
                    branch((r, len(some.beside) + i))
        for number, question in self.search.further.get(node, []):
            entry = Text("You went on with  ", style=look.soft)
            entry.append(question, style=look.text)
            lines.append((Row(search=number), self._marked("↓", entry), depth))
        return lines

    def _pair(self, mark: str, words: Text, there: RenderableType, depth: int) -> Table:
        """What the person wrote on the left, and what the sources have for it on the right."""
        both = Table.grid(padding=(0, 3, 0, 0))
        both.add_column(width=self._text(depth) * 2 // 5)
        both.add_row(words, there)
        return self._marked(mark or " ", both, self._look.link)

    def _branch_lines(
        self, path: Way, quote: str, depth: int, claim: Text | None = None
    ) -> list[tuple[Row | None, RenderableType, int]]:
        """A passage that stands below another one, with everything that goes on from it.

        In the graph the person opens it, and before that it shows the quote. The path shows the
        quote with the branches, but those of a passage only once, because the same one can stand
        beside many reasonings. With `claim`, the words of the person that it speaks to stand on the
        left of it, in the same line of the list.
        """
        there, search = path[-1], self.search
        node, more = search.nodes[there], search.goes_on(there)
        if self._as_path:
            opened, whole = there not in self._told, False
            self._told.add(there)
            mark, style = "│", None
        else:
            # One that stands above itself would go on for ever.
            opened = whole = path in self._opened
            mark, style = "▾" if opened else "▸", self._look.node
        inside = there in path[:-1:2]
        order = search.path() if self._as_path else []
        said = f"passage {order.index(there) + 1}" if there in order else ""
        if more and not said and (inside or not opened):
            said = "you went on from it" + (" above" if self._as_path else "")
        if self._as_path and said and isinstance(path[-2], tuple):
            r, i = path[-2]
            if i >= len(search.reasonings[r].beside):
                # Not used in the reasoning. Its text stands in the list as a passage of its own.
                entry = self._about(node, said)
                return [(Row(path), self._marked(mark, entry, style), depth)]
        left = self._text(depth) * 2 // 5
        wide = self._text(depth) - left - 5 if claim else self._text(depth)
        room = min(wide, _PRINTED) if claim else self._room(depth)
        if whole:
            shown = self._original(node, room) or self._read(node, room, wide, [quote])
        else:
            shown = self._original(node, room, quote) or self._read(node, room, wide, only=quote)
        entry = self._marked(mark, Group(self._about(node, said), shown), style)
        if claim:
            entry = self._pair("↳", claim, entry, depth)
        lines: list[tuple[Row | None, RenderableType, int]] = [(Row(path), entry, depth)]
        if opened and not inside:
            if not self._as_path:
                lines += self._need_lines(path, depth + 1)
            else:
                lines += self._open_lines(path, depth + 1)
            lines += self._below_lines(path, depth + 1)
        return lines

    def _figure_room(self) -> tuple[int, int]:
        """How many figures stand side by side, and the columns of each."""
        room = self._text(0)
        many = min(len(self.search.figures), (room + 3) // (_FIGURE + 3))
        if many < 2 or not self._originals:
            return 1, max(min(room, _PRINTED), 20)
        return many, min((room + 3) // many - 3, _PRINTED)

    def _sized(self, figure: int) -> Sized:
        """A figure with the room for its picture. In steps, so that it is not made for each height
        of the window, and with some rows left for the lines around it.
        """
        return figure, self._figure_room()[1], max((self._height - 12) // 8 * 8, 8)

    def _figure_lines(self) -> list[tuple[Row | None, RenderableType, int]]:
        """The figures that fit the question, as many side by side as there is room for."""
        if not self.search.figures:
            return []
        lines: list[tuple[Row | None, RenderableType, int]] = [(None, self._section("Figures"), 0)]
        many, wide = self._figure_room()
        for some in batched(self.search.figures, many, strict=False):
            row = Row(figures=tuple(figure.id for figure in some))
            beside = Table.grid(padding=(0, 3, 0, 0))
            shown = []
            for figure in some:
                beside.add_column(width=wide)
                title = Text(figure.title, style="bold")
                if len(some) > 1 and figure.id == self._figure_of(row):
                    title = Text.assemble(("▸ ", self._look.node), title)
                pieces: list[RenderableType] = [title]
                if original := self._originals and self._originals.get(self._sized(figure.id)):
                    pieces += [*self._gap(), original]
                if figure.caption:
                    pieces.append(Text(figure.caption, style=self._look.soft))
                shown.append(Group(*pieces))
            beside.add_row(*shown)
            lines.append((row, beside, 0))
        return lines

    def _computations(self) -> list[Computation]:
        """The computations on the screen, last the one that waits."""
        done = self.search.computed if self.search else self._sums
        return done + ([self._sum] if self._sum else [])

    def _sum_lines(self) -> list[tuple[Row | None, RenderableType, int]]:
        """What was computed: as it was typed, what SymPy was asked, and what it gave."""
        look = self._look
        lines: list[tuple[Row | None, RenderableType, int]] = []

        def formula(latex: str, drawn: str) -> RenderableType:
            return (self._originals and self._originals.get(latex)) or Text(drawn, no_wrap=True)

        for some in self._computations():
            if not lines:
                lines.append((None, self._section("Computed by SymPy"), 0))
            shown, table = some.shown, Table.grid(padding=(0, 2, 0, 0))
            if some.typed:
                table.add_row(Text("You wrote", style=look.soft), Text(some.typed, style=look.own))
                table.add_row()
            table.add_row(
                Text("Asked" if some.done else "Is it this?", style=look.soft),
                Group(formula(shown.asked_latex, shown.asked), Text(some.line, style=look.soft)),
            )
            if some.done:
                given: list[RenderableType] = []
                if shown.result and not (shown.number and shown.note):
                    given.append(formula(shown.latex, shown.result))
                if shown.number:
                    given.append(Text(f"≈ {shown.number}"))
                if shown.note:
                    given.append(Text(shown.note, style=look.gap))
                given += [Text(check, style=look.soft) for check in shown.checks]
                table.add_row()
                table.add_row(Text("Result", style=look.soft), Group(*given))
            lines.append((Row(line=some.line), table, 0))
        return lines

    def _fill(self, lines: list[tuple[Row | None, RenderableType, int]]) -> None:
        """Show these lines. The chosen one stays chosen, and else it is the first."""
        graph = self.query_one(Graph)
        before = self._row()
        self._rows = [row or Row() for row, _, _ in lines]
        graph.clear_options()
        graph.add_options(
            [
                Option(Padding(text, self._space(i, lines)), disabled=row is None)
                for i, (row, text, _) in enumerate(lines)
            ]
        )
        if any(row for row, _, _ in lines):
            if before and before.figures:  # another number of them may stand side by side now
                chosen = self._figure_of(before)
                before = next((row for row in self._rows if chosen in row.figures), before)
            first = Row((0,)) if Row((0,)) in self._rows else self._rows[0]
            graph.highlighted = self._rows.index(before if before in self._rows else first)

    def _space(self, at: int, lines: list) -> tuple[int, int, int, int]:
        """The room around a line of the list. Those that are read have more of it."""

        row, _, depth = lines[at]
        above = below = 0
        if row is None:
            above = int(depth < 2 and at > 0)
        elif len(row.path) > 2 and isinstance(row.path[-2], tuple):
            # Close to the words that it speaks to. Beside them it needs room to the next ones.
            r, i = row.path[-2]
            paired = i < len(self.search.reasonings[r].beside)
            below = int(paired and self._text(depth) >= _BESIDE)
        elif row.line or row.figures or (row.path and row.phrase is None and row.node):
            above, below = int(depth < 1), int(depth < 3)
        elif row.phrase is not None and self.search.nodes[row.node].needs[row.phrase].links:
            above = int(depth < 2)
        if self._height < _SHORT:
            above = below = 0
        return above, 1, below, 1 + self._indent(depth)

    def say(self, line: str) -> None:
        self._said = line
        state = self.query_one("#state", Static)
        state.update(line)
        state.display = bool(line)
