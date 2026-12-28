"""The screen of `epistegraph tui`: one tree of questions and passages, read in one column.

`column.py` draws the texts and moves in them, and a line at the bottom takes what the person types:
a question about the text that they read, their own reasoning about it, or something to compute.
What a model wrote is never shown. A slash in the line opens the commands, and their pickers stand
between the column and the line.
"""

import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.fuzzy import Matcher
from textual.timer import Timer
from textual.widgets import DirectoryTree, Input, OptionList, SelectionList, Static, TextArea
from textual.widgets.selection_list import Selection

from .. import config, system
from ..models import jobs, manage, setup
from ..search.backward import Need, Search
from ..search.compute import Computation, Unreadable
from ..search.desk import at_desk
from ..search.removal import Part, Removed
from ..search.tree import TOP, Branch, Spot, Tree
from ..sources import sending
from ..sources.passage import Place
from ..wording import why_failed
from . import looks
from .column import Column, cut, spinner
from .commands import Commands
from .originals import Key, Originals, can_show
from .overview import SHOWS
from .picker import Choice, Line, Picker, closest, laid_out
from .reader import Reader

_ASK, _REASON, _COMPUTE = "Ask", "Reason", "Compute"  # what the line is for
_BUSY = "Something is growing already. Esc stops it."
_QUIET = 7  # rows of a list of names
_COMING = "Passages are still being found."
_LEAST = 15  # letters of a reasoning, so that there is something to compare
_AT_ONCE = 6  # pictures that are made ahead at a time, so that a step does not wait for them
_LOOSE = 5  # computations outside a question that the top shows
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


def _time(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds // 60:.0f} min {seconds % 60:.0f} s"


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


@dataclass(slots=True)
class Growth:
    """Work that makes the tree grow. It goes on wherever the person is. `at` is the branch or the
    text that it is for, and `search` the one that it works on.
    """

    what: str
    number: int
    at: tuple[Hashable, ...] = ()
    search: Search | None = None
    can_stop: bool = True
    began: float = field(default_factory=time.monotonic)

    def state(self) -> str:
        steps = self.search.steps if self.search else []
        what = steps[-1].text if steps and steps[-1].ended is None else self.what
        return f"{what}  {_time(time.monotonic() - self.began)}"


class _Steers:
    """What both kinds of the line do with the keys that move in the tree: while nothing is typed
    they go to the column, and else they move in what is typed.
    """

    def action_side(self, key: str, own: str) -> None:
        if self.app.is_typing and own:
            getattr(self, f"action_{own}")()
        else:
            self.app.steer(key)


def _steering(**own: str) -> list[BindingType]:
    keys = {"left": "cursor_left", "right": "cursor_right", "home": "home"} | own
    keys = {"up": "", "down": "", "pageup": "", "pagedown": ""} | keys
    return [Binding(key, f"side('{key}', '{does}')", show=False) for key, does in keys.items()]


class Composer(_Steers, Input):
    """The line for a command, for what a picker asks and for what is to be found."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "submit", show=False),
        Binding("tab", "app.turn", show=False),
        Binding("escape", "app.stop", show=False),
        *_steering(),
    ]

    def on_key(self, event: events.Key) -> None:
        if event.is_printable and self.app.press(event.character):
            event.stop()
            event.prevent_default()


class Thought(_Steers, TextArea):
    """The line for a question, a reasoning or a computation, which grows with it."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "app.send", show=False, priority=True),
        Binding("tab", "app.turn", show=False, priority=True),
        Binding("escape", "app.stop", show=False, priority=True),
        *_steering(home="cursor_line_start", up="cursor_up", down="cursor_down"),
    ]

    def action_side(self, key: str, own: str) -> None:
        """At its first and its last row, Up and Down go on in the column."""
        row = self.wrapped_document.location_to_offset(self.cursor_location).y
        edge = {"up": 0, "down": self.wrapped_document.height - 1}
        super().action_side(key, "" if row == edge.get(key) else own)

    async def _on_key(self, event: events.Key) -> None:
        if event.is_printable and self.app.press(event.character):
            event.stop()
            event.prevent_default()
        else:
            await super()._on_key(event)


class Tui(App[None]):
    """The screen of a person. The work is done by `desk`, in threads of their own."""

    TITLE = "Epistegraph"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    #foot { height: auto; border-top: solid $line; }
    #picker { height: auto; margin-bottom: 1; }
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
    #write { height: auto; }
    #mode { width: auto; height: 1; color: $key; text-style: bold; }
    #mode.own { color: $own; }
    #state { height: auto; max-height: 4; color: $key; }
    #line {
        height: 1; color: $soft;
        link-style: none; link-color: $soft; link-background: transparent;
        link-background-hover: $chosen;
        link-color-hover: $foreground; link-style-hover: none;
    }
    Composer { border: none; height: 1; padding: 0; width: 1fr; background: transparent; }
    Composer:focus { border: none; background-tint: transparent; }
    Composer > .input--placeholder { color: $soft; text-style: none; }
    Composer:ansi > .input--cursor {
        color: ansi_default; background: ansi_default; text-style: reverse;
    }
    Thought {
        border: none; height: auto; max-height: 6; padding: 0; width: 1fr;
        background: transparent; scrollbar-size-vertical: 1;
    }
    Thought.own { color: $own; }
    Thought:focus { border: none; background-tint: transparent; }
    Thought .text-area--cursor-line { background: transparent; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+n", "new", "", priority=True),
        Binding("ctrl+o", "searches", "", priority=True),
        Binding("ctrl+t", "overview", "", priority=True),
        Binding("ctrl+k", "know", "", priority=True),
        Binding("ctrl+r", "reason", "", priority=True),
        Binding("ctrl+d", "remove", "", priority=True),
        Binding("ctrl+z", "bring_back", "", priority=True),
        Binding("ctrl+q", "leave", "", priority=True),
        # Sent by the terminal itself.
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
        self.job: Job | None = None  # the last work on the sources
        self.texts = Tree()
        self.growth: Growth | None = None
        self._queue: list[Branch] = []  # the phrases that are looked for after it
        self._last: Search | None = None  # that work was done on
        self._mode = _ASK
        self._commanding = False  # the line has a command
        self._is_quiet = False  # the list has only names
        self._explained: int | None = None  # the name in it that is explained
        self._ended_at: Spot | None = None  # where reading on came to its end
        self._own_at: Spot | None = None  # the text that the person writes a reasoning about
        self._sum: Computation | None = None  # the one that waits for the person to agree
        self._removed: list[tuple[Removed, str, list[Hashable]]] = []  # each with where it was
        self._loading: set[int] = set()  # the searches that are read from the store
        self._then = ""  # the key that waits for them
        self._needs: tuple[list[Key], list[Key]] = [], []  # the pictures for the screen, and ahead
        self._cutting = False
        self._width, self._height = 104, 40  # of the window
        self._resized: Timer | None = None  # runs while the size of the window changes
        self._work = 0  # the number of the last work; one with another number is not wanted
        self._picker: Picker | None = None
        self._shown: list[Choice] = []  # the choices in the list
        self._lines: list[Line] = []  # and how they are drawn
        self._asked = 0.0  # when the picker came
        self._draft = ""  # what was in the line before the picker or the whole tree
        self._said = self._said_before = ""  # what stands below the line, now and before
        self._servers: list[tuple[str, str]] = []  # each with what is wrong, none before the look
        self.settings = config.read()
        self.reader = Reader(self.settings, self._look)
        self.column = Column(self.texts, self.reader)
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
        self.reader.look = self._look
        self.reader.formulas.clear()
        self.theme = theme.name
        if self.is_running:
            self.show_bar()
            self.column.fresh()
            self._tell_line()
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
        before = self.settings.state
        self.settings = self.reader.settings = config.read()
        if self.settings.state != before:
            self._removed.clear()  # it was in another store
        self._at_desk = at_desk(self.settings, self._person)
        self.desk = self._at_desk.__enter__()
        if self.settings.has_library:
            try:
                self.desk.remember()
            except (OSError, ValueError, sqlite3.Error):
                pass  # the list of questions says why, and the screen can repair it
        self._forget_originals()
        self.reader.originals = None
        if can_show(self._terminal.name):
            some = self.settings
            self.reader.originals = Originals(
                some.map,
                some.figures,
                some.sources,
                some.reader,
                self.desk.there,
                self._terminal.cell,
            )

    def _forget_originals(self) -> None:
        if self.reader.originals:
            self._send(self.reader.originals.drop())

    def compose(self) -> ComposeResult:
        yield self.column
        with Vertical(id="foot"):
            with Vertical(id="picker"):
                yield Static(id="title", markup=False)
                yield OptionList(id="choices")
                yield SelectionList(id="ticks")
                yield Files("~")
                yield Static(id="whole", markup=False)
                yield Static(id="hint", markup=False)
            with Horizontal(id="write"):
                yield Static(id="mode", markup=False)
                # Without `select_on_focus`, which would let the second letter replace the first.
                yield Composer(select_on_focus=False)
                yield Thought(id="thought", highlight_cursor_line=False, tab_behavior="focus")
            yield Static(id="state", markup=False)
            yield Static(id="line")

    def on_mount(self) -> None:
        self.query_one("#choices").can_focus = False
        self.query_one("#ticks").can_focus = False
        self.query_one("#picker").display = False
        self._set_mode(_ASK)
        self.say("")
        self._send(looks.TELL)
        self.relist()
        self.set_interval(0.15, self._tick)
        self.show_bar()
        self.later(self.look_at_servers)
        self.later(lambda: setup.lacks(self.settings), self._welcome)

    def _welcome(self, lacks: list[jobs.Job]) -> None:
        """Offer the setup on the first start, unless the person is doing something already."""
        if lacks and self._picker is None and not self.typed:
            self._commands.setup()

    def on_unmount(self) -> None:
        self._work += 1  # so that work does not go on
        if self.job:
            self.job.leave()
        self._forget_originals()
        self._send(looks.TELL_NO_MORE)
        self._at_desk.__exit__(None, None, None)

    # What the commands use.

    @property
    def search(self) -> Search | None:
        """The search that work is done on, or else was."""
        return self.growth.search if self.growth and self.growth.search else self._last

    def take_model(self) -> None:
        """Take over another reading model, at once."""
        self.settings = self.reader.settings = config.read()
        self.desk.read_with(self.settings)
        self.show_bar()

    def reopen(self) -> None:
        """Take over changed settings."""
        if self.growth:
            self._stop_growth()
        old = self._at_desk
        # Closing waits for what the connection is doing, and the screen must not.
        self._start(lambda: old.__exit__(None, None, None))
        self._open_desk()
        self._servers = []
        self.show_bar()
        self.relist()
        self.column.fresh()
        self._show_originals()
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
            self._draft = "" if self.typed.startswith("/") else self.typed
        self._picker, self._asked = picker, time.monotonic()
        composer.password = picker.secret
        composer.value = picker.start
        composer.cursor_position = len(picker.start)
        composer.placeholder = "Type the path, or choose above" if picker.files else "Type to find"
        if picker.secret or (picker.free and not picker.choices and not picker.loading):
            composer.placeholder = "Type it here"
        self._show_line()
        self.refresh_picker()
        if picker.files:
            self.query_one(Files).focus()

    def _close_picker(self) -> None:
        if self._picker is None:
            return
        seen, self._picker = self._picker.seen, None
        if seen:
            seen(None)
        # What was being done then is over by now.
        self.say("" if self._said_before.endswith("…") else self._said_before)
        composer = self.query_one(Composer)
        composer.value = ""  # first, so that a key is never shown
        composer.password = False
        composer.placeholder = ""
        self._show_line()
        self.write(self._draft)
        self.refresh_picker()

    def refresh_picker(self, picker: Picker | None = None, at: int = 0) -> None:
        """Show the choices for what is typed, the one `at` marked. A picker that is not there any
        more is left out.
        """
        if picker is not None and picker is not self._picker:
            return
        text = self.query_one(Composer).value
        picker, typed = self._picker, text
        if picker is None and text.startswith("/") and not self.column.overview:
            picker, typed = self._commands.menu, text.partition(" ")[0]
        self.query_one("#picker").display = picker is not None
        self.query_one("#line").display = picker is None and not self._said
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
        # The scrollbar takes 2, and a box to tick 4 more.
        beside = self.column.left + self.column.right
        room = max(self._width - beside - (6 if ticking else 2), 20)
        most = max(min(int(self._height * 0.4), self._height - 19), 3)  # what is around it takes 19
        if picker.quiet:
            most = min(most, _QUIET)
        in_all = len(self._shown) if ticking else 0 if picker.quiet else most
        self._lines = laid_out(self._shown, room, in_all)
        # Textual counts every row of a list for what is around it, also those that are hidden.
        rows = min(sum(len(line.rows) for line in self._lines), most)
        choices.styles.height = ticks.styles.height = rows
        self.query_one(Files).styles.height = most
        lines = [self._line(some, typed, picker.quiet) for some in self._lines]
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
        self._explained, self._is_quiet = None, picker.quiet
        self._explain()
        for name in ("#title", "#hint"):
            self.query_one(name).display = not picker.quiet
        self.query_one("#title", Static).update(picker.title)
        self.query_one("#hint", Static).update(self._hint(picker))
        self._show_whole()

    def _explain(self) -> None:
        """In a quiet list, say what the marked name does, and nothing of the others."""
        choices, typed = self.query_one("#choices", OptionList), self.query_one(Composer).value
        now = choices.highlighted
        if not self._is_quiet or now is None or now >= len(self._lines):
            return
        for at in {self._explained, now} - {None}:
            line = self._line(self._lines[at], typed.partition(" ")[0], at != now, at == now)
            choices.replace_option_prompt_at_index(at, line)
        self._explained = now

    def _line(
        self, line: Line, typed: str, is_name: bool = False, is_marked: bool = False
    ) -> Content:
        rows = []
        for title, detail in line.rows:
            shown = Content(title)
            if typed.strip("/ ") and "[" not in title:  # which would be read as markup
                shown = Matcher(
                    typed.strip().removeprefix("/"), match_style="bold underline"
                ).highlight(title)
            if is_name:
                rows.append(shown.stylize_before("$soft"))
                continue
            if is_marked:
                shown = shown.stylize_before("bold $key")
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
            return f"{spinner(int(spent * 5))} {picker.loading}" + (
                f" {spent:.0f} s" if spent > 3 else ""
            )
        back = "Escape goes back" if picker.back else "Escape closes"
        if picker.drop and self._shown:
            back = f"Ctrl+D removes · {back}"
        if picker.files:
            return f"Space opens a folder · Enter takes it · type to give the path · {back}"
        if picker.ticks is not None:
            return f"{len(picker.ticks)} ticked · Space ticks · Enter is done · {back}"
        if picker.secret or (picker.free and not self._shown):
            return f"Enter takes it · {back}"
        if not self._shown:
            return f"{'Nothing fits.' if picker.choices else picker.none or 'Nothing here.'} {back}"
        return f"{len(self._shown)} · Enter chooses · {back}"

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
                self.action_turn()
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
        if rest.strip() and self._mode == _COMPUTE and self._picker is None:
            self.write(rest.strip())
            self._submit_sum(rest.strip())
        elif rest.strip() and self._picker is not None:
            self.write(rest.strip())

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
        self.say("")  # the line at the top shows it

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

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id == "choices":
            self._explain()
        self._show_whole()
        if self._picker and self._picker.seen and event.option_index < len(self._shown):
            self._picker.seen(self._shown[event.option_index].value)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id == "choices":  # by the mouse
            self._take(event.option_index)

    def open_file(self, file: Path) -> None:
        self.say(f"Opening {file.name} …")

        def work() -> str:
            system.open_file(file)
            return f"Opened {file.name}."

        self.later(work, self.say)

    def show_bar(self) -> None:
        """Say at the top of the tree what is searched, which model reads, and what is wrong."""
        look = self._look
        library, model = self.desk.library, self.settings.read_model
        name = library.name if library else "all sources"
        bar = Text(name, look.soft)
        bar.append(" · ")
        bar.append(
            model.partition(":")[2] if model else "no model, /model", "" if model else look.bad
        )
        told = False
        for name, trouble in self._servers:
            if not trouble:
                continue
            job = {"search": jobs.SEARCH, "reranker": jobs.RERANK}.get(name)
            if job is None or manage.is_chosen(self.settings, job):
                bar.append(f" · {name} does not work, /models", look.bad)
            elif not told:  # once for both
                bar.append(" · not set up, /setup", look.bad)
                told = True
        self.column.heading = bar
        if self.is_running:
            self.column.draw(step=False)

    def _tick(self) -> None:
        """Show what the running work is doing, and how long it takes."""
        if not self.query("#hint"):  # the screen is being closed
            return
        if self._picker and self._picker.loading:
            self.query_one("#hint", Static).update(self._hint(self._picker))
        before, doing = self.column.doing, ""
        if self.growth:
            doing = self.growth.state()
            if self._queue:
                doing += f", {len(self._queue)} more wait{'s' * (len(self._queue) == 1)}"
        elif self.job and self.job.ended is None:
            last = self.job.lines[-1] if self.job.lines else ""
            doing = "  ".join(filter(None, (self.job.title, last)))
        self.column.doing = doing
        if doing:
            self.column.spin()
        elif before:  # it is done, so it goes away
            self.column.draw(step=False)

    # The line.

    @property
    def line(self) -> Composer | Thought:
        """The one of the two that the person types in now."""
        return self.query_one(Thought if self._writes_long else Composer)

    @property
    def _writes_long(self) -> bool:
        return not (self._commanding or self._picker or self.column.overview)

    @property
    def typed(self) -> str:
        line = self.line
        return line.text if isinstance(line, Thought) else line.value

    @property
    def is_typing(self) -> bool:
        return bool(self.typed)

    def write(self, text: str) -> None:
        """Put this into the line."""
        if self._picker is None and not self.column.overview:
            is_command = text.startswith("/") and self._mode != _REASON
            if is_command != self._commanding:
                self.line.clear()
                self._commanding = is_command
                self._show_line()
        line = self.line
        if isinstance(line, Thought):
            line.text = text
            line.move_cursor(line.document.end)
        else:
            line.value = text
            line.cursor_position = len(text)

    def _set_mode(self, mode: str) -> None:
        """Let the line be for a question, a reasoning or a computation. What is typed stays."""
        typed = self.typed
        self._mode = mode
        self._own_at, self._ended_at = self.column.way.here, None
        invited = "What do you say yourself?" if mode == _REASON else ""
        self.query_one(Thought).placeholder = invited
        self._show_line()
        self.write(typed)
        self._tell_line()

    def _show_line(self) -> None:
        """Show the line that fits what the person does, and what it is for."""
        composer, thought = self.query_one(Composer), self.query_one(Thought)
        composer.display, thought.display = not self._writes_long, self._writes_long
        label = self.query_one("#mode", Static)
        said = "Find" if self.column.overview else "›" if self._picker else self._mode
        label.update(f"{said} ")
        label.set_class(said == _REASON, "own")
        thought.set_class(self._mode == _REASON, "own")
        if not (self._picker and self._picker.files):
            self.line.focus()

    def press(self, sign: str | None) -> bool:
        """Take a sign that means something else while nothing is typed. Return whether it did."""
        if self.column.help:
            self.column.help = []
            self.column.draw()
            self._tell_line()
        if self._picker is not None:
            if sign == " " and self._picker.ticks is not None:
                self.query_one("#ticks", SelectionList).action_select()
                return True
            return False
        if self.is_typing or self.column.overview:
            return False
        if sign == " ":
            if self._mode != _REASON:  # else the line waits for their words, and stays
                self.steer("space")
            return True
        if sign == "?":
            self.column.help = self.every_key()
            self.column.draw()
            self._tell_line()
            return True
        if sign == "/":
            self.say("")
            if self._mode == _REASON:
                self._set_mode(_ASK)
            self.write("/")
            return True
        if self._said:
            self.say("")
        return False

    def on_input_changed(self, event: Input.Changed) -> None:
        if self.column.overview and self._picker is None:
            self.column.overview.find(event.value)
            self.column.draw()
        elif self._commanding and self._picker is None and not self.typed:
            self.write("")  # the command is gone, so a question can be typed again
        self.refresh_picker()
        self._tell_line()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if self._writes_long and self._mode != _REASON and self.typed.startswith("/"):
            self.write(self.typed)  # it was pasted
        self._tell_line()

    # What the keys do.

    def steer(self, key: str) -> None:
        """Move in the tree, or in the list that is open."""
        column = self.column
        if (choices := self._list()) is not None:
            if key == "up":
                choices.action_cursor_up()
            elif key == "down":
                choices.action_cursor_down()
            return
        if column.help:
            column.help = []
            column.draw()
            self._tell_line()
            return
        self.say("")
        if column.overview:
            by = {"up": -1, "down": 1, "pageup": -8, "pagedown": 8}.get(key)
            if by:
                column.overview.step(by)
            elif key in ("left", "right"):
                column.overview.fold(key == "left")
                self._load_near()
            column.draw()
            return
        if key in ("right", "space") and self.texts.is_missing(column.way.here):
            self._then = key  # its search is on its way
            self._load_near()
            return
        match key:
            case "up" | "down":
                column.step(-1 if key == "up" else 1)
            case "left":
                column.back()
            case "right":
                if not (self._is_at_end() and self._to_open()):
                    self._enter()
            case "space":
                self._read_on()
            case "home":
                column.home()
            case "pageup" | "pagedown":
                column.turn_page(-1 if key == "pageup" else 1)

    def _enter(self) -> None:
        """Go to what the chosen words lead to, or look for it."""
        branch = self.column.way.chosen()
        if branch is None:
            return
        if not branch.is_gap:
            self.column.enter()
        elif branch.need is None:
            self.say("Your sources have no passage that speaks to this.")
        elif self.growth is None:
            self._look_for([branch])
        elif branch.key in self.growth.at or branch.key in self.column.waiting:
            self.say("This is looked for already. Esc stops it.")
        elif self.growth.can_stop:
            self._wait_for([*self._queue, branch])
            self.column.refresh_texts()
            self._tell_line()
        else:
            self.say(_BUSY)

    def _read_on(self) -> None:
        way = self.column.way
        if way.question is None:
            self._enter()
            return
        if self._waits():
            self.say(_COMING)
            return
        if self.column.read_on():
            return
        if not self.typed:
            self._set_mode(_REASON)
            end = "You have read it all. What do you say yourself?"
            self._ended_at = way.here
            if many := len(self._unlooked()):
                left = "1 phrase is open" if many == 1 else f"{many} phrases are open"
                end = f"All read, {left}. What do you say yourself?"
            self.query_one(Thought).placeholder = end
            self._tell_line()

    def _unlooked(self) -> list[tuple[int, Need]]:
        """The phrases below the question that were not looked for yet."""
        way = self.column.way
        if way.question is None:
            return []
        return self.texts.unlooked(way.spots[way.question].search)

    def _is_at_end(self) -> bool:
        """Whether reading on has just ended here."""
        return self._mode == _REASON and self._ended_at == self.column.way.here

    def _to_open(self) -> bool:
        """Go to the first phrase that was not looked for yet. Return whether there is one."""
        way = self.column.way
        for node, need in self._unlooked():
            spots = self.texts.route(way.spots[way.question].search, node)
            for one in self.texts.branches(spots[-1]):
                if one.need is need:
                    self.column.go(spots)
                    way.pick(one)
                    self._set_mode(_ASK)
                    self.column.draw()
                    self.on_column_moved()
                    return True
        return False

    def _waits(self) -> bool:
        """Whether all that is there is read, and the search that the text is in finds more."""
        way = self.column.way
        is_growing = self.growth is not None and any(at in way.spots for at in self.growth.at)
        return is_growing and not self.column.more and way.next() is None

    def on_column_scrolled(self) -> None:
        self._tell_line()

    def on_column_moved(self) -> None:
        # The message can come late, after the line was turned at the text that it tells of.
        if not self.typed and self._mode == _REASON and self.column.way.here != self._own_at:
            self._set_mode(_ASK)
        self._load_near()
        self._tell_line()
        self._show_originals()

    def action_turn(self) -> None:
        """Tab: take a command, show other texts of the tree, or write a reasoning."""
        composer, choices = self.query_one(Composer), self._list()
        if choices is not None:
            if self._picker is None and choices.highlighted is not None:
                self.write(self._shown[choices.highlighted].title)
        elif self._picker is not None:
            if self._picker.files:
                self.query_one(Files).focus()
        elif self.column.overview:
            self.column.overview.turn()
            self.column.draw()
            self._tell_line()
            composer.focus()
        elif self.column.way.here != TOP:
            self.say("")
            self._set_mode(_ASK if self._mode != _ASK else _REASON)

    def action_reason(self) -> None:
        """Let the person write their own reasoning about the text or its question."""
        if self._picker or self.column.overview:
            return
        if self.column.way.here == TOP:
            self.say("Go to a question first: a reasoning belongs to a question or a passage.")
            return
        self._set_mode(_REASON)

    def _list(self) -> OptionList | None:
        """The list of the picker that is open."""
        if not self.query_one("#picker").display:
            return None
        ticking = self._picker is not None and self._picker.ticks is not None
        return self.query_one("#ticks" if ticking else "#choices", OptionList)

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
        """Stop what grows, or else the work on the sources."""
        if self.growth and self.growth.can_stop:
            self._stop_growth()
        elif self.job and self.job.ended is None:
            self.job.stop()
            self.say(f"Stopping: {self.job.title} …")
        else:
            self.say("Nothing is running.")

    def action_stop(self) -> None:
        """Escape: go back from a list, empty the line, or stop what grows, one after the other."""
        if self.column.help:
            self.steer("left")
        elif (picker := self._picker) is not None:
            self._close_picker()
            if picker.back:
                self._guarded(picker.back)
        elif self.column.overview:
            self._close_overview(None)
        elif self.typed:
            self.write("")
            if self._sum:
                self._drop_sum()
        elif self._mode != _ASK:
            self._drop_sum()
            self._set_mode(_ASK)
            self.say("")
        elif self.growth and self.growth.can_stop:
            self._stop_growth()
        else:
            self.say("")

    def action_new(self) -> None:
        """Go to the top, where the next question stands on its own."""
        self._leave_lists()
        self.column.top()
        self._set_mode(_ASK)

    def _leave_lists(self) -> None:
        self._close_picker()
        if self.column.overview:
            self._close_overview(None)

    def action_searches(self) -> None:
        self._leave_lists()
        self._guarded(self._commands.searches)

    def action_overview(self) -> None:
        """Show the whole tree, or go back to the text."""
        if self.column.overview:
            self._close_overview(None)
            return
        self._close_picker()
        self._draft = self.typed
        self.say("")
        self.column.open_overview()
        self._show_line()
        self.write("")
        self._tell_line()
        self._load(self.texts.roots)

    def _close_overview(self, row: Any) -> None:
        self.column.leave_overview(row)
        self._show_line()
        self.write(self._draft)
        self._tell_line()

    def action_know(self) -> None:
        """Note that the person knows the passage, or that they do not."""
        spot = self.column.way.here
        if (node := self.texts.node(spot)) is None:
            self.say("Go to a passage first, to note that you know it.")
        elif self._guarded(lambda: self.desk.know(self.texts.searches[spot.search], node)):
            self.texts.know(spot, node.known)
            self.column.refresh_texts()
            self._tell_line()

    # What the person removes.

    def action_remove(self) -> None:
        """Remove the text that is read, or the marked one of the questions or the whole tree."""
        picker, column = self._picker, self.column
        if picker is not None or (self.typed and not column.overview):
            choices = self._list()
            if picker is None or picker.drop is None:
                if not (picker and picker.files):
                    self.line.action_delete_right()
            elif self._shown and choices.highlighted is not None:
                picker.drop(self._shown[choices.highlighted].value)
            return
        if column.help:
            return
        if column.overview:
            row = column.overview.chosen
            spots, branch = (list(row.spots), row.branch) if row else ([TOP], None)
        elif column.way.here == TOP:
            branch = column.way.chosen()
            spots = [TOP, branch.to] if branch else [TOP]
        else:
            spots, branch = column.way.spots, column.way.led()
        if branch is None or branch.is_gap:
            self.say("There is nothing here to remove.")
        elif self.growth:
            self.say(_BUSY)
        elif branch.to.kind == "computation" and self.texts.computation(branch.to) is self._sum:
            self._drop_sum()  # it is not kept yet
            self._set_mode(_ASK)
        else:
            part = self.texts.part(spots[-2], branch)
            self._remove(part, self._called(branch.to), [self.texts.mark(some) for some in spots])

    def remove_question(self, number: int) -> None:
        """Remove a question of the list of all."""
        if self.growth:
            self.say(_BUSY)
            return
        texts, spot = self.texts, Spot("question", self.texts.key(number))
        way = [TOP, spot] if spot.search in texts.roots else []
        if spot.search in texts.searches:
            way = texts.route(spot.search)
        self._remove(Part("question", number), self._called(spot), [*map(texts.mark, way)])

    def _called(self, spot: Spot) -> str:
        """How a text is called when it goes and comes back."""
        said = self.texts.title(spot)
        return said or f"“{cut(' '.join(self.texts.text(spot).split()), 40)}”"

    def _remove(self, part: Part, name: str, marks: list[Hashable]) -> None:
        """Remove something at once, or ask first when the person's own words would go with it."""

        def run() -> None:
            gone = self.desk.remove(part)
            self._removed.append((gone, name, marks))
            said = f"Removed {name}{gone.with_it}. Ctrl+Z brings it back."
            self._renew(gone, said)

        def look() -> None:
            would = self.desk.remove(part, only_look=True)
            if not would.reasonings:
                run()
                return
            before, draft = self._picker, self._draft

            def back() -> None:
                if before:
                    self.pick(before)
                self._draft = draft

            def done(yes: bool) -> None:
                back()
                if yes:
                    run()

            choices = [
                Choice(False, "No", "leave it as it is"),
                Choice(True, "Yes", "Ctrl+Z brings it back"),
            ]
            self.pick(Picker(f"Remove {name}{would.with_it}?", done, choices, back=back))

        self._guarded(look)

    def action_bring_back(self) -> None:
        """Bring back what was removed last, or undo what was typed last."""
        if self._picker is None and self.typed and isinstance(self.line, Thought):
            self.line.undo()
            return
        if self._picker is not None and self._picker.renew is None:
            return
        if self.growth:
            self.say(_BUSY)
            return
        if not self._removed:
            self.say("Nothing was removed since you started.")
            return
        gone, name, marks = self._removed[-1]

        def run() -> None:
            self.desk.restore(gone)
            self._removed.pop()
            self._renew(gone, f"{name} is back.", marks)

        self._guarded(run)

    def _renew(self, changed: Removed, said: str, to: list[Hashable] | None = None) -> None:
        """Read again what was removed from, or brought back to, and show it. `to` leads to a text
        that came back.
        """
        texts = self.texts
        wanted = [some for some in changed.touched if texts.key(some) in texts.searches]
        self._work += 1
        growth = self.growth = Growth("One moment", self._work, can_stop=False)

        def failed(_: str) -> None:
            self.column.way.back(0)
            texts.forget()
            self.relist()

        self._ended = failed

        def show(found: list[Search], kept: list, loose: list[Computation]) -> None:
            if growth is not self.growth:
                return
            self.growth = None
            marks = self.column.marks()
            texts.renew(found, changed.searches, kept, loose)
            self.column.follow(marks)
            if to and self.column.overview:
                self.column.overview.go(texts.walk(to), len(to))
                self.column.draw()
            elif to and self._picker is None:
                self.column.go(texts.walk(to))
            self._load_near()
            picker = self._picker
            if picker and picker.renew:
                at = self._list().highlighted or 0
                picker.choices = picker.renew()
                self.refresh_picker(picker, at)
                self._said_before = said  # what was said before the list came is over
            self._tick()
            self._tell_line()
            self.say(said)

        def work() -> None:
            found = [self.desk.load(number) for number in wanted]
            kept, loose = self.desk.kept(), self.desk.computed(_LOOSE)
            if self.is_running:
                self.call_from_thread(show, found, kept, loose)

        self._start(work, growth.number)

    def _tell_line(self) -> None:
        """Say below the line what the keys do. A click does it too."""
        if not self.query("#line"):
            return
        room, pieces = self.column.size.width - self.column.left - 2, []
        for key, does, action in self._keys():
            wide = len(f"{key} {does}   ")
            if wide > room + 3:
                break
            room -= wide
            does = does.replace("[", "\\[")
            does = f"[@click=app.{action}]{does}[/]" if action else does
            pieces.append(f"[$key]{key}[/] {does}")
        self.query_one("#line", Static).update("   ".join(pieces))

    def _keys(self) -> list[tuple[str, str, str]]:
        """The keys that matter now: each with what it does, and the action for a click."""
        if self.column.overview:
            shows = SHOWS[self.column.overview.shows]
            return [
                ("↑↓", "move", ""),
                ("→←", "unfold, fold", ""),
                ("Enter", "go there", "send"),
                ("Tab", f"shows {shows}", "turn"),
                ("Ctrl+D", "remove", "remove"),
                ("Esc", "back", "stop"),
            ]
        if self.column.help:
            return [("Esc", "back", "stop")]
        if self._mode == _COMPUTE:
            return [("Enter", "compute", "send"), ("Esc", "back", "stop")]
        if self.typed:
            sends = "put my sources beside it" if self._mode == _REASON else "ask"
            turns = "make it a question" if self._mode == _REASON else "make it my reasoning"
            keys = [("Enter", sends, "send"), ("Tab", turns, "turn"), ("Esc", "clear", "stop")]
            return [some for some in keys if some[0] != "Tab" or self.column.way.here != TOP]
        way, chosen = self.column.way, self.column.way.chosen()
        if self._mode == _REASON:
            keys = [("Tab", "ask a question instead", "turn")]
            if self._is_at_end() and self._unlooked():
                keys = [("→", "to an open phrase", "steer('right')"), *keys]
                return [*keys, ("?", "keys", "help_keys")]
            does = "look for it" if chosen and chosen.is_gap else "read again"
            keys += [("→", does, "steer('right')")] if chosen else []
            return [*keys, ("?", "keys", "help_keys")]
        keys = []
        if self._waits():
            keys.append(("Esc", "stop the search", "stop"))
        elif self.column.more or way.question is not None:
            keys.append(("Space", self._space(), "steer('space')"))
        if self.column.is_tall and way.here != TOP:
            keys.append(("↑↓", "scroll", ""))
        if way.question is not None and len(way.spots) - 1 - way.question > 2:
            keys.append(("Home", "to the question", "steer('home')"))
        is_free = self.growth is None or self.growth.can_stop
        is_asked = chosen and chosen.key in (*self.column.growing, *self.column.waiting)
        if chosen and chosen.is_gap and chosen.need and is_free and not is_asked:
            keys.append(("→", "look for it", "steer('right')"))
        elif chosen and chosen.to and (way.here == TOP or chosen.to.kind != "passage"):
            keys.append(("→", "open", "steer('right')"))
        return [*keys, ("?", "keys", "help_keys")]

    def _space(self) -> str:
        """What Space does now."""
        if self.column.more:
            return "more of this text"
        way = self.column.way
        if (found := way.next()) is None:
            return "write your own words"
        n, branch = found
        chosen = way.chosen()
        if n == len(way.spots) - 1 and chosen and chosen.key == branch.key:
            return "read on"
        words = cut(self.column.label(branch).strip("“”"), 24)
        return f"{'on' if n == len(way.spots) - 1 else 'up'} to “{words}”"

    def every_key(self) -> list[tuple[str, str]]:
        return [
            ("↑ ↓", "other words, or another line. In a long text they scroll"),
            ("→", "read what stands below, or look for it"),
            ("←", "back up"),
            ("Space", "read on"),
            ("Home", "back to the question"),
            ("Tab", "ask, or write your own reasoning"),
            ("Enter", "send the line, or open the page"),
            ("Ctrl+K", "I know this passage, or not any more"),
            ("Ctrl+D", "remove this, with what hangs only below it"),
            ("Ctrl+Z", "bring back what was removed"),
            ("Ctrl+T", "the whole tree"),
            ("Ctrl+N", "the top, for a question of its own"),
            ("Ctrl+O", "your earlier questions"),
            ("Esc", "clear, go back, stop what grows"),
            ("/", "commands"),
            ("Ctrl+Q", "leave"),
        ]

    def action_help_keys(self) -> None:
        self.press("?")

    def action_steer(self, key: str) -> None:
        self.steer(key)

    # What Enter does.

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.action_send()

    def action_send(self) -> None:
        """Enter: send what is typed, or open the page."""
        if (choices := self._list()) is not None or self._picker is not None:
            self._take(choices.highlighted if choices is not None else None)
        elif self.column.help:
            self.steer("left")
        elif self.column.overview:
            if row := self.column.overview.chosen:
                self._close_overview(row)
        elif not (typed := self.typed.strip()):
            self._open_here()
        elif self._mode == _COMPUTE:
            self._submit_sum(" ".join(typed.splitlines()))
        elif self.growth:
            self.say(_BUSY)
        elif self._mode == _REASON:
            self._reason(typed)
        else:
            self._ask(" ".join(typed.splitlines()))

    def _open_here(self) -> None:
        """Open the page of the text, or change what was computed."""
        spot = self.column.way.here
        if spot.kind == "computation" and (some := self.texts.computation(spot)):
            self.start_sum()
            self.write(some.line)
        elif spot.kind == "figure":
            figure = self.texts.figure(spot)
            self._open_at(figure.place, figure.title)
        elif node := self.texts.node(spot):
            if node.gone:
                self.say("This passage does not stand in its source any more.")
            else:
                self._open_at(node.place, node.title)
        else:
            self.steer("right")

    def _open_at(self, place: Place, title: str) -> None:
        self.say(f"Opening {title} …")
        self.later(lambda: self.desk.show(place, title), self.say)

    # What makes the tree grow, in threads.

    def _about(self) -> int:
        """The position of the question or the passage that something typed is about."""
        spots = self.column.way.spots
        kinds = ("question", "passage", "top")
        return next(n for n in reversed(range(len(spots))) if spots[n].kind in kinds)

    def _hang(self, about: int, spot: Spot) -> None:
        """Go to a new text below the one at a position of the way."""
        self.column.way.back(about)
        self.column.way.enter(Branch(spot))
        self.write("")
        self._set_mode(_ASK)
        self.column.refresh_texts()
        self.column.draw()
        self.on_column_moved()

    def _ask(self, question: str) -> None:
        about = self._about()
        above = self.column.way.spots[about]
        if self.texts.is_missing(above):
            return
        on, pointed = (
            (None, None) if above == TOP else (self.texts.searches[above.search], above.at)
        )
        spot = self.texts.ask(question, above)
        self._hang(about, spot)

        def work(report: Callable) -> None:
            self.desk.ask(question, report, on, pointed)

        def came(search: Search) -> None:
            self.texts.grow(spot.search, search)

        def ended(why: str) -> None:
            search = self.texts.searches[spot.search]
            if search.id is None:
                self._undo(spot, question, _ASK)
            elif not why and not search.found:
                self.say("Your sources have no passage that speaks to this question.")

        self._grow("Finding passages", (spot,), work, came, ended)

    def _reason(self, text: str) -> None:
        if len(text) < _LEAST:
            self.say("Write a full sentence, so that there is something to compare.")
            return
        about = self._about()
        above = self.column.way.spots[about]
        if above == TOP or self.texts.is_missing(above):
            self.say("Go to a question first: a reasoning belongs to a question or a passage.")
            return
        search = self.texts.searches[above.search]
        spot = self.texts.write(text, above)
        self._hang(about, spot)

        def ended(why: str) -> None:
            if len(search.reasonings) <= spot.at:
                self._undo(spot, text, _REASON)
            else:
                self.texts.drop(spot)

        self._grow(
            "Putting your sources beside it",
            (spot,),
            lambda report: self.desk.weigh(search, above.at, text, report),
            ended=ended,
            search=search,
        )

    def _look_for(self, some: Sequence[Branch]) -> None:
        """Look for some phrases of a search at the same time."""
        search = self.texts.searches[some[0].search]
        before = [len(one.need.links) for one in some]

        def ended(why: str) -> None:
            pairs = zip(some, before, strict=True)
            if not why and all(len(one.need.links) == had for one, had in pairs):
                self.say("Not found in your sources.")

        what = "Looking once more"
        if len(some) > 1:
            what = f"Looking for {len(some)} phrases"
        elif some[0].words:
            what = f"Looking for “{cut(some[0].words, 24)}”"
        self._grow(
            what,
            tuple(one.key for one in some),
            lambda report: self.desk.grow(search, [(one.node, one.need) for one in some], report),
            ended=ended,
            search=search,
        )

    def _undo(self, spot: Spot, text: str, mode: str) -> None:
        """Take a new text away that came to nothing, and put its words back into the line."""
        at = self.column.way.position(spot)
        if at is not None:
            self.column.way.back(at - 1)
        self.texts.drop(spot)
        if not self.typed and self._picker is None and not self.column.overview:
            self._set_mode(mode)
            self.write(text)

    def _grow(
        self,
        what: str,
        at: tuple[Hashable, ...],
        work: Callable[[Callable], None],
        came: Callable[[Search], None] = lambda _: None,
        ended: Callable[[str], None] = lambda _: None,
        search: Search | None = None,
    ) -> None:
        """Do work that the tree grows from. It goes on wherever the person goes, until they stop
        it. `work` gets the `report` for the desk, `came` each state of the search, and `ended` is
        called at the end, with what went wrong or "".
        """
        self._work += 1
        growth = self.growth = Growth(what, self._work, at, search)
        self.column.growing, self._ended = at, ended

        def on_screen(change: Callable[..., None], *values: object) -> None:
            if growth is not self.growth or not self.is_running:
                raise Stopped
            self.call_from_thread(change, *values)

        def grown(search: Search) -> None:
            growth.search = self._last = search
            came(search)
            self._grown()

        def done() -> None:
            note = growth.search.note if growth.search else ""
            self._end_growth(note)
            if note:
                self.later(self.look_at_servers)

        def guarded() -> None:
            work(lambda search, line: on_screen(grown, search))
            on_screen(done)

        self._start(guarded, growth.number)
        self._tick()
        self._tell_line()

    def _grown(self) -> None:
        """Show what is new. Nothing moves that the person reads."""
        if self.column.overview:
            self.column.overview.changed()
        self.column.refresh_texts()
        if self._said == _COMING and not self._waits():
            self.say("")
        self._tell_line()
        self._show_originals()

    def _end_growth(self, why: str = "") -> None:
        ended, self.growth, self.column.growing = self._ended, None, ()
        ended(why)
        self._tick()
        self._grown()
        if why:
            self.say(why)
        self._look_for_next()

    def _wait_for(self, some: list[Branch]) -> None:
        self._queue, self.column.waiting = some, [one.key for one in some]

    def _look_for_next(self) -> None:
        """Look for the phrases that wait, all those of one search at the same time, unless they
        were found in the meantime.
        """
        while self._queue and self.growth is None:
            number = self._queue[0].search
            here = [one for one in self._queue if one.search == number]
            self._wait_for([one for one in self._queue if one.search != number])
            search = self.texts.searches.get(number)
            needs = [need for node in search.nodes for need in node.needs] if search else []
            open_ones = [
                one
                for one in here
                if not one.need.links and any(need is one.need for need in needs)
            ]
            if open_ones:
                self._look_for(open_ones)

    def _stop_growth(self) -> None:
        self._work += 1
        if search := self.growth.search:
            search.end()
        self._wait_for([])
        self._end_growth("Stopped. What was found is kept.")

    def _failed(self, line: str, number: int | None) -> None:
        if number is not None and self.growth:
            if self.growth.at:
                self._wait_for([])  # they would fail in the same way
            self._end_growth(line)
        self.say(line)

    def _start(
        self,
        work: Callable[[], None],
        number: int | None = None,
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
                    self.call_from_thread(self._failed, why_failed(error), number)

        threading.Thread(target=guarded, daemon=True).start()

    # Computations.

    def start_sum(self) -> None:
        """Let the person type what is to be computed."""
        self._leave_lists()
        self._drop_sum()
        self._set_mode(_COMPUTE)
        self.say("In words, in LaTeX, or as in integrate(exp(-x**2), (x, -oo, oo))")

    def _place_of_sum(self) -> tuple[int, int, list[Computation]]:
        """Where a computation hangs: the position on the way, the key of its search and those that
        are there.
        """
        way = self.column.way
        at = way.question or 0
        key = way.spots[at].search
        return at, key, self.texts.searches[key].computed if key else self.texts.loose

    def _submit_sum(self, text: str) -> None:
        """Compute an expression. Other words become one first, for the person to agree with."""
        if self.growth:
            self.say(_BUSY)
            return
        at, key, done = self._place_of_sum()
        agreed = self._sum if self._sum and self._sum.line == text else None
        node = self.texts.node(self.column.way.here)
        passage = node.text if node else ""
        number = self.texts.searches[key].id if key else None
        self._work += 1
        growth = self.growth = Growth("Computing", self._work)
        self._ended = lambda _: None

        def wait() -> None:
            if growth is not self.growth or not self.is_running:
                raise Stopped

        def show(change: Callable[..., None], *values: object) -> None:
            wait()
            self.call_from_thread(change, *values)

        def offer(some: Computation) -> None:
            self._end_growth()
            self._sum = self.texts.waiting = some
            self.texts.waits_at = key
            self.write(some.line)
            self._see_sum(at, Spot("computation", key, len(done)))
            self.say("Is this what you mean? Enter computes it. Change it here if it is not.")

        def computed(some: Computation) -> None:
            self._end_growth()
            self._sum = self.texts.waiting = None
            done.append(some)
            self.write("")
            self._set_mode(_ASK)
            self._see_sum(at, Spot("computation", key, len(done) - 1))

        def work() -> None:
            try:
                made = self.desk.compute(text, agreed.typed if agreed else "", number, wait)
            except Unreadable:
                if agreed:
                    raise
                growth.what = "Writing it as an expression"
                show(offer, self.desk.translate(text, passage, wait))
            else:
                show(computed, made)

        self.say("")
        self._start(work, growth.number)

    def _see_sum(self, at: int, spot: Spot) -> None:
        self.column.way.back(at)
        self.column.way.enter(Branch(spot))
        self.column.refresh_texts()
        self.column.draw()
        self._tell_line()
        self._show_originals()

    def _drop_sum(self) -> None:
        """Forget the expression that waits for the person to agree with it."""
        if self._sum is None:
            return
        spot = self.column.way.here
        if spot.kind == "computation" and self.texts.computation(spot) is self._sum:
            self.column.way.back()
        self._sum = self.texts.waiting = None
        self.column.refresh_texts()

    # The searches of the store.

    def load(self, number: int, need: int | None = None) -> None:
        """Go to a kept search, at the phrase with the number `need` when one is given."""
        self._leave_lists()
        self.say("Opening the question …")

        def look() -> list[Search]:
            search = self.desk.load(number)
            return [*(self.desk.load(above) for above, _ in search.thread), search]

        def then(found: list[Search]) -> None:
            for search in found:
                if self.texts.key(search.id) not in self.texts.searches:
                    self.texts.put(search)
            key = self.texts.key(number)
            node = 0
            for n, some in enumerate(self.texts.searches[key].nodes):
                if need is not None and need in (one.id for one in some.needs):
                    node = n
            way = self.column.way
            spots = self.texts.route(key, node)
            for branch in self.texts.branches(spots[-1]):
                if need is not None and branch.need and branch.need.id == need:
                    way.choose(spots[-1], branch)
            way.read.clear()
            self.say("")
            self.column.refresh_texts()
            self.column.go(spots)

        self.later(look, then)

    def _load_near(self) -> None:
        """Read the searches that the person can see into or go to next."""
        way, wanted = self.column.way, []
        if self.column.overview:
            row = self.column.overview.chosen
            wanted = [row.spots[-1]] if row else []
        else:
            wanted = [way.here]
            wanted += [one.to for one in way.branches() if way.here != TOP and one.to]
            if (chosen := way.chosen()) and chosen.to:
                wanted.append(chosen.to)
        self._load([spot.search for spot in wanted if spot.kind == "question"])

    def _load(self, keys: list[int]) -> None:
        new = [
            key
            for key in dict.fromkeys(keys)
            if key > 0 and key not in self.texts.searches and key not in self._loading
        ]
        if not new:
            return
        self._loading.update(new)

        def look() -> None:
            for key in new:
                try:
                    search = self.desk.load(key)
                except Exception as error:
                    if self.is_running:
                        self.call_from_thread(self._loaded, key, None, why_failed(error))
                    continue
                if not self.is_running:
                    return
                self.call_from_thread(self._loaded, key, search)

        self.later(look)

    def _loaded(self, key: int, search: Search | None, why: str = "") -> None:
        self._loading.discard(key)
        if search is None:
            self._then = ""
            self.say(why)
            return
        if key not in self.texts.searches:
            self.texts.put(search)
        if self.column.overview:
            self.column.overview.changed()
            # Below a question can be others, and all are wanted to find a text in them.
            self._load([self.texts.key(n) for some in search.further.values() for n, _ in some])
        self.column.refresh_texts()
        self._tell_line()
        if self._then and self.column.way.here.search == key:
            then, self._then = self._then, ""
            self.steer(then)
        elif self.column.way.here.search == key:
            self._load_near()
            self._show_originals()

    def relist(self) -> None:
        """Read the list of the questions again."""
        if not self.settings.has_library:
            self.say("No source is read yet. /add reads your first files.")
            return
        try:
            self.texts.take(self.desk.kept())
            self.texts.loose = self.desk.computed(_LOOSE)
        except Exception as error:
            unfinished = setup.is_unfinished(self.settings)
            later = "What you added cannot be searched yet. /setup does the rest."
            self.say(later if unfinished else why_failed(error))
            return
        self.column.refresh_texts()
        self._load_near()
        if not self.texts.roots and self.column.way.here == TOP:
            self.say("Ask your first question.")

    def reload(self) -> None:
        """Show the texts as they are kept now."""
        if self.growth:
            return
        spots = self.column.way.spots
        places = [node.place if (node := self.texts.node(spot)) else None for spot in spots]
        numbers = dict.fromkeys(
            some.id for spot in spots if (some := self.texts.searches.get(spot.search)) and some.id
        )

        def then(found: list[Search]) -> None:
            self.texts.forget()
            for search in found:
                self.texts.put(search)
            way = [TOP]
            for spot, place in zip(spots[1:], places[1:], strict=True):
                there = {
                    self.texts.name(one.to): one for one in self.texts.branches(way[-1]) if one.to
                }
                name = ("passage", place) if place else spot
                if name not in there:
                    break
                way.append(there[name].to)
            self.column.refresh_texts()
            self.column.go(way)

        self.later(lambda: [self.desk.load(number) for number in numbers], then)

    # The pictures.

    def _show_originals(self) -> None:
        """Get the pictures of the texts on the screen, and then those that a step can need."""
        if self.reader.unknown and self.desk.there:
            self.later(self._ask_kinds)
        if self.reader.originals is None:
            return
        self._needs = self.column.wants, self.column.ahead
        if not self._cutting:
            self._cutting = True
            self._start(self._make_originals)

    def _make_originals(self) -> None:
        """Make the pictures that are wanted at the moment, until all are there."""
        originals, tried = self.reader.originals, set()
        try:
            while self.is_running and originals is self.reader.originals:
                wants, ahead = self._needs
                formulas = [some for some in tuple(self.reader.formulas)]

                def new(some: list[Key], tried: set = tried) -> list[Key]:
                    return [key for key in some if key not in tried and not originals.is_tried(key)]

                now = new([*wants, *formulas])
                next_ones = [] if now else new(ahead)[:_AT_ONCE]
                if not now and not next_ones:
                    return
                tried.update(now or next_ones)  # one that is away is asked for with the next step
                ink = self._look.inks["ink"]
                stamp = self.column.room, ink, self._look.inks["soft"]
                if originals.make([*wants, *(now or next_ones)], ink, stamp, self._send) and now:
                    self.call_from_thread(self._show_new)
        finally:
            self._cutting = False

    def _show_new(self) -> None:
        self.column.refresh_texts()
        self._needs = self.column.wants, self.column.ahead

    def _ask_kinds(self) -> None:
        """Ask the other computer what its sources are, and set its Markdown anew."""
        if self.reader.ask_kinds(self.desk.there) and self.is_running:
            self.call_from_thread(self.column.refresh_texts)

    def _send(self, signs: str) -> None:
        """Write to the terminal what is not text."""
        if signs and self._driver is not None:
            self._driver.write(signs)
            self._driver.flush()

    def on_resize(self, event: events.Resize) -> None:
        self._width, self._height = event.size  # `self.size` still has the one before
        if (choices := self._list()) is not None:
            self.refresh_picker(at=choices.highlighted or 0)
        if self._resized:
            self._resized.stop()
        self._resized = self.set_timer(0.2, self._fit)  # once, when the size stays

    def _fit(self) -> None:
        """Set everything for the new size."""
        for name in ("#picker", "#write", "#state", "#line"):
            right = 2 if name == "#line" else self.column.right  # the keys can need more room
            self.query_one(name).styles.padding = (0, right, 0, self.column.left)
        self.reader.formulas.clear()
        self.column.fresh()
        self._tell_line()
        self._show_originals()

    def say(self, line: str) -> None:
        """Say something in place of the keys, until the next one is pressed."""
        self._said = line
        state = self.query_one("#state", Static)
        state.update(line)
        state.display = bool(line)
        self.query_one("#line").display = not line and self._picker is None
