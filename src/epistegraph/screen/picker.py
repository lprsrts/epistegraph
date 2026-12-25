"""What a picker asks. The lists, the ticks and the matching are Textual's own."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any

from textual.fuzzy import Matcher

# In a longer text the letters of almost any word are found somewhere, so whole words must fit.
_LONG = 40


@dataclass(frozen=True, slots=True)
class Choice:
    """A line to choose. `detail` explains it."""

    value: Any
    title: str
    detail: str = ""


@dataclass(slots=True)
class Picker:
    """A question that is answered by choosing or by typing.

    `done` gets the value of the choice, or with `ticks` the list of the values that were ticked.
    `free` gets a typed text that is no choice, and without it none is taken. With `files` the
    choices are the files and folders of the computer, and `done` gets a path. `start` stands in the
    composer at the beginning, and `secret` hides what is typed. `loading` is shown as long as the
    choices are looked up, and `none` when there are none. `back` opens what Escape goes back to.
    With `always` something is shown for every typed text. `seen` gets the value of each choice that
    the person comes past, and None when the picker closes.
    """

    title: str
    done: Callable[[Any], None]
    choices: Sequence[Choice] = ()
    free: Callable[[str], None] | None = None
    ticks: list[Any] | None = None
    files: bool = False
    start: str = ""
    secret: bool = False
    loading: str = ""
    none: str = ""
    back: Callable[[], None] | None = None
    always: bool = False
    seen: Callable[[Any], None] | None = None

    def shown(self, text: str) -> list[Choice]:
        """Return the choices for what is typed. An unchanged `start` leaves out none."""
        if self.secret or (self.start and text == self.start):
            return list(self.choices)
        return closest(text, self.choices, self.always)


def closest(text: str, choices: Sequence[Choice], always: bool = False) -> list[Choice]:
    """Return the choices that fit the text, the closest first.

    When no title has the letters, those that look alike are taken, and then those whose detail has
    the words. With `always` there is at least one.
    """
    text = text.strip().removeprefix("/").casefold()
    if not text:
        return list(choices)
    matcher = Matcher(text)

    def score(title: str) -> float:
        title = title.removeprefix("/")
        if len(title) > _LONG:
            return float(all(word in title.casefold() for word in text.split()))
        return matcher.match(title)

    scores = [(score(some.title), some) for some in choices]
    if found := [row for row in scores if row[0]]:
        return [some for _, some in sorted(found, key=lambda row: -row[0])]
    names = {some.title.removeprefix("/").casefold(): some for some in choices}
    alike = [names[name] for name in get_close_matches(text, names, n=5)]
    words = text.split()
    found = alike or [some for some in choices if all(w in some.detail.casefold() for w in words)]
    if always and not found:
        found = [names[name] for name in get_close_matches(text, names, n=1, cutoff=0)]
    return found
