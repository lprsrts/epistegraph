"""The looks of the screen: night and paper in the colours of the owl, that of the terminal itself,
and the themes of Textual.
"""

import os
import re
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial

from rich.style import Style
from textual._ansi_sequences import ANSI_SEQUENCES_KEYS
from textual._color_constants import ANSI_COLORS
from textual._xterm_parser import XTermParser
from textual.color import Color
from textual.keys import Keys
from textual.message import Message
from textual.theme import BUILTIN_THEMES, Theme

AUTO = "auto"  # one of two themes that the person has chosen, as the terminal is dark or light
TERMINAL = "terminal"  # the background and the colours of the terminal, see `native`

# `own` is the colour of what the person wrote, `chosen` lies behind the chosen line, and `line` is
# that of borders and rules.
NIGHT = Theme(
    "night",
    primary="#ffd800",
    secondary="#8ea2ff",
    accent="#ffd800",
    success="#8fd6a4",
    warning="#ffa463",
    error="#ff6b6b",
    foreground="#f2ede0",
    background="#14143a",
    surface="#14143a",
    panel="#232b6b",
    dark=True,
    variables={"own": "#ff78a5", "chosen": "#232b6b", "line": "#3d4694"},
)
PAPER = Theme(
    "paper",
    primary="#2c3fc4",
    secondary="#2c3fc4",
    accent="#8a6400",
    success="#2a7a45",
    warning="#a84b08",
    error="#c01f2e",
    foreground="#14143a",
    background="#f3eee1",
    surface="#f3eee1",
    panel="#f7e39a",
    dark=False,
    variables={"own": "#c4185a", "chosen": "#f7e39a", "line": "#b9b2a6"},
)
_OTHERS = {
    name: theme
    for name, theme in BUILTIN_THEMES.items()
    if not theme.ansi and not name.startswith("textual-")
}
THEMES = {some.name: some for some in (NIGHT, PAPER)} | _OTHERS

NAMES = (NIGHT.name, PAPER.name, TERMINAL, *_OTHERS)  # what can be chosen, besides `AUTO`

_READABLE = 4.5  # the contrast that WCAG asks of text
_VISIBLE = 3.0  # what is enough for a colour of the terminal, which the person has chosen
# The colours of the terminal by their numbers, for what they mean here.
_NATIVE = {"error": 1, "success": 2, "warning": 3, "secondary": 4, "own": 5, "primary": 6}
_ASKED = [n for number in _NATIVE.values() for n in (number, number + 8)]  # and the brighter ones

# A terminal that tells when it turns dark or light sends these. For Textual a message is a key.
TELL, TELL_NO_MORE = "\x1b[?2031h\x1b[?996n", "\x1b[?2031l"
DARK_KEY, LIGHT_KEY = "f23", "f24"
ANSI_SEQUENCES_KEYS["\x1b[?997;1n"] = (Keys.F23,)
ANSI_SEQUENCES_KEYS["\x1b[?997;2n"] = (Keys.F24,)


def _contrast(one: Color, other: Color) -> float:
    """The contrast of two colours as WCAG defines it, from 1 to 21."""

    def light(color: Color) -> float:
        parts = [
            c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color.normalized
        ]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    low, high = sorted((light(one), light(other)))
    return (high + 0.05) / (low + 0.05)


def _inks(ground: Color, text: Color, soft: Color, mark: Color, came: Color) -> dict[str, str]:
    """The colours of a passage as printed: `mark` lies behind chosen words, and `on` is theirs."""
    named = {"ink": text, "soft": soft, "on": ground, "mark": mark, "came": came}
    return {name: color.hex6 for name, color in named.items()}


@dataclass(frozen=True, slots=True)
class Look:
    """The styles of the texts, each made readable on the background and on the chosen line."""

    text: Style
    soft: Style  # what is said about a text
    question: Style
    node: Style  # the marks of the passages
    link: Style  # the phrases that connect them
    gap: Style  # what is missing
    own: Style  # what the person wrote
    good: Style
    bad: Style
    line: Style
    mark: Style  # the chosen words
    came: Style  # the words that led to the next text
    inks: dict[str, str]  # for pictures as "#rrggbb", by the names above and those of `_inks`
    variables: dict[str, str]  # for the CSS

    @classmethod
    def of(cls, theme: Theme) -> "Look":
        colors = theme.to_color_system().generate()
        ground = Color(*Color.parse(colors["background"]).rgb)
        text = ground + Color.parse(colors["foreground"])
        some = theme.variables

        def color(name: str) -> Color:
            return ground + Color.parse(some.get(name) or colors[name])

        chosen = color("chosen") if "chosen" in some else ground.blend(color("primary"), 0.16)

        def contrast(color: Color) -> float:
            return min(_contrast(color, ground), _contrast(color, chosen))

        enough = min(_READABLE, 0.8 * contrast(text))  # some themes have a pale text themselves

        def readable(color: Color) -> Color:
            for part in range(10):
                if contrast(found := color.blend(text, part / 10)) >= enough:
                    return found
            return text

        def style(color: Color, bold: bool = False) -> Style:
            return Style(color=readable(color).hex6, bold=bold)

        soft = ground.blend(text, 0.6)
        line = color("line") if "line" in some else ground.blend(text, 0.28)
        mark = readable(color("primary"))
        came = ground.blend(mark, 0.4)
        return cls(
            text=style(text),
            soft=style(soft),
            question=style(color("primary"), bold=True),
            node=style(color("accent"), bold=True),
            link=style(color("secondary")),
            gap=style(color("warning")),
            own=style(color("own" if "own" in some else "success")),
            good=style(color("success")),
            bad=style(color("error")),
            line=Style(color=line.hex6),
            mark=Style(color=ground.hex6, bgcolor=mark.hex6),
            came=Style(color=text.hex6, bgcolor=came.hex6),
            inks=_inks(ground, text, readable(soft), mark, came)
            | {"link": readable(color("secondary")).hex6, "gap": readable(color("warning")).hex6},
            variables={
                "chosen": chosen.hex6,
                "near": ground.blend(chosen, 0.5).hex6,
                "line": line.hex6,
                "soft": readable(soft).hex6,
                "key": readable(color("accent")).hex6,
                "own": readable(color("own" if "own" in some else "success")).hex6,
                "ground": ground.hex6,
            },
        )

    @classmethod
    def native(cls, terminal: "Terminal") -> "Look":
        """The look in the colours of the terminal.

        The text and the background are its own, so a picture or a window behind it stays visible.
        A colour is changed only when the terminal has said that it could hardly be read.
        """
        ground, text = terminal.shades()
        chosen = ground.blend(text, 0.18)
        own = Color.parse("ansi_default")

        def contrast(color: Color) -> float:
            return min(_contrast(color, ground), _contrast(color, chosen))

        def native(name: str) -> Color:
            number = _NATIVE[name]
            for some in (number, number + 8):  # the same, and brighter
                known = terminal.palette.get(some)
                if known is None or contrast(known) >= _VISIBLE:
                    return Color.parse(f"ansi_{ANSI_COLORS[some]}")
            known = terminal.palette[number]
            shades = (known.blend(text, part / 10) for part in range(1, 10))
            return next((some for some in shades if contrast(some) >= _VISIBLE), own)

        def style(color: Color, bold: bool = False) -> Style:
            return Style(color=color.rich_color, bold=bold)

        def shade(name: str) -> Color:
            """The same as numbers, for a picture. What the terminal did not say is as usual."""
            color = native(name)
            known = terminal.palette.get(color.ansi) if color.ansi is not None else None
            return known or (text if color.ansi == -1 else Color(*color.rgb))

        soft, line = ground.blend(text, 0.65), ground.blend(text, 0.28)
        came = ground.blend(shade("primary"), 0.4)
        return cls(
            text=style(own),
            soft=style(soft),
            question=style(native("primary"), bold=True),
            node=style(native("primary"), bold=True),
            link=style(native("secondary")),
            gap=style(native("warning")),
            own=style(native("own")),
            good=style(native("success")),
            bad=style(native("error")),
            line=style(line),
            mark=style(native("primary")) + Style(reverse=True),
            came=Style(color=text.rich_color, bgcolor=came.rich_color),
            inks=_inks(ground, text, soft, shade("primary"), came)
            | {"link": shade("secondary").hex6, "gap": shade("warning").hex6},
            variables={
                "chosen": chosen.hex6,
                "near": ground.blend(chosen, 0.5).hex6,
                "line": line.hex6,
                "soft": soft.hex6,
                "key": native("primary").hex,
                "own": native("own").hex,
                "ground": ground.hex6,
            },
        )


@dataclass(frozen=True, slots=True)
class Terminal:
    """What the terminal says about itself.

    `is_dark`: whether its background is, also when it does not say. `name`: such as "ghostty
    1.2.3", or "". It is right through ssh and in a container too, where the environment is not
    that of the terminal. `cell`: the width and the height of a sign in pixels, when it says so.
    `ground`, `ink`: the colours of its background and its text, and `palette`: its other colours by
    their numbers, each when it says so.
    """

    is_dark: bool = True
    name: str = ""
    cell: tuple[int, int] | None = None
    ground: Color | None = None
    ink: Color | None = None
    palette: dict[int, Color] = field(default_factory=dict)

    def shades(self) -> tuple[Color, Color]:
        """Its background and its text, or what they are in most terminals."""
        usual = ("#000000", "#ffffff") if self.is_dark else ("#ffffff", "#000000")
        return self.ground or Color.parse(usual[0]), self.ink or Color.parse(usual[1])


def native(terminal: Terminal) -> Theme:
    """The theme in the colours of the terminal, for the parts of the screen that Textual draws."""
    colors, kind = Look.native(terminal).variables, "dark" if terminal.is_dark else "light"
    usual = BUILTIN_THEMES[f"ansi-{kind}"].variables  # the CSS of Textual needs some of them
    return Theme(
        f"{TERMINAL}-{kind}",
        **{name: f"ansi_{ANSI_COLORS[_NATIVE[name]]}" for name in _NATIVE if name != "own"},
        accent=colors["key"],
        foreground="ansi_default",
        background="ansi_default",
        surface="ansi_default",
        panel=colors["chosen"],
        boost="ansi_default",
        dark=terminal.is_dark,
        ansi=True,
        variables=usual
        | {
            "block-cursor-foreground": "ansi_default",
            "block-cursor-background": colors["chosen"],
            "block-cursor-blurred-foreground": "ansi_default",
            "block-cursor-blurred-background": colors["near"],
            "block-hover-background": colors["near"],
            "input-selection-foreground": "ansi_default",
            "input-selection-background": colors["line"],
            "screen-selection-foreground": "ansi_default",
            "screen-selection-background": colors["line"],
        },
    )


def _color(answer: bytes, what: bytes) -> Color | None:
    """The colour that the terminal gives for `what`, the number of a question."""
    form = rb"\x1b\]" + what + rb";rgba?:([\da-f]+)/([\da-f]+)/([\da-f]+)"
    if not (found := re.search(form, answer, re.I)):
        return None
    return Color(*(round(int(part, 16) / (16 ** len(part) - 1) * 255) for part in found.groups()))


# Its background, its text, its other colours, its name, the size of a sign, and at last what every
# terminal answers, so that nobody waits for one that knows only that.
_QUESTION = (
    "\x1b]11;?\x1b\\\x1b]10;?\x1b\\"
    + "".join(f"\x1b]4;{n};?\x1b\\" for n in _ASKED)
    + "\x1b[>0q\x1b[16t\x1b[c"
)
_LAST = r"\x1b\[\?[\d;]*c"
_ANSWER = re.compile(
    r"\x1b\](?:4;\d+|1[01]);[^\x07\x1b]*(?:\x07|\x1b\\)"
    rf"|\x1bP>\|[^\x1b]*\x1b\\|\x1b\[6;\d+;\d+t|{_LAST}"
)
_BEGUN = re.compile(r"\x1b(?:\][^\x07\x1b]*\x1b?|P[^\x1b]*\x1b?|\[[?\d;]*)?$")  # and not all there


def _understood(answer: bytes) -> Terminal:
    dark, name, cell = True, "", None
    if ground := _color(answer, b"11"):
        red, green, blue = ground.normalized
        dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.5
    palette = {n: some for n in _ASKED if (some := _color(answer, b"4;%d" % n))}
    if found := re.search(rb"\x1bP>\|([^\x1b\x07]*)", answer):
        name = found[1].decode("utf-8", "replace")
    if (found := re.search(rb"\x1b\[6;(\d+);(\d+)t", answer)) and int(found[1]) and int(found[2]):
        cell = int(found[2]), int(found[1])
    return Terminal(dark, name, cell, ground, _color(answer, b"10"), palette)


def ask_terminal() -> Terminal:
    """Ask the terminal about itself. This reads from it, so it must be before the screen starts."""
    try:
        import termios  # not on Windows
        import tty
        from select import select
    except ImportError:
        return Terminal()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return Terminal()
    file, answer = sys.stdin.fileno(), b""
    before = termios.tcgetattr(file)
    try:
        tty.setcbreak(file)
        os.write(sys.stdout.fileno(), _QUESTION.encode())
        while not re.search(_LAST.encode(), answer) and select([file], [], [], 0.5)[0]:
            answer += os.read(file, 4096)
    except OSError:
        return Terminal()
    finally:
        termios.tcsetattr(file, termios.TCSAFLUSH, before)
    return _understood(answer)


class Listener:
    """Asks the terminal about itself while the screen runs.

    The thread of Textual goes on to read, and what the terminal answers is taken out of what it
    has read. Nothing else may read, and that thread must not be put in the place of another: it
    knows how the terminal counts the places of the mouse, and a new one would take each click for
    one far outside the window.
    """

    def __init__(self) -> None:
        self._tell: Callable[[Terminal], None] | None = None  # as long as an answer is awaited
        self._answer = self._held = ""
        self._until = self._since = 0.0
        try:
            from textual.drivers import linux_driver
        except ImportError:  # on Windows, where nothing is asked
            self._can = False
        else:
            self._can = True
            linux_driver.XTermParser = partial(_Parser, self)

    @property
    def waits(self) -> bool:
        return self._tell is not None

    def ask(self, send: Callable[[str], None], tell: Callable[[Terminal], None]) -> None:
        """Send the question. `tell` gets the answer, in the thread that reads."""
        if not self._can:
            tell(Terminal())
            return
        self._answer, self._until, self._tell = "", time.monotonic() + 3, tell
        send(_QUESTION)

    def take(self, text: str) -> str:
        """Return what was read without the answers. The beginning of one is held back."""
        if not (self.waits or self._held):
            return text
        text, self._held = self._held + text, ""
        self._answer += "".join(_ANSWER.findall(text))
        text = _ANSWER.sub("", text)
        if re.search(_LAST, self._answer):
            self._done()
        elif begun := _BEGUN.search(text):
            text, self._held, self._since = text[: begun.start()], begun[0], time.monotonic()
        return text

    def late(self) -> str:
        """Return what was held back and was no answer, such as the key Escape."""
        now, held = time.monotonic(), ""
        if self._held and now - self._since > 0.1:
            held, self._held = self._held, ""
        if self.waits and now > self._until:
            self._done()
        return held

    def _done(self) -> None:
        tell, self._tell = self._tell, None
        if tell:
            tell(_understood(self._answer.encode()))


class _Parser(XTermParser):
    """What the thread of Textual gives the text to that it reads."""

    def __init__(self, listener: Listener, debug: bool = False) -> None:
        super().__init__(debug)
        self._listener = listener

    def feed(self, data: str) -> Iterable[Message]:
        # Without any text it would take this for the end.
        if data and not (data := self._listener.take(data)):
            return
        yield from super().feed(data)

    def tick(self) -> Iterable[Message]:
        yield from super().tick()
        if held := self._listener.late():
            yield from super().feed(held)
