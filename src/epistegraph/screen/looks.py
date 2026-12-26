"""The looks of the screen: night and paper in the colours of the owl, and the themes of Textual."""

import os
import re
import sys
from dataclasses import dataclass

from rich.style import Style
from textual._ansi_sequences import ANSI_SEQUENCES_KEYS
from textual.color import Color
from textual.keys import Keys
from textual.theme import BUILTIN_THEMES, Theme

AUTO = "auto"  # night or paper, as the terminal is dark or light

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

_READABLE = 4.5  # the contrast that WCAG asks of text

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
    ink: str  # the colour of formulas, as "#rrggbb"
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
            ink=text.hex6,
            variables={
                "chosen": chosen.hex6,
                "near": ground.blend(chosen, 0.5).hex6,
                "line": line.hex6,
                "soft": readable(soft).hex6,
                "key": readable(color("accent")).hex6,
            },
        )


@dataclass(frozen=True, slots=True)
class Terminal:
    """What the terminal says about itself.

    `is_dark`: whether its background is, also when it does not say. `name`: such as "ghostty
    1.2.3", or "". It is right through ssh and in a container too, where the environment is not
    that of the terminal. `cell`: the width and the height of a sign in pixels, when it says so.
    """

    is_dark: bool = True
    name: str = ""
    cell: tuple[int, int] | None = None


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
        # Every terminal answers the last question, so nobody waits for one that knows only that.
        os.write(sys.stdout.fileno(), b"\x1b]11;?\x1b\\\x1b[>0q\x1b[16t\x1b[c")
        while not re.search(rb"\x1b\[\?[\d;]*c", answer) and select([file], [], [], 0.5)[0]:
            answer += os.read(file, 256)
    except OSError:
        return Terminal()
    finally:
        termios.tcsetattr(file, termios.TCSAFLUSH, before)
    dark, name, cell = True, "", None
    if found := re.search(rb"rgb:([\da-f]+)/([\da-f]+)/([\da-f]+)", answer, re.I):
        red, green, blue = (int(part, 16) / (16 ** len(part) - 1) for part in found.groups())
        dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.5
    if found := re.search(rb"\x1bP>\|([^\x1b\x07]*)", answer):
        name = found[1].decode("utf-8", "replace")
    if (found := re.search(rb"\x1b\[6;(\d+);(\d+)t", answer)) and int(found[1]) and int(found[2]):
        cell = int(found[2]), int(found[1])
    return Terminal(dark, name, cell)
