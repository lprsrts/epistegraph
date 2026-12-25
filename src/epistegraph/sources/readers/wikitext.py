"""Prepare the text of a wiki article for Docling.

Wikis write a part of their sentences with templates. Docling knows few of them and leaves out the
others, or a part of what they say: of "{{convert|3|to|12|m}}" it would leave "3 to". So those that
stand for words, numbers and signs are written out here. All others are left to Docling, which drops
them: boxes, notes to authors, references.

It runs in the Python of Docling, for `documents.py`, and needs only the standard library.
"""

import re
from collections.abc import Callable

_KEPT = re.compile(
    r"<(math|chem|nowiki|pre|syntaxhighlight|source|code)\b[^>/]*>.*?</\1\s*>|<!--.*?-->",
    re.DOTALL | re.IGNORECASE,
)
_INNERMOST = re.compile(r"\{\{([^{}]*)\}\}")
_BAR = re.compile(r"\|(?![^\[\]]*\]\])")  # but not one inside a link
_GALLERY = re.compile(r"<gallery\b[^>]*>(.*?)</gallery\s*>", re.DOTALL | re.IGNORECASE)
_DRAWN = re.compile(r"<(timeline|imagemap|graph)\b[^>]*>.*?</\1\s*>", re.DOTALL | re.IGNORECASE)
_EMPTY = re.compile(r"(?<=\s)\((?:[\s,;:/·]|\bor\b)*\)\s?")  # what a template that was left out had
_SCRIPT = re.compile(r"<su([bp])>([^<>{}\x02]{1,12})</su\1>", re.IGNORECASE)
_AWAY = re.compile(r"\x02(\d+)\x03")

_ABOVE = str.maketrans("0123456789+-−=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱ")
_BELOW = str.maketrans("0123456789+-−=()", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎")

_BETWEEN = {
    "to": " to ", "-": "–", "–": "–", "and": " and ", "or": " or ", "by": " by ", "x": " × ",
    "×": " × ", "*": " × ", "+/-": " ± ", "±": " ± ", "to(-)": " to ", "to about": " to about ",
    "+": " + ", "and(-)": " and ",
}  # fmt: skip
_UNITS = {
    "C": "°C", "F": "°F", "C-change": "°C", "F-change": "°F", "km2": "km²", "m2": "m²",
    "cm2": "cm²", "mm2": "mm²", "mi2": "sq mi", "sqmi": "sq mi", "sqft": "sq ft", "ft2": "sq ft",
    "sqkm": "km²", "sqm": "m²", "m3": "m³", "km3": "km³", "cm3": "cm³", "cuft": "cu ft",
    "cumi": "cu mi", "mph": "mph", "kph": "km/h", "g/cm3": "g/cm³", "kg/m3": "kg/m³",
    "m/s2": "m/s²", "/km2": "/km²", "/sqmi": "/sq mi", "PD/km2": "/km²", "PD/sqmi": "/sq mi",
}  # fmt: skip
_SECOND = {"ft": "in", "lb": "oz", "st": "lb", "mi": "yd"}  # units that come in pairs

_NUMBER = re.compile(r"[-−–+]?[\d.,/ ]*\d[\d.,/⁄ ]*(?:e[-+]?\d+)?")


def prepared(text: str) -> str:
    """The text with its templates for words, numbers and signs written out."""
    away: list[str] = []

    def put_away(found: str) -> str:
        away.append(found)
        return f"\x02{len(away) - 1}\x03"

    text = re.sub("[\x02-\x04]", "", text)
    text = _KEPT.sub(lambda found: put_away(found[0]), text)
    text = _GALLERY.sub(_captions, _DRAWN.sub("", text))

    def write_out(found: re.Match[str]) -> str:
        written = _template(found[1])
        return put_away(found[0]) if written is None else written

    for _ in range(12):  # from the innermost one on
        text, many = _INNERMOST.subn(write_out, text)
        if not many:
            break
    text = re.sub("\x04[ \t]*", "", text)  # a line that begins with a space would be code
    text = _SCRIPT.sub(lambda found: raised(found[2], low=found[1] in "bB"), text)
    while _AWAY.search(text):
        text = _AWAY.sub(lambda found: away[int(found[1])], text)
    return text


def tidy(text: str) -> str:
    """A sentence without the empty parentheses that a left out template leaves."""
    return _EMPTY.sub("", text) if "(" in text else text


def raised(text: str, low: bool = False) -> str:
    """The text as a power or an index. Without signs for it, 10^{6} would read 106."""
    small = text.strip()
    if not small:
        return text
    before, after = text[: len(text) - len(text.lstrip())], text[len(text.rstrip()) :]
    made = small.translate(_BELOW if low else _ABOVE)
    if not any(a == b for a, b in zip(small, made, strict=True)):
        return before + made + after
    if not re.fullmatch(r"[\w+−–-]{1,6}", small) or small in ("st", "nd", "rd", "th"):
        return text
    return f"{before}{'_' if low else '^'}{small}{after}"


def _captions(gallery: re.Match[str]) -> str:
    """The pictures of a gallery as pictures with a caption, which Docling knows."""
    found = []
    for line in gallery[1].splitlines():
        _, bar, caption = line.partition("|")
        caption = re.sub(r"^(?:(?:alt|link|page)=[^|]*\|)+", "", caption).strip()
        if bar and caption and not caption.startswith(("alt=", "link=")):
            found.append(f"[[File:a.jpg|thumb|{caption}]]")
    return "\n\n" + "\n\n".join(found) + "\n\n"


def _template(inside: str) -> str | None:
    """What a template says, None when it is left to Docling."""
    name, *rest = _BAR.split(inside)
    name = " ".join(name.replace("_", " ").split()).casefold()
    if name.startswith("formatnum:"):
        return name.removeprefix("formatnum:")
    given: list[str] = []
    named: dict[str, str] = {}
    for part in rest:
        key, equals, value = part.partition("=")
        if equals and re.fullmatch(r"\s*[\w -]{1,20}\s*", key):
            named[key.strip().casefold()] = value.strip()
        else:
            given.append(part.strip())
    for at in range(1, 7):  # "1=" is the first one, written with its number
        if str(at) in named and len(given) == at - 1:
            given.append(named[str(at)])
    if name in _SIGNS:
        return _SIGNS[name]
    if name in _TEXTS:
        at = _TEXTS[name]
        return given[at] if len(given) > at else (given[-1] if given else "")
    if name in _APART:
        return f"\n\n{given[0]}\n\n\x04" if given else ""
    if name.startswith("lang-"):
        return given[0] if given else ""
    if make := _MADE.get(name):
        return make(given, named) if given else ""
    return None


def _convert(given: list[str], _: dict[str, str]) -> str:
    """A quantity as it was measured, without the units that it is converted into."""
    said, at = given[0], 1
    while at + 1 < len(given) and given[at].casefold() in _BETWEEN:
        said += _BETWEEN[given[at].casefold()] + given[at + 1]
        at += 2
    if at >= len(given):
        return said
    unit = given[at]
    said += _with_unit(unit)
    if at + 2 < len(given) and _SECOND.get(unit) == given[at + 2] and _number(given[at + 1]):
        said += f" {given[at + 1]}{_with_unit(given[at + 2])}"
    return said


def _with_unit(unit: str) -> str:
    unit = _UNITS.get(unit, unit)
    return unit if unit.startswith("/") else f" {unit}"


def _number(text: str) -> bool:
    return _NUMBER.fullmatch(text) is not None


def _fraction(given: list[str], _: dict[str, str]) -> str:
    if len(given) == 1:
        return f"1/{given[0]}"
    return f"{given[0]}/{given[1]}" if len(given) == 2 else f"{given[0]} {given[1]}/{given[2]}"


def _value(given: list[str], named: dict[str, str]) -> str:
    said = given[0]
    if len(given) == 2:
        said += f" ± {given[1]}"
    elif len(given) > 2:
        said += f" +{given[1].lstrip('+')} −{given[2].lstrip('-−')}"
    if power := named.get("e"):
        said = (f"({said})" if len(given) > 1 else said) + _ten([power], {})
    unit = named.get("u") or named.get("ul") or ""
    under = named.get("up") or named.get("upl") or ""
    return said + (f" {unit}" if unit else "") + (f"/{under}" if under else "")


def _ten(given: list[str], _: dict[str, str]) -> str:
    return f" × 10{raised(given[0])}"


def _circa(given: list[str], _: dict[str, str]) -> str:
    return " – ".join(f"c. {some}" for some in given[:2])


def _japanese(given: list[str], _: dict[str, str]) -> str:
    more = ", ".join(filter(None, given[1:3]))
    return f"{given[0]} ({more})" if given[0] and more else given[0] or more


def _molecule(given: list[str], _: dict[str, str]) -> str:
    """A formula of chemistry, whose numbers are low and whose charge is high."""
    said = re.sub(r"(?<=[A-Za-z)\]])\d+", lambda found: found[0].translate(_BELOW), "".join(given))
    return re.sub(r"[\^(]?(\d*[+−-])\)?$", lambda found: found[1].translate(_ABOVE), said)


_SIGNS = {
    "ndash": "–", "mdash": "—", "–": "–", "—": "—", "snd": " – ", "spnd": " – ", "spd": " – ",
    "spaced ndash": " – ", "spaced en dash": " – ", "snds": " – ", "dash": " – ", "em dash": "—",
    "en dash": "–", "·": " · ", "•": " • ", "dot": " · ", "middot": " · ", "bull": " • ",
    "nbsp": " ", "space": " ", "thinsp": " ", "spaces": " ", "okina": "ʻ", "hamza": "ʾ",
    "ayin": "ʿ", "'": "'", "minus": "−", "times": "×", "pi": "π", "tau": "τ", "phi": "φ",
    "=": "=", "\\": " / ", "break": " ", "br": " ", "clear": "", "-": "",
}  # fmt: skip
# Which of the things that are given is the text that is read.
_TEXTS = dict.fromkeys(
    """
    nowrap|nobr|nobold|noitalic|small|smaller|big|larger|large|huge|center|centre|mvar|math|var|em
    |strong|bold|italics title|abbr|abbrlink|tooltip|flag|flagcountry|flagu|ill|interlanguage link
    |link-interwiki|smallcaps|sc|sc1|underline|uline|u|strikethrough|text|char|angbr|gloss
    |as written|not a typo|proper name|visible anchor|vanchor|anchored|linktext|wikt-lang|kbd
    |title|q|ship name|no wrap|nowrap begin|first|mono|codett|tt|serif|sans-serif|overline|wrap
    """.replace("\n", "")
    .replace("    ", "")
    .split("|"),
    0,
) | dict.fromkeys(("lang", "langx", "color", "colour", "font color", "fontcolor"), 1)
# These stand apart from the text around them.
_APART = frozenset(
    "quote|cquote|blockquote|quotation|quote box|block quote|bq|rquote|poem|poemquote|verse"
    "|term|defn|block indent|bi|blockindent|numblk|equation|pull quote|centered pull quote".split(
        "|"
    )
)
_MADE: dict[str, Callable[[list[str], dict[str, str]], str]] = {
    "convert": _convert,
    "cvt": _convert,
    "circa": _circa,
    "c.": _circa,
    "ca.": _circa,
    "frac": _fraction,
    "sfrac": _fraction,
    "fraction": _fraction,
    "tfrac": _fraction,
    "val": _value,
    "e": _ten,
    "10^": lambda given, _: f"10{raised(given[0])}",
    "sup": lambda given, _: raised(given[0]),
    "sub": lambda given, _: raised(given[0], low=True),
    "su": lambda given, named: "",
    "nihongo": _japanese,
    "nihongo2": _japanese,
    "nihongo3": _japanese,
    "chem": _molecule,
    "chem2": _molecule,
    "gaps": lambda given, _: " ".join(given),
    "radic": lambda given, _: f"√({given[0]})" if len(given[0]) > 1 else f"√{given[0]}",
    "sqrt": lambda given, _: f"√({given[0]})" if len(given[0]) > 1 else f"√{given[0]}",
    "unit": lambda given, _: " ".join(given[:2]),
    "as of": lambda given, _: "As of " + " ".join(reversed(given[:3])),
    "transliteration": lambda given, _: given[-1],
    "translit": lambda given, _: given[-1],
    "transl": lambda given, _: given[-1],
    "ship": lambda given, _: " ".join(filter(None, given[:2])),
    "abs": lambda given, _: f"|{given[0]}|",
    "ordinal": lambda given, _: given[0],
    "langle": lambda given, _: "⟨",
    "isotope": lambda given, _: "".join(reversed(given[:2])),
}
