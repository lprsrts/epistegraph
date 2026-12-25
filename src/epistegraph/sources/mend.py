"""Repair what is lost when the text of a PDF file is read.

Many PDF files draw an umlaut as two signs, so "für" comes out as "f¨ur". A hyphen at the end of a
line gets lost, so "Gleich- und Wechselstrom" comes out as "Gleichund Wechselstrom", or it stays
inside a word. Where the letters alone do not tell what stood there, the other words of the same
source decide, and in doubt the text stays as it is.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from difflib import SequenceMatcher

VERSION = "1"  # of these rules: a map made with others gets its texts anew

_LETTER = r"[^\W\d_]"
_SMALL = "a-zäöüß"
_LARGE = "A-ZÄÖÜ"

_UMLAUT_INSIDE = re.compile(rf"(?<={_LETTER})¨([aouAOUı])|(?<={_LETTER})¨ ([aou])(?={_LETTER})")
_UMLAUT_FIRST = re.compile(
    rf"¨([aouAOU])(?={_LETTER})|(?<=[fF]\.)¨(u)(?!\w)|(?<=[fF]\. )¨(u)(?!\w)"
)
_UMLAUT_APART = re.compile(rf"(?<!\S)¨ ([aouAOU])(?=[{_SMALL}]{{3}})")
# No consonants: in "Morgan´sche" the mark is an apostrophe.
_ACUTE = re.compile(r"(?<=[A-Za-z])´([aeiouyAEIOU])(?![\d_])|(?<!\S)´([AE])(?=[a-z])")
_GRAVE = re.compile(r"(?<=[A-Za-zé])`([aeu])(?=[a-z])")
_DOUBLE_ACUTE = re.compile(r"(?<=[A-Za-z])˝([ou])")
_CEDILLA = re.compile(r"(?<=[A-Za-z])(?:(c)¸|¸(c))(?=[a-z])")
_SOFT_HYPHEN = re.compile(r"\xad\s*")
_NOT = re.compile(r"\u0338\s*([=∈<>≤≥⊂⊆≡∼|])")  # the stroke stands before its sign
# Signs of fonts whose letters have no names. The reader takes others for them.
_SIGNS = str.maketrans({"➲": "·", "❼": "•", "✲": "→"})

_AND = "und|oder|sowie|bzw"
_AND_JOINED = re.compile(rf"\b({_LETTER}{{3,}})({_AND})\b(?=\.? {_LETTER})")
_WORD_IN_ITSELF = re.compile(
    r"(?:.*(?:grund|verbund|befund|ground|sound|bound|found|pound)|korund|gesund|schlund|schwund"
    r"|schund|pfund|.*(?:de|en)[ck]oder)",
    re.IGNORECASE,
)
_SPLIT = re.compile(rf"\b({_LETTER}*[{_SMALL}]{{2}})- ([{_SMALL}]{{2,}})\b")
_AFTER_HYPHEN = frozenset(
    """
    und oder bzw beziehungsweise respektive sowie anstelle sondern als bis auf gleich noch statt mit
    wie von zu zum zur in im an am bei durch für gegen nach über unter vor
    wenn aber auch ist sind wird werden
    """.split()
)
_TWO_WORDS = re.compile(
    rf"(?<![\w/.@])([{_LARGE}{_SMALL}][{_SMALL}]{{3,}})([{_LARGE}][{_SMALL}]{{2,}})"
)
_MISREAD = re.compile(rf"\b{_LETTER}*[{_SMALL}][IB][{_SMALL}]{_LETTER}*\b")

_GERMAN = frozenset("der die das und ist nicht eine wird mit für".split())
_ENGLISH = frozenset("the of and is that are with this for not".split())


def texts(some: Sequence[str]) -> list[str]:
    """Return the texts of one source, repaired."""
    found = [_letters(text) for text in some]
    words = _words(found)
    if sum(words[word] for word in _GERMAN) <= sum(words[word] for word in _ENGLISH):
        return found
    return [_hyphens(text, words) for text in found]


def umlauts(text: str) -> str:
    """Put the two dots onto their letters. That is all that can be repaired in code."""
    if "¨" in text:
        for pattern in (_UMLAUT_INSIDE, _UMLAUT_FIRST, _UMLAUT_APART):
            text = pattern.sub(_marked("\u0308"), text)
    return text


def follow(part: str, old: str, new: str) -> str:
    """Return what became of a part of the text `old` when it was repaired to `new`."""
    start = old.find(part)
    if start < 0 or not part:
        return _letters(part)
    end = start + len(part)
    first, last = 0, len(new)
    for what, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        same = what == "equal"
        if a <= start < b:
            first = c + (start - a if same else 0)
        if a < end <= b:
            last = c + (end - a) if same else d
    return new[first:last]


def _marked(mark: str) -> Callable[[re.Match[str]], str]:
    """What puts a mark onto the letter that a pattern found, when there is such a letter."""

    def one(match: re.Match[str]) -> str:
        letter = next(filter(None, match.groups())).replace("ı", "i")
        whole = unicodedata.normalize("NFC", letter + mark)
        return whole if len(whole) == 1 else match[0]

    return one


def _letters(text: str) -> str:
    """Put the marks onto their letters, and take out the hyphens that only a line end needs."""
    text = umlauts(text)
    text = _CEDILLA.sub(_marked("\u0327"), text)
    text = _ACUTE.sub(_marked("\u0301"), text)
    text = _GRAVE.sub(_marked("\u0300"), text)
    text = _DOUBLE_ACUTE.sub(_marked("\u030b"), text)
    text = _NOT.sub(lambda match: unicodedata.normalize("NFC", match[1] + "\u0338"), text)
    return _SOFT_HYPHEN.sub("", text).translate(_SIGNS)


def _words(some: Iterable[str]) -> Counter[str]:
    """How often each word stands in the texts, in small letters, without the halves of words."""
    words: Counter[str] = Counter()
    for text in some:
        words.update(re.findall(rf"{_LETTER}+", _SPLIT.sub(" ", text).lower()))
    return words


def _hyphens(text: str, words: Counter[str]) -> str:
    """Repair the words of a German text that a line end took apart or put together."""

    def and_joined(match: re.Match[str]) -> str:
        first = match[1].lower()
        if _WORD_IN_ITSELF.fullmatch(match[1] + match[2]) or not _begins(first, words):
            return match[0]
        return f"{match[1]}- {match[2]}"

    def split(match: re.Match[str]) -> str:
        first, second = match[1], match[2]
        if second in _AFTER_HYPHEN:
            return match[0]
        alone = len(second) < 3 or len(first) < 3 or words[second]
        return first + second if words[(first + second).lower()] or not alone else match[0]

    def two_words(match: re.Match[str]) -> str:
        there = words[match[1].lower()] and words[match[2].lower()]
        return f"{match[1]}-{match[2]}" if there else match[0]

    def misread(match: re.Match[str]) -> str:
        right = re.sub(
            rf"(?<=[{_SMALL}])[IB](?=[{_SMALL}])", lambda m: "l" if m[0] == "I" else "ß", match[0]
        )
        return right if words[right.lower()] > words[match[0].lower()] else match[0]

    text = _AND_JOINED.sub(and_joined, text)
    text = _SPLIT.sub(split, text)
    text = _MISREAD.sub(misread, text)
    return _TWO_WORDS.sub(two_words, text)


def _begins(first: str, words: Counter[str]) -> bool:
    """Whether another word of the source begins with this one, as "Gleichstrom" with "gleich"."""
    joined = re.compile(rf"(?:{_AND})?$")
    return bool(words[first]) or any(
        word.startswith(first) and not joined.fullmatch(word[len(first) :]) for word in words
    )
