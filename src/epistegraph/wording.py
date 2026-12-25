"""How things are said to the person: in one line, with numbers, and without keys."""

import os
from collections.abc import Iterable
from unicodedata import normalize


def one_line(text: str) -> str:
    """The text without line breaks. The name of a file or a folder can hold one."""
    return " ".join(text.splitlines())


def count(number: int, what: str) -> str:
    return f"{number:,} {what}{'' if number == 1 else 's'}"


def has(text: str, words: Iterable[str]) -> bool:
    """Whether the text has all these words, in small or capital letters."""
    text = normalize("NFC", text).casefold()
    return all(normalize("NFC", word).casefold() in text for word in words)


def why_failed(error: Exception) -> str:
    """Return the error in one line, without the keys of the model providers.

    A key is the value of an environment variable whose name ends in `_API_KEY`. Python names the
    whole header in its error when a key holds a line break.
    """
    text = " ".join(str(error).split()) or type(error).__name__
    for name, key in os.environ.items():
        if name.endswith("_API_KEY"):
            for part in key.split():
                text = text.replace(part, "[key]")
    return text
