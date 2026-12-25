"""Read a file of plain text, Markdown or code into the blocks of a source.

These files have lines and no pages. A page of such a source is a piece that is read together: a
section, or a function. Its number is the line where it starts, so it never goes down. Each block
also has its own line.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from markdown_it import MarkdownIt

from ..source import PAGES, Block

MARKDOWN = frozenset(("md", "markdown", "mdx", "qmd", "rmd"))
TEXT = frozenset(("txt", "text", "rst", "adoc", "asciidoc", "org", "tex", "log", "srt", "vtt"))
CODE = frozenset(
    """
    py pyi pyx js jsx mjs cjs ts tsx mts cts vue svelte astro c h cc cpp cxx hpp hh hxx ino m mm
    cu cl metal glsl vert frag comp hlsl wgsl cs java kt kts scala sc groovy gradle go rs swift
    dart rb php pl pm lua r jl hs lhs ml mli fs fsx clj cljs cljc edn ex exs erl hrl elm nim zig v
    sv vhd vhdl d pas f f90 f95 for cob asm s sh bash zsh fish ps1 bat cmd awk sed tcl vim el lisp
    scm rkt sql graphql gql proto thrift css scss sass less cmake mk nix tf hcl toml yaml yml ini
    cfg conf properties dockerfile typ sol gd wat matlab mojo
    """.split()
)
NAMES = {
    "makefile": "code",
    "dockerfile": "code",
    "justfile": "code",
    "rakefile": "code",
    "gemfile": "code",
    "procfile": "code",
    "cmakelists.txt": "code",
    "readme": "text",
    "license": "text",
    "copying": "text",
    "authors": "text",
    "changelog": "text",
    "notice": "text",
    "todo": "text",
}

MAX_BYTES = 5_000_000  # a larger file of this kind is data or was made by a program
MAX_LINE = 20_000  # characters; a longer line of code was made by a program
PIECE = 1500  # characters: larger code is split, smaller code is joined
LONG = 3000  # characters of a block, so that all of it goes into its vector
PAGE = 4000  # characters that are read together
BLOCKS = 200  # blocks on a page at most


def kind_of(file: Path) -> str | None:
    """Return "markdown", "text" or "code" by the name of the file, None when it tells nothing."""
    if known := NAMES.get(file.name.lower()):
        return known
    ending = file.suffix.lower().removeprefix(".")
    for kind, endings in (("markdown", MARKDOWN), ("text", TEXT), ("code", CODE)):
        if ending in endings:
            return kind
    return None


def text_of(data: bytes) -> str:
    """Return the text of a file, with "\\n" as the end of a line.

    UTF-8 and UTF-16 with its mark are known, and other bytes are read as Western European text.
    Raises ValueError when the file is not text or is too large.
    """
    if len(data) > MAX_BYTES:
        raise ValueError(f"larger than {MAX_BYTES // 1_000_000} MB")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
    elif b"\0" in data:
        raise ValueError("not a text file")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def blocks(kind: str, text: str, name: str) -> tuple[Block, ...]:
    """Return the blocks of a text. `kind` is one that `kind_of` gives.

    `name` is the name of the file. It is the section of code that stands in no function or class.
    Raises ValueError when the text has too many lines, or is code that a program made.
    """
    lines = text.split("\n")
    if len(lines) >= PAGES:
        raise ValueError(f"more than {PAGES - 1} lines")
    if kind == "code" and max(map(len, lines)) > MAX_LINE:
        raise ValueError("a line is so long that a program must have made the file")
    match kind:
        case "markdown":
            pieces = _markdown(text, lines)
        case "code":
            pieces = _code(lines, name)
        case _:
            pieces = _paragraphs(lines)
    return tuple(_paged(pieces))


@dataclass(frozen=True, slots=True)
class _Piece:
    """Some lines of a file. `line` counts from 1. `section` is what they stand under."""

    line: int
    kind: str
    text: str
    section: str = ""


def _paged(pieces: Iterable[_Piece]) -> Iterator[Block]:
    """The blocks of the pieces, with a heading where another section starts."""
    page = size = count = 0
    section = ""
    for whole in pieces:
        for piece in _short(whole):
            if (
                not page
                or piece.section != section
                or size + len(piece.text) > PAGE
                or count >= BLOCKS
            ):
                page, size, count = piece.line, 0, 0
            if piece.section != section:
                section = piece.section
                yield Block(page, "heading", section, line=piece.line)
            yield Block(page, piece.kind, piece.text, line=piece.line)
            size += len(piece.text)
            count += 1


def _short(piece: _Piece) -> Iterator[_Piece]:
    """The piece, cut at the ends of lines when it is longer than `LONG`."""
    if len(piece.text) <= LONG:
        yield piece
        return
    start, held, size = piece.line, [], 0
    for number, line in enumerate(piece.text.split("\n"), piece.line):
        if held and size + len(line) > LONG:
            yield _Piece(start, piece.kind, "\n".join(held), piece.section)
            start, held, size = number, [], 0
        held.append(line)
        size += len(line) + 1
    yield _Piece(start, piece.kind, "\n".join(held), piece.section)


def _paragraphs(lines: list[str]) -> Iterator[_Piece]:
    """The lines between empty lines."""
    start, held = 0, []
    for number, line in enumerate([*lines, ""], 1):
        if line.strip():
            if not held:
                start = number
            held.append(line)
        elif held:
            yield _Piece(start, "text", "\n".join(held))
            held = []


_MARKDOWN_KINDS = {
    "paragraph_open": "text",
    "blockquote_open": "text",
    "html_block": "text",
    "bullet_list_open": "list",
    "ordered_list_open": "list",
    "table_open": "table",
    "fence": "code",
    "code_block": "code",
}


def _markdown(text: str, lines: list[str]) -> Iterator[_Piece]:
    """The blocks of Markdown at the top level. The section is the headings above, joined by "/"."""
    skipped = 0
    if lines[0].strip() == "---":  # what stands between two such lines is about the file
        end = next((n for n, line in enumerate(lines[1:], 1) if line.strip() == "---"), 0)
        if end:
            yield _Piece(2, "text", "\n".join(lines[1:end]))
            skipped = end + 1
    path: list[tuple[int, str]] = []
    tokens = MarkdownIt("commonmark").enable("table").parse("\n".join(lines[skipped:]))
    for position, token in enumerate(tokens):
        if token.level or token.map is None:
            continue
        start, end = (number + skipped for number in token.map)
        if token.type == "heading_open":
            level = int(token.tag[1:])
            title = " ".join(tokens[position + 1].content.split())
            path = [some for some in path if some[0] < level] + [(level, title)]
        elif kind := _MARKDOWN_KINDS.get(token.type):
            section = " / ".join(title for _, title in path if title)
            yield _Piece(start + 1, kind, "\n".join(lines[start:end]).rstrip(), section)


# Lines that belong to what stands before them, and lines that belong to what comes after them.
_CLOSES = re.compile(r"\s*([)\]}]|end\b|else\b|elif\b|except\b|finally\b|catch\b)")
_IMPORTS = re.compile(r"\s*(import|from|use|using|#include|package)\b")
# What stands inside a function and names nothing: a branch, a loop, or a line of a comment.
_INSIDE = re.compile(
    r"\s*((if|for|while|switch|match|case|try|with|do|loop|return|when|unless|await|yield|raise"
    r"|throw|select|until|guard|defer|unsafe|default|break)\b|[^\w@$#]|.*\w\.$)"
)
_LEADS = re.compile(r"\s*(#|//|/\*|\*|--|@|\"\"\"|''')")


type _Range = tuple[int, int, str]  # first line, line after the last one, section


def _code(lines: list[str], name: str) -> Iterator[_Piece]:
    """Code by its functions and classes.

    They are found by their indentation and by empty lines, so any language with the usual layout
    works. What is larger than `PIECE` is split into the parts inside it, under its first line.
    """
    joined: list[_Range] = []
    for start, end, section in _split(lines, 0, len(lines), (), name):
        # The first line of a class goes with what is said about the class below it.
        if joined and joined[-1][2] == section and _size(lines, joined[-1][0], end) <= PIECE:
            joined[-1] = joined[-1][0], end, section
        else:
            joined.append((start, end, section))
    for start, end, section in joined:
        yield _Piece(start + 1, "code", "\n".join(lines[start:end]).rstrip(), section)


def _split(
    lines: list[str], start: int, end: int, path: tuple[str, ...], name: str
) -> list[_Range]:
    """The parts of the lines from `start` up to `end`, which stand in the definitions `path`."""
    found: list[_Range] = []
    section = " > ".join(path) or name
    for first, last in _units(lines, start, end):
        head = _head(lines, first, last)
        if head is None:
            found.append((first, last, section))
            continue
        inner = path if _INSIDE.match(lines[head]) else (*path, _title(lines[head]))
        under = " > ".join(inner) or name
        if _size(lines, first, last) > PIECE:
            body, closing = _body(lines, head, last)
            parts = _split(lines, body, closing, inner, name)
            if len(parts) > 1:
                found.append((first, body, under))
                found += parts[:-1]
                found.append((parts[-1][0], last, parts[-1][2]))  # with the closing brace
                continue
        found.append((first, last, under))
    return found


def _units(lines: list[str], start: int, end: int) -> list[tuple[int, int]]:
    """The parts of these lines, each from its first line up to the start of the next one.

    A part starts at a line with the smallest indentation that follows an empty line, or that has
    lines further to the right below it and follows the end of such lines.
    """
    filled = [n for n in range(start, end) if lines[n].strip()]
    if not filled:
        return []
    least = min(_indent(lines[n]) for n in filled)
    starts = [filled[0]]
    for before, n in zip(filled, filled[1:], strict=False):
        if _indent(lines[n]) > least or _CLOSES.match(lines[n]):
            continue
        if _LEADS.match(lines[before]) and n == before + 1:
            continue
        if n > before + 1 or _indent(lines[before]) > least or _CLOSES.match(lines[before]):
            starts.append(n)
    return list(zip(starts, [*starts[1:], filled[-1] + 1], strict=True))


def _head(lines: list[str], first: int, last: int) -> int | None:
    """The line that names a definition: the one with lines further to the right below it."""
    least = _indent(lines[first])
    head = None
    for n in range(first, last):
        if not lines[n].strip():
            continue
        if _indent(lines[n]) > least:
            return None if head is None or _IMPORTS.match(lines[head]) else head
        if not _LEADS.match(lines[n]):
            head = n
    return None


def _body(lines: list[str], head: int, last: int) -> tuple[int, int]:
    """Where the inside of the definition starts and ends.

    Its parameters can stand on lines of their own, and its last line can be a closing brace.
    """
    least = _indent(lines[head])
    outer = [n for n in range(head + 1, last) if lines[n].strip() and _indent(lines[n]) <= least]
    # "def f(" and then "):" with more below it.
    if outer and lines[outer[0]].rstrip().endswith((":", "{")) and _CLOSES.match(lines[outer[0]]):
        head = outer.pop(0)
    closing = outer[0] if outer and outer[-1] - outer[0] < 3 else last
    return head + 1, closing


def _title(line: str) -> str:
    return " ".join(line.split()).rstrip("{:( ").strip()[:120]


def _indent(line: str) -> int:
    line = line.expandtabs(4)
    return len(line) - len(line.lstrip())


def _size(lines: list[str], start: int, end: int) -> int:
    return sum(len(line) + 1 for line in lines[start:end])
