"""Where a passage stands in its file, and how to open the file there."""

import shutil
import subprocess
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from .. import system
from . import source
from .passage import Place

# `open` drops the "#page=12" of a file address. `open location` keeps it when it is sent to the
# browser itself.
_BROWSER = """
ObjC.import("AppKit");
const web = $.NSURL.URLWithString("https://example.com");
ObjC.unwrap($.NSWorkspace.sharedWorkspace.URLForApplicationToOpenURL(web).path);
"""
_OPEN = """
on run arguments
    set {browser, address} to arguments
    tell application browser to open location address
end run
"""
# Editors that open a file at a line, and how each is called.
_EDITORS = (
    ("zed", "{file}:{line}"),
    ("code", "-g", "{file}:{line}"),
    ("cursor", "-g", "{file}:{line}"),
    ("subl", "{file}:{line}"),
)
WAIT = 60.0  # seconds: the first time, macOS asks the person to allow it


@dataclass(frozen=True, slots=True)
class Position:
    """A page of a file, or a line of a file that has lines.

    `page` counts from 1, as the file does and not as it is printed. `line` is 0 for a page. `unit`
    says what the pages are, as `source.unit` does. `address` is that of an article in a wiki.
    """

    file: Path
    page: int
    line: int = 0
    unit: str = "page"
    address: str = ""

    def __str__(self) -> str:
        return f"line {self.line}" if self.line else f"{self.unit} {self.page}"

    @property
    def url(self) -> str:
        return f"{self.file.as_uri()}#page={self.page}"


def position(place: Place, sources: Path) -> Position:
    """Return the file and the page of a passage, or its line in a file with lines.

    `sources` is the folder of the sources.

    The file is the one in the card of the source and not the one in the map, because a file that
    was moved is noted only in the card.

    Raises FileNotFoundError when the source or its file is not there.
    """
    page = place.page % source.PAGES
    folder, card = source_of(place, sources)
    file = Path(card.file)
    if not card.file or not file.is_file():
        raise FileNotFoundError(
            f"the file is not at {card.file or 'a known place'} any more: "
            "run `epistegraph add` with its new place"
        )
    if card.kind == "wiki" and card.site:
        return Position(file, page, address=article(card, place))
    if card.kind not in source.LINED:
        return Position(file, page, unit=source.unit(card.kind))
    whole = source.load(folder)
    for some in source.paragraphs(whole.blocks, card.kind):
        if (some.page, some.para) == (page, place.para):
            return Position(file, page, whole.blocks[some.first].line or page)
    return Position(file, page, page)


def article(card: source.Card, place: Place) -> str:
    """Return the address of the article of a passage in a wiki."""
    title = place.section.partition(" / ")[0].replace(" ", "_")
    return card.site + quote(title, safe="/:(),")


def source_of(place: Place, sources: Path) -> tuple[Path, source.Card]:
    """Return the folder and the card of the source of a passage.

    Raises FileNotFoundError when it is not there.
    """
    id = place.page // source.PAGES
    for folder in sources.glob(f"{id:03d} *"):
        if (folder / "card.json").is_file() and (card := source.card(folder)).id == id:
            return folder, card
    raise FileNotFoundError(f"source {id} is not in {sources}")


def show(at: Position) -> bool:
    """Open the file at the page in the browser, or at the line in an editor.

    Returns whether the page or the line was passed on. When it could not be, the file is opened at
    its start. Raises RuntimeError when it cannot be opened at all.
    """
    if at.address:
        browse(at.address)
        return True
    if at.line:
        return _edit(at)
    if at.unit != "page":  # no program is known to take the number of a slide or a sheet
        system.open_file(at.file)
        return False
    try:
        if system.MAC:
            browser = _run("osascript", "-l", "JavaScript", "-e", _BROWSER)
            _run("osascript", "-e", _OPEN, browser, at.url)
            return True
        if browser := system.browser():
            quiet = subprocess.DEVNULL
            subprocess.Popen(
                [str(browser), at.url], stdin=quiet, stdout=quiet, stderr=quiet, **system.apart()
            )
            return True
    except (subprocess.SubprocessError, OSError):
        pass
    system.open_file(at.file)
    return False


def browse(address: str) -> None:
    """Open an address in the browser. Raises RuntimeError when none opens it."""
    if not webbrowser.open(address):
        raise RuntimeError(f"no browser opens {address}")


def _edit(at: Position) -> bool:
    """Open a file at a line in the first editor that is there, else at its start."""
    for program, *words in _EDITORS:
        if found := shutil.which(program):
            try:
                _run(found, *(word.format(file=at.file, line=at.line) for word in words))
                return True
            except (subprocess.SubprocessError, OSError):
                continue
    system.open_file(at.file, as_text=True)
    return False


def _run(*command: str) -> str:
    done = subprocess.run(command, check=True, capture_output=True, text=True, timeout=WAIT)
    return done.stdout.strip()
