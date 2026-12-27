"""Take files in as sources, keep the map up to date with them, and take them out again."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unicodedata import normalize

import numpy
from numpy.typing import NDArray

from .. import config, system
from ..models import jobs
from ..search import trail
from ..store import Store
from ..wording import count, one_line, why_failed
from . import copies, figures, files, libraries, reembed, source
from .readers import plain
from .source import Card

STEP = 300_000  # passages that are added to the map at least, before their vectors are made


class Shelf:
    """The sources that are there, found by their files.

    `cards` has the card of each source by its number, and `folders` the folder. The folder of a
    source is named with its number and its name: "007 Analysis". A folder without a card is a
    reading that was stopped, and `started` has its number by the file that was read.
    """

    def __init__(self, sources: Path) -> None:
        self.sources = sources
        self.folders = _numbered(sources)
        self.cards = _cards(self.folders)
        self.by_file = {_plain(card.file): number for number, card in self.cards.items()}
        self.by_sum: dict[str, int] = {}
        for number, card in self.cards.items():
            if card.sha256:
                self.by_sum.setdefault(card.sha256, number)
        self.started: dict[str, int] = {}
        for number in self.folders.keys() - self.cards.keys():
            try:
                progress = json.loads((self.folders[number] / "progress.json").read_text("utf-8"))
                self.started[_plain(progress["file"])] = number
            except (OSError, ValueError, KeyError, TypeError):
                self.started[_plain(self.folders[number].name.partition(" ")[2])] = number

    @property
    def roots(self) -> list[Path]:
        """The folders that were added."""
        return sorted({Path(card.folder) for card in self.cards.values() if card.folder})

    def within(self, root: Path) -> list[int]:
        """The sources that were found in this added folder."""
        return [n for n, card in self.cards.items() if card.folder == str(root)]

    def name(self, file: Path, root: Path | None, number: int | None = None) -> str:
        """A name for the source of this file that no other source than `number` has.

        It is the name of the file, or its way from the folder that was added. Folders above come
        in front when that is taken.
        """
        taken = {_plain(card.name) for n, card in self.cards.items() if n != number}
        parts = file.parts[len(root.parent.parts) :] if root else file.parts[-1:]
        whole = file.with_suffix("") if not root and files.kind_of(file) == "pdf" else file
        for depth in range(len(parts), len(file.parts) + 1):
            name = "/".join(whole.parts[-depth:]).lstrip("/")
            if _plain(name) not in taken:
                return name
        return str(file)

    def new_folder(self, name: str) -> tuple[int, Path]:
        """The next number, and the folder for it, which is not made yet."""
        number = max(self.folders, default=0) + 1
        short = name.replace("/", " - ")
        while len(short.encode()) > 200:
            short = short[1:]  # the end says most
        return number, self.sources / f"{number:03d} {short.strip()}"

    def drop(self, number: int) -> Path:
        """Take out a source, and return its folder, which stays where it is."""
        if old := self.cards.pop(number, None):
            self.by_file.pop(_plain(old.file), None)
            if self.by_sum.get(old.sha256) == number:
                del self.by_sum[old.sha256]
        return self.folders.pop(number)

    def put(self, number: int, folder: Path) -> None:
        """Take in a source that was read just now."""
        if number in self.folders:
            self.drop(number)
        self.folders[number] = folder
        card = self.cards[number] = source.card(folder)
        self.by_file[_plain(card.file)] = number
        if card.sha256:
            self.by_sum.setdefault(card.sha256, number)


def _numbered(sources: Path) -> dict[int, Path]:
    """The folder of every source by its number, also of those that are still being read."""
    found = {}
    for path in sorted(sources.iterdir()) if sources.is_dir() else ():
        number = path.name.partition(" ")[0]
        if re.fullmatch("[0-9]+", number) and int(number) and path.is_dir():
            found.setdefault(int(number), path)
    return dict(sorted(found.items()))


def _cards(folders: dict[int, Path]) -> dict[int, Card]:
    """The card of each source that has one."""
    return {
        number: source.card(folder)
        for number, folder in folders.items()
        if (folder / "card.json").is_file()
    }


def _plain(text: str) -> str:
    """The text in the form in which names are compared: macOS can give a name in another one."""
    return normalize("NFC", text)


def grouped(cards: Mapping[int, Card]) -> list[tuple[str, tuple[int, ...]]]:
    """The sources with their names, those of one wiki as one."""
    found: dict[tuple[str, str], list[int]] = {}
    for number, card in cards.items():
        is_wiki = card.kind == "wiki"
        key = (card.title or card.name, card.folder) if is_wiki else (card.name, str(number))
        found.setdefault(key, []).append(number)
    return [(name, tuple(numbers)) for (name, _), numbers in found.items()]


class Stock:
    """The sources with their size in the map, and with what is odd about them."""

    def __init__(self, settings: config.Settings) -> None:
        self.shelf = Shelf(settings.sources)
        self._known: dict[int, tuple[str, int]] = {}
        if settings.map.is_file():
            self._known = source.known(settings.map)

    def size(self, numbers: Sequence[int]) -> str:
        known = self._known
        return count(sum(known[n][1] for n in numbers if n in known), "passage")

    def odd(self, number: int) -> list[str]:
        card, known = self.shelf.cards[number], self._known
        found = []
        if (same := self.shelf.by_sum.get(card.sha256, number)) != number:
            found.append(f"the same file as {same}")
        if number not in known:
            found.append("not in the map yet: run `build`")
        elif known[number][0] != card.read:
            found.append("read again, the map has its old text: run `build`")
        elif card.kind in ("pdf", "image") and known[number][1] < card.pages / 10:
            found.append("almost no text, probably pictures of pages")
        if card.file and not Path(card.file).is_file():
            found.append("its file is not there any more")
        return found


def add(
    paths: Sequence[Path],
    settings: config.Settings,
    *,
    formulas: bool = False,
    again: bool = False,
    agree: Callable[[str], bool] = lambda question: False,
    run: Callable[..., Any] = subprocess.run,
    listed: Mapping[Path, Sequence[Path]] | None = None,
) -> tuple[int, int]:
    """Read files, and all files in folders, into the folder of the sources.

    Returns how many files are read, those from before too, and how many could not be read. Without
    `paths` the folders that were added before are looked through again.

    A source belongs to the file at its place. A file that is still the same is not read again, and
    one that changed is. When a file was moved, its new place is noted. A second file with the same
    content is passed over. With `again` every file is read again, and a file whose place is not
    known takes the place of the source with its name, such as a new edition. When files of a folder
    are gone, `agree` is asked whether to remove their sources. `listed` has the files of a folder
    that were chosen already, on the computer that sent them.

    A PDF file or a picture is read by the Python program `settings.reader`, which runs the reader
    program `readers/with_docling.py`. `run` runs a command, as `subprocess.run` does. A reading
    that was stopped goes on in a later call. The new text of a source takes the place of the old
    one when it is complete. Office files, web pages and the like are read by the same Python with
    `readers/documents.py`.

    The export of a wiki becomes several sources, each with the articles that fit into one. A
    stopped reading goes on after the last of them that is complete.

    A file that cannot be read gets a line on stderr. Errors of `run` and of `source.card` pass
    through.
    """
    shelf = Shelf(settings.sources)
    reading = _Reading(settings, shelf, formulas, again, run)
    if not paths:
        paths = shelf.roots
        if not paths:
            raise ValueError("no folder was added yet: name a file or a folder")
    for path in paths:
        path = Path(os.path.abspath(path))
        if path.is_dir():
            _add_folder(path, reading, agree, (listed or {}).get(path))
        elif path.is_file():
            what = reading.file(path, None)
            if what:
                print(one_line(f"{path}: {what}"), flush=True)
        else:
            reading.missed(path, "not there")
    reading.close()
    return reading.done, reading.failed


def _add_folder(
    root: Path,
    reading: "_Reading",
    agree: Callable[[str], bool],
    listed: Sequence[Path] | None = None,
) -> None:
    """Read what is new or changed in the folder, and say in a few lines what was found."""
    if listed is None:
        found = files.find(root, without=reading.settings.home)
    else:
        found = files.Found(list(listed))
    if listed is None:  # else the computer that sent them has said it
        pdfs = sum(files.kind_of(file) == "pdf" for file in found.files)
        say = f"{root}: {count(len(found.files), 'file')} to look at"
        print(one_line(say + (f", {pdfs} of them PDF" if pdfs else "")), flush=True)
    counts: dict[str, int] = {}
    for file in found.files:
        if what := reading.file(file, root):
            counts[what] = counts.get(what, 0) + 1
    for what, number in counts.items():
        print(f"  {number:,} {what}")
    if found.left_out:
        print(one_line(f"  left out: {left_out(found)}"))
    shelf = reading.shelf
    gone = [n for n in shelf.within(root) if not Path(shelf.cards[n].file).is_file()]
    if gone:
        names = ", ".join(shelf.cards[n].name for n in gone[:5]) + (", …" if gone[5:] else "")
        text = f"{count(len(gone), 'file')} of {root} {'is' if len(gone) == 1 else 'are'} gone"
        if agree(f"{text}: {names}. Remove them from the sources?"):
            take_out(gone, shelf, reading.settings)
            print(f"  {len(gone):,} removed")


def left_out(found: files.Found) -> str:
    """How many files of a folder were left out, for the most common reasons."""
    reasons = sorted(found.left_out.items(), key=lambda item: -len(item[1]))
    said = ", ".join(f"{len(some):,} {reason}" for reason, some in reasons[:8])
    more = sum(len(some) for _, some in reasons[8:])
    return said + (f", {more:,} others" if more else "")


class _Reading:
    """One call of `add`: it reads files and counts them."""

    def __init__(
        self,
        settings: config.Settings,
        shelf: Shelf,
        formulas: bool,
        again: bool,
        run: Callable[..., Any],
    ) -> None:
        self.settings = settings
        self.shelf = shelf
        self.formulas = formulas
        self.again = again
        self.run = run
        self.done = 0
        self.failed = 0
        self.program: subprocess.Popen[str] | None = None

    def close(self) -> None:
        """End the program that reads documents."""
        if self.program:
            self.program.communicate()
            self.program = None

    def missed(self, file: Path, why: str) -> None:
        print(one_line(f"{file}: {why}"), file=sys.stderr)
        self.failed += 1

    def file(self, file: Path, root: Path | None) -> str:
        """Read a file when that is needed. Returns what was done, "" when it was not read."""
        shelf = self.shelf
        try:
            sha256 = source.checksum(file)
        except OSError as error:
            self.missed(file, why_failed(error))
            return ""
        if files.kind_of(file) == "wiki":
            return self._wiki(file, sha256)
        number = shelf.by_file.get(_plain(str(file)))
        if number is None and (same := shelf.by_sum.get(sha256)) and not self.again:
            if Path(shelf.cards[same].file).is_file():
                copies.Copies(self.settings.copies).drop(file)
                self.done += 1
                return "left out, the same as another file"
            name = shelf.name(file, root, same)
            folder = str(root or "")
            changes = {"file": str(file), "name": name, "folder": folder}
            if name != shelf.cards[same].name:  # so that the map takes the new name
                changes["read"] = datetime.now(UTC).isoformat()
            source.note(shelf.folders[same], **changes)
            shelf.put(same, shelf.folders[same])
            self.done += 1
            return "read already, now at another place"
        if number is None and self.again and not root:
            name = _plain(file.stem if files.kind_of(file) == "pdf" else file.name)
            named = [n for n, card in shelf.cards.items() if _plain(card.name) == name]
            number = named[0] if named else None
        if number is not None and not self.again and shelf.cards[number].sha256 == sha256:
            if root and shelf.cards[number].folder != str(root):
                source.note(shelf.folders[number], folder=str(root))
                shelf.put(number, shelf.folders[number])
            self.done += 1
            return "read already"
        name = shelf.name(file, root, number)
        if files.kind_of(file) in ("pdf", "image"):
            if not self._pdf(file, root, number, name):
                return ""
        else:
            try:
                self._other_file(file, root, number, name, sha256)
            except (OSError, ValueError) as error:
                if root:  # a folder can hold anything, so this is no failure
                    return f"left out: {why_failed(error)}"
                self.missed(file, why_failed(error))
                return ""
        self.done += 1
        return "new" if number is None else "read again"

    def _other_file(
        self, file: Path, root: Path | None, number: int | None, name: str, sha256: str
    ) -> None:
        """Read a file that is not a PDF file or a picture.

        Raises ValueError when it is not what its name says, is empty or holds a private key.
        """
        kind = files.kind_of(file) or "text"
        if kind in source.LINED:
            data = file.read_bytes()
            if files.holds_key(data):
                raise ValueError("holds a private key")
            sha256 = hashlib.sha256(data).hexdigest()
            text = plain.text_of(data)
            blocks = plain.blocks(kind, text, file.name)
            pages, reader = text.rstrip("\n").count("\n") + 1, "epistegraph"
        else:
            blocks, pages = self._document(file, kind)
            reader = "docling"
        if not blocks and number is None:
            raise ValueError("empty")
        shelf = self.shelf
        folder = shelf.folders.get(number) if number is not None else None
        new = folder is None
        if folder is None or number is None:
            number, folder = shelf.new_folder(name)
        card = Card(
            id=number,
            name=name,
            file=str(file),
            kind=kind,
            pages=pages,
            sha256=sha256,
            reader=reader,
            read=datetime.now(UTC).isoformat(),
            folder=str(root or ""),
        )
        # A new folder gets its name when it is complete, so a stop leaves no half source.
        into = self.settings.again / folder.name if new else folder
        into.mkdir(parents=True, exist_ok=True)
        source.write(into, source.Source(card, blocks))
        if new:
            shelf.sources.mkdir(parents=True, exist_ok=True)
            into.rename(folder)
        shelf.put(number, folder)

    def _command(self, *args: str) -> list[str]:
        """The command that runs the reader of documents. Raises ValueError without Docling."""
        if not self.settings.reader.is_file():
            raise ValueError("Docling is not installed: `epistegraph models install pdf`")
        program = Path(__file__).resolve().parent / "readers" / "documents.py"
        return [str(self.settings.reader), "-I", str(program), *args]

    def _document(self, file: Path, kind: str) -> tuple[tuple[source.Block, ...], int]:
        """The blocks and the number of pages of a document. Raises ValueError with a reason."""
        if self.program is None:
            self.program = subprocess.Popen(
                self._command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
        asked = json.dumps({"file": str(file), "kind": kind})
        try:
            print(asked, file=self.program.stdin, flush=True)
            answer = self.program.stdout.readline()
        except OSError:
            answer = ""
        if not answer:  # the file has brought the program down, and the next one gets a new one
            self.program.kill()
            self.program.wait()
            self.program = None
            raise ValueError("Docling broke off")
        found = json.loads(answer)
        if "error" in found:
            raise ValueError(found["error"])
        return tuple(source.Block(**block) for block in found["blocks"]), found["pages"]

    def _wiki(self, file: Path, sha256: str) -> str:
        """Read the export of a wiki into sources, and say what was done."""
        shelf, root = self.shelf, str(file)
        there = {}  # the sources of this export by their place in it
        for number, card in shelf.cards.items():
            sum, _, part = card.sha256.rpartition("-")
            if card.kind == "wiki" and (sum == sha256 or _plain(card.folder) == _plain(root)):
                there[int(part)] = number
        about = [
            json.loads((shelf.folders[n] / "card.json").read_text("utf-8"))
            for n in (there[part] for part in sorted(there))
        ]
        ready = skip = 0
        for card in about:
            if self.again or card["sha256"] != f"{sha256}-{ready + 1}":
                break
            ready, skip = ready + 1, skip + card["articles"]
            if card["file"] != root:
                source.note(shelf.folders[card["id"]], file=root, folder=root)
                shelf.put(card["id"], shelf.folders[card["id"]])
        if ready and about[ready - 1].get("last"):
            self.done += 1
            return "read already"
        into = self.settings.again / f"wiki {sha256[:12]}"
        into.mkdir(parents=True, exist_ok=True)
        try:
            command = self._command("--wiki", str(file), str(into), "--skip", str(skip))
        except ValueError as error:
            self.missed(file, str(error))
            return ""
        pipe = subprocess.PIPE
        part, failed = ready, ""
        with subprocess.Popen(command, stdin=pipe, stdout=pipe, text=True, encoding="utf-8") as run:
            for line in run.stdout:
                found = json.loads(line)
                if failed := found.get("error", ""):
                    break
                if "source" not in found:
                    print(f"  {found['articles']:,} articles", flush=True)
                    continue
                part += 1
                self._wiki_part(file, f"{sha256}-{part}", there.get(part), part, found, into)
                print("next", file=run.stdin, flush=True)
        if failed or run.returncode or not part:
            self.missed(file, failed or "the reading broke off, the same command goes on with it")
            return ""
        shutil.rmtree(into)
        last = next(n for n, c in shelf.cards.items() if c.sha256 == f"{sha256}-{part}")
        source.note(shelf.folders[last], last="yes")
        if gone := [number for some, number in there.items() if some > part]:
            take_out(gone, shelf, self.settings)
        self.done += 1
        return "read again" if there and not ready else "new"

    def _wiki_part(
        self, file: Path, sha256: str, number: int | None, part: int, found: dict, into: Path
    ) -> None:
        """Make a source of the articles that the reader has written into the folder `into`."""
        shelf = self.shelf
        name = f"{found['wiki']} {part}"
        taken = {_plain(card.name) for n, card in shelf.cards.items() if n != number}
        if _plain(name) in taken:
            name = f"{file.name} {part}"
        if number is None:
            number, folder = shelf.new_folder(name)
        else:
            folder = shelf.folders[number]
        card = Card(
            id=number,
            name=name,
            title=found["wiki"],
            file=str(file),
            kind="wiki",
            pages=found["pages"],
            sha256=sha256,
            reader="docling",
            read=datetime.now(UTC).isoformat(),
            folder=str(file),
            site=found["site"],
        )
        new = into / "source"
        new.mkdir(exist_ok=True)
        source.write(new, source.Source(card, ()))
        source.note(new, articles=found["source"])
        os.replace(into / "blocks.jsonl", new / "blocks.jsonl")
        shelf.sources.mkdir(parents=True, exist_ok=True)
        if folder.is_dir():
            _take_over(new, folder)
        else:
            new.rename(folder)
        shelf.put(number, folder)

    def _pdf(self, file: Path, root: Path | None, number: int | None, name: str) -> bool:
        """Let the reader program read a PDF file."""
        settings, shelf = self.settings, self.shelf
        if not settings.reader.is_file():
            self.missed(
                file,
                f"the reader {settings.reader} is not there: set EPISTEGRAPH_READER to the Python "
                "program of the environment that has Docling",
            )
            return False
        there = number is not None
        if number is None:
            number = shelf.started.get(_plain(str(file))) or shelf.started.get(_plain(name))
        if number is None:
            number, folder = shelf.new_folder(name)
        else:
            folder = shelf.folders[number]
        into = settings.again / folder.name if there else folder
        into.mkdir(parents=True, exist_ok=True)
        shelf.folders[number] = folder
        program = Path(__file__).resolve().parent / "readers" / "with_docling.py"
        command = [str(settings.reader), "-I", str(program), str(file), str(into)]
        command += ["--id", str(number), "--models", str(settings.models)]
        if self.formulas:
            command.append("--formulas")
        hidden = {"CUDA_VISIBLE_DEVICES": ""} if system.graphics_are_full() else {}
        if self.run(command, check=False, env=os.environ | hidden).returncode != 0:
            self.failed += 1  # the program said why
            return False
        source.note(into, name=name, folder=str(root or ""))
        if there:
            _take_over(into, folder)
        shelf.put(number, folder)
        return True


def _take_over(new: Path, folder: Path) -> None:
    """Put a source that was read again in the place of the old one. The folder `new` goes away.

    The card goes last. After a stop before it the next `add` does the rest: the text is there
    already, and the reader program does not read a folder with a card.
    """
    for name in ("pages.pdf", "blocks.jsonl", "card.json"):
        if (new / name).exists():
            os.replace(new / name, folder / name)
    shutil.rmtree(new)


def build(
    settings: config.Settings,
    *,
    again: bool = False,
    embed: Callable[[list[str]], NDArray[numpy.float32]] | None = None,
    say: Callable[[str], None] = print,
) -> int:
    """Make the map from the sources, with a vector for every passage.

    Returns how many passages were embedded in this call. When a map is there already, the sources
    that it does not have are added, and those that were read again get their new text.
    The vectors go on where a stopped call ended. A large number of sources is added in steps, so
    that those of the first steps can be searched while the others wait for their vectors. With
    `again` the sources that were split into passages by the rules of an earlier version are split
    anew. No file is read for that.

    `embed` turns a list of texts into one row for each text. Without it the embeddings server of
    the settings is asked, through ssh when they name a host for it. `say` gets each line for the
    person, without a line break in it.

    Raises ValueError when there is no map and no source. Errors of `source.card`, `source.load`,
    `source.build`, `source.extend`, `source.vectors` and `embed.reach` pass through.
    """

    def tell(text: str) -> None:
        say(one_line(text))

    folders = _source_folders(settings.sources, tell)
    if settings.map.exists():
        later = _extend(settings, folders, again, tell)
    elif not folders:
        raise ValueError(f"no source in {settings.sources}")
    else:
        first, *others = folders
        built = source.build([source.load(first)], settings.map)
        more, later = _extend_by(others, settings.map)
        sources, passages = built.sources + more.sources, built.passages + more.passages
        tell(f"{count(sources, 'source')}, {count(passages, 'passage')}")

    said = 0

    def report(done: int, total: int) -> None:
        nonlocal said
        if done - said >= 5000 or done == total:
            tell(f"{done} of {total}")
            said = done

    with jobs.reach(settings, jobs.SEARCH) as server:
        ask_server = reembed.embedder(server)
        embedded = 0
        while True:
            embedded += source.vectors(
                settings.map, embed or ask_server, model=settings.embed_model, report=report
            )
            if not later:
                break
            tell(f"these can be searched now, {count(len(later), 'source')} to go")
            more, later = _extend_by(later, settings.map)
            tell(f"new: {count(more.sources, 'source')}, {count(more.passages, 'passage')}")
            said = 0
        tell(f"passages embedded: {embedded}")
        if embed is None:
            _update_figures(settings, folders, ask_server, tell)
    return embedded


def _update_figures(
    settings: config.Settings,
    folders: Sequence[Path],
    embed: Callable[[list[str]], NDArray[numpy.float32]],
    tell: Callable[[str], None],
) -> None:
    """Bring the figures up to date, those without a caption only when their model is there."""
    with jobs.reach(settings, jobs.FIGURES) as server:

        def look(prompt: str, picture: str) -> str:
            try:
                some = server()
            except (RuntimeError, OSError) as error:
                raise figures.NoAnswer(str(error)) from error
            return figures.look(prompt, picture, some)

        left = figures.update(settings.figures, folders, embed, look, settings.reader, tell)
    if left:
        tell(
            f"{count(left, 'figure')} without a caption can be found later: `epistegraph models "
            "start figures`, then `epistegraph build`"
        )


def _extend(
    settings: config.Settings,
    folders: Iterable[Path],
    split: bool,
    tell: Callable[[str], None],
) -> list[Path]:
    """Bring the map up to date with the sources in these folders. `tell` gets what was done.

    Returns the folders of the new sources that are left for the next step.
    """
    path = settings.map
    known = source.known(path)
    before = source.split_before(path)
    new, again, same = [], [], []
    for folder in folders:
        card = source.card(folder)
        if card.id not in known:
            new.append(folder)
        elif card.read != known[card.id][0]:
            again.append(folder)
        elif card.id in before:
            same.append(folder)
    if again:
        _update(settings, again, tell)
    if same and split:
        tell(f"splitting {count(len(same), 'source')} into passages again")
        _split_again(settings, same, tell)
    elif same:
        tell(
            f"{count(len(same), 'source')} split into passages by an earlier version: "
            "`epistegraph build --again` does it anew"
        )
    added, later = _extend_by(new, path)
    if added.sources:
        tell(f"new: {count(added.sources, 'source')}, {count(added.passages, 'passage')}")
    elif not again and not (same and split):
        tell("nothing new")
    return later


def _extend_by(folders: Sequence[Path], path: Path) -> tuple[source.Built, list[Path]]:
    """Add sources to the map, up to a number of passages. Returns the folders that are left too.

    A step has as many passages as the map before it, so the vectors, which are written anew at the
    end of each, are written about twice in all.
    """
    most = max(STEP, sum(passages for _, passages in source.known(path).values()))
    sources = pages = passages = at = 0
    while at < len(folders) and passages < most:
        some, size = [], 0
        # A few at a time, as a wiki does not fit into the memory.
        while at < len(folders) and len(some) < 8 and size < 30_000_000:
            some.append(folders[at])
            size += (folders[at] / "blocks.jsonl").stat().st_size
            at += 1
        added = source.extend([source.load(folder) for folder in some], path)
        sources += added.sources
        pages += added.pages
        passages += added.passages
    return source.Built(sources, pages, passages), list(folders[at:])


def _update(
    settings: config.Settings,
    folders: Sequence[Path],
    tell: Callable[[str], None],
) -> None:
    """Put the new texts of sources into the map."""
    new = [source.load(folder) for folder in folders]
    names = ", ".join(some.card.name for some in new[:5]) + (", …" if new[5:] else "")
    built = source.replace(new, settings.map)
    tell(f"new text: {names}: {count(built.passages, 'passage')}")


def _split_again(
    settings: config.Settings,
    folders: Sequence[Path],
    tell: Callable[[str], None],
) -> None:
    """Split sources by the rules as they are now, without reading their files.

    The kept searches get the new texts and places of their passages. It is one source at a time,
    as a wiki does not fit into the memory, and so that nothing is left over after a stop.
    """
    changed = 0
    for folder in folders:
        some = source.load(folder)
        old = source.wordings(settings.map, some.card.id)
        source.replace([some], settings.map, drop=False)
        new = source.wordings(settings.map, some.card.id)
        with Store(settings.state, settings.map.stem) as store:
            trail.follow(store, old, new)
        changed += sum(old.get(id) != text for id, text in new.items())
    tell(f"new or changed: {count(changed, 'passage')}")


def _source_folders(folder: Path, tell: Callable[[str], None]) -> list[Path]:
    """The folder of every source with a card. `tell` gets a line for each folder without one."""
    entries = folder.iterdir() if folder.is_dir() else ()
    ready = []
    for path in sorted((p for p in entries if p.is_dir()), key=lambda p: p.name):
        if (path / "card.json").is_file():
            ready.append(path)
        else:
            tell(f"left out, still being read: {path.name}")
    return ready


def take_out(numbers: Sequence[int], shelf: Shelf, settings: config.Settings) -> None:
    """Remove sources, and the copies of files that another computer has sent for them.

    The folders go last, so after a stop the same call does the rest.
    """
    if settings.map.is_file():
        with Store(settings.state, settings.map.stem) as store:
            libraries.leave_out(store, numbers)
        source.remove(numbers, settings.map)
    figures.drop(settings.figures, numbers)
    kept = copies.Copies(settings.copies)
    roots = {card.folder for number in numbers if (card := shelf.cards.get(number))}
    for number in numbers:
        card = shelf.cards.get(number)
        folder = shelf.drop(number)
        # The parts of a wiki share their file.
        if card and not any(some.file == card.file for some in shelf.cards.values()):
            kept.drop(card.file)
        if (settings.again / folder.name).is_dir():
            shutil.rmtree(settings.again / folder.name)
        shutil.rmtree(folder)
    for root in map(Path, roots - {""}):
        if not shelf.within(root):  # what is left there could not be read
            kept.drop_folder(root)
