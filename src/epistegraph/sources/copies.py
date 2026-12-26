"""The files that other computers have sent to this one, to be read and kept here.

Each computer has a folder in `Settings.copies`, and in it every file stands at the place that it
has there: /Users/ada/books/a.pdf is `files/COMPUTER/Users/ada/books/a.pdf`. So a source keeps its
name and its folder, and a file that changed is known by its place.
"""

import json
import os
import platform
import re
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from .. import config, system


@dataclass(frozen=True, slots=True)
class Computer:
    """A computer that sends files. `id` stays when its name changes."""

    id: str
    name: str
    windows: bool


def this(settings: config.Settings) -> Computer:
    """This computer. It gets its id the first time."""
    file = settings.home / "computer"
    name = platform.node().partition(".")[0] or "computer"
    try:
        id = file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        short = re.sub("[^a-z0-9]+", "-", name.lower()).strip("-")[:30]
        id = f"{short or 'computer'}-{secrets.token_hex(4)}"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(id + "\n", encoding="utf-8")
    return Computer(id, name, system.WINDOWS)


class Copies:
    """The files of all computers, in this folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._known: dict[str, Computer] = {}

    def meet(self, computer: Computer) -> Path:
        """Make the folder of a computer, and return it. Raises ValueError for an odd id."""
        if not re.fullmatch("[a-z0-9][a-z0-9-]*", computer.id):
            raise ValueError(f"{computer.id!r} cannot be the id of a computer")
        about = self.folder / f"{computer.id}.json"
        self.folder.mkdir(parents=True, exist_ok=True)
        about.write_text(json.dumps({"name": computer.name, "windows": computer.windows}), "utf-8")
        self._known[computer.id] = computer
        return self.folder / computer.id

    def of(self, computer: Computer, path: str) -> Path:
        """Where the copy of a file or a folder of a computer stands. Raises ValueError."""
        pure = PureWindowsPath(path) if computer.windows else PurePosixPath(path)
        parts = list(pure.parts[1:])
        if computer.windows and pure.drive:
            parts.insert(0, re.sub(r"[\\/:]+", " ", pure.drive).strip())
        if not pure.is_absolute() or ".." in parts or "\0" in path:
            raise ValueError(f"{path!r} is not a whole path")
        return self.folder.joinpath(computer.id, *parts)

    def origin(self, copy: str | Path) -> tuple[Computer, str] | None:
        """The computer and the path that a copy has there. None when it is no copy."""
        path = Path(copy)
        if not path.is_relative_to(self.folder):
            return None
        id, *parts = path.relative_to(self.folder).parts or ("",)
        if not parts or not (computer := self._computer(id)):
            return None
        if not computer.windows:
            return computer, "/" + "/".join(parts)
        drive = parts[0] + ":" if len(parts[0]) == 1 else "\\\\" + parts[0].replace(" ", "\\")
        return computer, "\\".join([drive, *parts[1:]]) + ("" if parts[1:] else "\\")

    def as_there(self, text: str) -> str:
        """The text with the paths of copies as they are on their own computers."""

        def there(found: re.Match[str]) -> str:
            computer = self._computer(found[1])
            if computer and computer.windows:
                return re.sub("^(.)/", r"\1:/", found[2])
            return f"/{found[2]}" if computer else found[0]

        return re.sub(re.escape(f"{self.folder.as_posix()}/") + r"([a-z0-9-]+)/(.*)", there, text)

    def _computer(self, id: str) -> Computer | None:
        if id not in self._known:
            try:
                about = json.loads((self.folder / f"{id}.json").read_text("utf-8"))
                self._known[id] = Computer(id, about["name"], about["windows"])
            except (OSError, ValueError, KeyError):
                return None
        return self._known[id]

    def move(self, old: Path, new: Path) -> None:
        """Give a copy the place that its file has now."""
        new.parent.mkdir(parents=True, exist_ok=True)
        os.replace(old, new)
        self._tidy(old.parent)

    def drop(self, copy: str | Path) -> None:
        """Remove a copy. What is no copy stays."""
        path = Path(copy)
        if self.origin(path):
            path.unlink(missing_ok=True)
            self._tidy(path.parent)

    def drop_folder(self, copy: Path) -> None:
        """Remove the copy of a folder with all that is in it. What is no copy stays."""
        if self.origin(copy) and copy.is_dir():
            shutil.rmtree(copy)
            self._tidy(copy.parent)

    def _tidy(self, folder: Path) -> None:
        """Remove the folders that became empty."""
        while folder != self.folder and folder.is_relative_to(self.folder):
            try:
                folder.rmdir()
            except OSError:
                return
            folder = folder.parent
