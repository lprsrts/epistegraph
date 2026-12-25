"""Finds the files of a folder that can be read."""

import os
import re
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .readers import plain

# Folders that hold what programs made or fetched. In a git repository git says what to leave out.
_MADE = frozenset(
    """
    node_modules bower_components __pycache__ venv env site-packages target build dist out vendor
    deriveddata pods coverage
    """.split()
)
# What a language model reads is sent to it, so a file that sounds like a key stays out.
_KEY = re.compile(
    r"^\.env|^id_(rsa|dsa|ecdsa|ed25519)|\.(pem|key|p12|pfx|keystore|jks|kdbx|ovpn)$",
    re.IGNORECASE,
)
_SECRET = re.compile(r"secret|credential|passw|token|api[-_ ]?key", re.IGNORECASE)
# In a program these words are about its work, in notes and settings the thing itself can stand.
_SETTINGS = frozenset("yaml yml toml ini cfg conf properties tf hcl".split())
_PRIVATE_KEY = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_LOCK = re.compile(r"(^|[-.])lock([-.]|$)|\.min\.(js|css)$", re.IGNORECASE)


@dataclass(slots=True)
class Found:
    """The files of a folder. `left_out` has those that are not read, by the reason."""

    files: list[Path] = field(default_factory=list)
    left_out: dict[str, list[Path]] = field(default_factory=lambda: defaultdict(list))


# The files that `readers/documents.py` reads, by their ending. Those with lines are read by
# `readers/plain.py`, which knows the line of each passage.
DOCUMENTS = {
    ending: kind
    for kind, endings in {
        "document": "docx dotx docm dotm doc dot rtf odt ott pages html htm xhtml mhtml mht epub "
        "eml msg nxml wiki wikitext boxnote ics ical",
        "slides": "pptx potx ppsx pptm potm ppsm ppt pot pps odp otp key",
        "sheet": "xlsx xlsm xltx xltm xls xlt ods ots numbers csv tsv",
    }.items()
    for ending in endings.split()
}
IMAGES = frozenset("jpg jpeg png tif tiff bmp webp gif".split())
_WIKI = re.compile(r"(wiki|pages-articles).*\.xml[^/]*\.(bz2|gz)$", re.IGNORECASE)
_APPLE = frozenset(("key", "pages", "numbers"))


def kind_of(file: Path) -> str | None:
    """Return the kind of a file. None: unknown.

    It is "pdf", "image", "wiki" for the export of a wiki, one of `DOCUMENTS`, or as
    `readers.plain` says. The name tells it. Only a file whose ending has several meanings is
    looked into.
    """
    ending = file.suffix.lower().removeprefix(".")
    if ending == "pdf":
        return "pdf"
    if ending in IMAGES:
        return "image"
    if _WIKI.search(file.name):
        return "wiki"
    if ending == "xml":
        start = _start(file, 4096)
        if b"<mediawiki" in start:
            return "wiki"
        return "document" if re.search(rb"<article[\s>]|<!DOCTYPE article", start) else None
    if ending in _APPLE and not _start(file, 2) == b"PK":
        return None
    return DOCUMENTS.get(ending) or plain.kind_of(file)


def _start(file: Path, size: int) -> bytes:
    try:
        with open(file, "rb") as data:
            return data.read(size)
    except OSError:
        return b""


def _is_secret(file: Path) -> bool:
    kind = kind_of(file)
    if _KEY.search(file.name) and kind != "slides":  # Keynote has the ending of a key
        return True
    program = kind == "code" and file.suffix.lower()[1:] not in _SETTINGS
    return not program and _SECRET.search(file.name) is not None


def holds_key(data: bytes) -> bool:
    """Whether the bytes of a file hold a private key."""
    return _PRIVATE_KEY.search(data) is not None


def find(folder: Path, *, without: Path | None = None) -> Found:
    """Return the files in the folder and the folders in it, sorted, that can be read.

    Links are passed over. So are hidden files and folders, and folders with what programs made. In
    a git repository that is what git ignores instead. Files of an unknown kind, those that sound
    like keys, and lock files are left out by name. `without` is a folder that is passed over too.
    """
    found = Found()
    for file in _walk(folder, without):
        if _is_secret(file):
            found.left_out["sounds like a key"].append(file)
        elif _LOCK.search(file.name):
            found.left_out["made by a program"].append(file)
        elif (kind := kind_of(file)) == "image":
            # Most are icons, photos and drawings of a program.
            found.left_out["pictures, which are read when you name them"].append(file)
        elif kind is None:
            found.left_out[file.suffix.lower() or "no ending"].append(file)
        else:
            found.files.append(file)
    return found


def _walk(folder: Path, without: Path | None) -> Iterator[Path]:
    if (folder / ".git").exists() and (listed := _in_git(folder)) is not None:
        for name in listed:
            path = folder / name
            if path.is_symlink():
                continue
            if path.is_dir():  # another repository inside this one
                yield from _walk(path, without)
            elif path.is_file() and (without is None or not path.is_relative_to(without)):
                yield path
        return
    try:
        entries = sorted(os.scandir(folder), key=lambda entry: entry.name)
    except PermissionError:
        return
    for entry in entries:
        path = Path(entry.path)
        if entry.name.startswith(".") or entry.is_symlink() or path == without:
            continue
        if entry.is_dir():
            if entry.name.lower() not in _MADE:
                yield from _walk(path, without)
        elif entry.is_file():
            yield path


def _in_git(folder: Path) -> list[str] | None:
    """The files that git knows or would add. None when git cannot say."""
    command = ["git", "-C", str(folder), "ls-files", "-z", "-co", "--exclude-standard"]
    try:
        done = subprocess.run(command, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return sorted({os.fsdecode(name).rstrip("/") for name in done.stdout.split(b"\0") if name})
