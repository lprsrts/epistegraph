"""Get a large file whose size and content are known beforehand."""

import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_PIECE = 1 << 20  # bytes that are read at a time


@dataclass(frozen=True, slots=True)
class File:
    """A file to get, with its size in bytes and its SHA-256."""

    url: str
    size: int
    sha: str

    @property
    def name(self) -> str:
        return self.url.rpartition("/")[2]


def get(file: File, path: Path, say: Callable[[str], None]) -> None:
    """Get a file, unless it is there. A stopped download goes on where it was.

    Raises RuntimeError when there is no room, or when it is not the file that is expected.
    """
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > file.size:
        part.unlink()
        have = 0
    if shutil.disk_usage(path.parent).free < file.size - have + (1 << 30):
        raise RuntimeError(f"there is not enough room for {file.name}, {size(file.size)}")
    if have < file.size:
        _fetch(file, part, have, say)
    with part.open("rb") as done:
        found = hashlib.file_digest(done, "sha256").hexdigest()
    if found != file.sha:
        part.unlink()
        raise RuntimeError(f"{file.name} arrived with another content, so it was removed")
    part.replace(path)
    say(f"{file.name} is on this computer")


def _fetch(file: File, part: Path, have: int, say: Callable[[str], None]) -> None:
    request = urllib.request.Request(file.url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        if have and response.status != 206:  # the whole file is sent anew
            have = 0
        told = have * 20 // file.size
        say(f"{file.name}: {size(have)} of {size(file.size)}")
        with part.open("ab" if have else "wb") as out:
            while piece := response.read(_PIECE):
                out.write(piece)
                have += len(piece)
                if have * 20 // file.size > told:
                    told = have * 20 // file.size
                    say(f"{file.name}: {size(have)} of {size(file.size)}")
    if have != file.size:
        raise RuntimeError(f"{file.name} did not arrive whole. The same command goes on with it")


def size(count: int) -> str:
    return f"{count / 1e9:.1f} GB" if count >= 1e9 else f"{count / 1e6:.0f} MB"
