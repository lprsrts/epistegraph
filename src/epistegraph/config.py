"""Settings, read from environment variables and from the settings file."""

import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from . import system

HOME = "~/.local/share/epistegraph"
# The settings by their names in the file. The variable of `home` is EPISTEGRAPH_HOME, and so on.
NAMES = (
    "home",
    "embed_url",
    "embed_ssh",
    "embed_model",
    "rerank_url",
    "vision_url",
    "read_model",
    "most_calls",
    "reader",
    "library_on",
    "add_to",
    "embed_on",
    "embed_file",
    "rerank_on",
    "rerank_file",
    "rerank_model",
    "vision_on",
    "vision_file",
    "vision_model",
    "theme",
    "theme_dark",
    "theme_light",
)
HERE, DIRECT = "here", "direct"  # places of a model that are not the name of a host
NO_LIMIT = "endless"  # for `most_calls`
THERE = "there"  # the computer of `library_on`, as the place for new sources

_EMBED_URL = "http://127.0.0.1:8090/v1/embeddings"
_EMBED_MODEL = "qwen3-embedding-4k"
_RERANK_URL = "http://127.0.0.1:8091/v1/rerank"
_VISION_URL = "http://127.0.0.1:8092/v1/chat/completions"
_DEFAULTS = {
    "embed_url": _EMBED_URL,
    "embed_model": _EMBED_MODEL,
    "rerank_url": _RERANK_URL,
    "vision_url": _VISION_URL,
    "rerank_model": "qwen3-reranker-0.6b",
    "vision_model": "qwen3-vl-4b",
    "theme": "auto",
    "theme_dark": "terminal",
    "theme_light": "terminal",
    "add_to": HERE,
}


@dataclass(frozen=True, slots=True)
class Settings:
    """Where the data is, and which models are used.

    `home`: the folder with all data. `auth`: the file with the kept keys and sign-ins. `settings`:
    the settings file, which may not be there. `embed_url`, `embed_model`: the embeddings server and
    its model. `rerank_url`: the reranking server. `vision_url`: the server with the model that
    looks at figures. `embed_ssh`: the host through which ssh reaches both servers, or None when
    they are asked directly. `read_model`: the model that reads the passages, named as Pydantic AI
    names it, "provider:model", or None when none is set. `most_calls`: with it a search follows the
    phrases by itself, and asks that often at the most. It can be infinite, and None is one
    step. `reader`: the Python of the environment with Docling. `embed_on`, `rerank_on`,
    `vision_on`: where these models run, HERE, DIRECT or the name of a host for ssh, and None
    for what `embed_ssh` says. `embed_file`, `rerank_file`, `vision_file`: which model runs when
    that is HERE, by its name or as the path of a GGUF file. `library_on`: the host, reached
    with ssh, that holds a further library, or None. `add_to`: where new sources are read and
    kept, HERE or THERE, which is that host. `rerank_model`, `vision_model`: the names that
    these servers get. `theme`: the look of the screen, by its name in `screen/looks.py`, or
    "auto" for `theme_dark` in a dark terminal and `theme_light` in a light one.
    """

    home: Path
    auth: Path
    settings: Path
    embed_url: str
    embed_ssh: str | None
    embed_model: str
    rerank_url: str
    vision_url: str
    read_model: str | None
    reader: Path
    most_calls: float | None = None
    library_on: str | None = None
    add_to: str = _DEFAULTS["add_to"]
    embed_on: str | None = None
    embed_file: str | None = None
    rerank_on: str | None = None
    rerank_file: str | None = None
    rerank_model: str = _DEFAULTS["rerank_model"]
    vision_on: str | None = None
    vision_file: str | None = None
    vision_model: str = _DEFAULTS["vision_model"]
    theme: str = _DEFAULTS["theme"]
    theme_dark: str = _DEFAULTS["theme_dark"]
    theme_light: str = _DEFAULTS["theme_light"]

    @property
    def sources(self) -> Path:
        """The folder with one folder for each source."""
        return self.home / "sources"

    @property
    def again(self) -> Path:
        """The folder for sources that are being read again. The old ones stay until the end."""
        return self.home / "again"

    @property
    def copies(self) -> Path:
        """The folder with the files that other computers have sent to this one."""
        return self.home / "files"

    @property
    def fetched(self) -> Path:
        """The folder with files of the other computer that were opened here."""
        return self.home / "fetched"

    @property
    def busy(self) -> Path:
        """The file that is locked while the sources are changed."""
        return self.home / "busy"

    @property
    def map(self) -> Path:
        """The map file. The vector files stand next to it."""
        return self.home / "map.sqlite"

    @property
    def has_library(self) -> bool:
        """Whether there is something to search in, here or on another computer."""
        return self.map.is_file() or self.library_on is not None

    @property
    def figures(self) -> Path:
        """The file with the figures."""
        return self.home / "figures.sqlite"

    @property
    def state(self) -> Path:
        """The store file."""
        return self.home / "state.sqlite"

    @property
    def llama(self) -> Path:
        """The folder with llama.cpp, when Epistegraph installed it."""
        return self.home / "llama"

    @property
    def models_here(self) -> Path:
        """The folder with the models that run on this computer."""
        return self.home / "models"

    @property
    def models(self) -> Path:
        """The folder with Docling's model files."""
        return self.home / "docling" / "models"


def read(environ: Mapping[str, str] = os.environ) -> Settings:
    """Return the settings in `environ` and in the settings file.

    The value of a setting is its environment variable, such as EPISTEGRAPH_HOME for `home`. When
    that is missing or empty, it is the value in the settings file, and without one the default.
    `embed_ssh`, `library_on`, `read_model` and `most_calls` have no default. `~` is expanded in the
    paths.
    The settings file and the file with the kept keys and sign-ins are `epistegraph/settings.json`
    and `epistegraph/auth.json` under XDG_CONFIG_HOME, by default under `~/.config`.

    Raises ValueError when the settings file is not a JSON object, has an unknown key or a value of
    a wrong kind, and when `embed_ssh` cannot be
    the name of a host.
    """
    file = file_of(environ)
    found = _found(environ)
    values = {name: value for name, (value, _) in found.items()}

    def label(name: str) -> str:
        variable = variable_of(name)
        return variable if found[name][1] == variable else f"{name} in {file}"

    home = Path(values.get("home", HOME)).expanduser()
    reader = values.get("reader") or system.python_of(home / "docling" / "venv")
    return Settings(
        home=home,
        auth=file.with_name("auth.json"),
        settings=file,
        embed_url=values.get("embed_url", _EMBED_URL),
        embed_ssh=_host(values["embed_ssh"], label("embed_ssh")) if "embed_ssh" in values else None,
        embed_model=values.get("embed_model", _EMBED_MODEL),
        rerank_url=values.get("rerank_url", _RERANK_URL),
        vision_url=values.get("vision_url", _VISION_URL),
        read_model=values.get("read_model"),
        most_calls=_number(values["most_calls"], label("most_calls"))
        if "most_calls" in values
        else None,
        reader=Path(reader).expanduser(),
        embed_file=values.get("embed_file"),
        rerank_file=values.get("rerank_file"),
        rerank_model=values.get("rerank_model", _DEFAULTS["rerank_model"]),
        vision_file=values.get("vision_file"),
        vision_model=values.get("vision_model", _DEFAULTS["vision_model"]),
        theme=values.get("theme", _DEFAULTS["theme"]),
        theme_dark=values.get("theme_dark", _DEFAULTS["theme_dark"]),
        theme_light=values.get("theme_light", _DEFAULTS["theme_light"]),
        add_to=values.get("add_to", HERE),
        **{
            name: _host(values[name], label(name))
            for name in ("library_on", "embed_on", "rerank_on", "vision_on")
            if name in values
        },
    )


def origins(environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Say for each setting where its value comes from.

    That is the name of its environment variable, "settings file" or "default". A setting that has
    no value and no default gets "default" too.

    Raises ValueError when the settings file cannot be used, as `read` does.
    """
    found = _found(environ)
    return {name: found[name][1] if name in found else "default" for name in NAMES}


def read_with(name: str, value: str | None, environ: Mapping[str, str] = os.environ) -> Settings:
    """Return the settings as they would be with this value, or without one for None."""
    return read({**environ, variable_of(name): value or _DEFAULTS.get(name, "")})


def check(name: str, value: str) -> None:
    """Raise ValueError when the value cannot be used for this setting."""
    _checked(name, value)


def keep(name: str, value: str, environ: Mapping[str, str] = os.environ) -> str:
    """Keep the setting `name` in the settings file, and return the value as it is kept there.

    A relative path is kept as the absolute path that it names now. A path that starts with `~`
    stays as it is. The other settings in the file stay.

    Raises ValueError when the value cannot be used for this setting, and when the settings file
    cannot be used, as `read` does. Then nothing is written.
    """
    value = _checked(name, value)
    file = file_of(environ)
    _write(file, {**_kept(file), name: value})
    return value


def keep_all(changes: Mapping[str, str | None], environ: Mapping[str, str] = os.environ) -> None:
    """Keep several settings at once, and remove those with None. Raises as `keep` does."""
    file = file_of(environ)
    kept = _kept(file)
    new = {name: _checked(name, value) for name, value in changes.items() if value is not None}
    _write(file, {k: v for k, v in (kept | new).items() if k in new or k not in changes})


def drop(name: str, environ: Mapping[str, str] = os.environ) -> bool:
    """Remove the setting `name` from the settings file. Return whether it was there.

    Raises ValueError when the settings file cannot be used, as `read` does.
    """
    file = file_of(environ)
    kept = _kept(file)
    if name not in kept:
        return False
    del kept[name]
    _write(file, kept)
    return True


def default(name: str) -> str | None:
    """The value of a setting that nobody has set."""
    return _DEFAULTS.get(name)


def shown(settings: Settings, name: str) -> str | None:
    """The value of a setting as a person reads and writes it, or None when it is not set."""
    value = getattr(settings, name)
    if value is None:
        return None
    return NO_LIMIT if value == math.inf else str(value)


def variable_of(name: str) -> str:
    """Return the environment variable of the setting `name`."""
    return f"EPISTEGRAPH_{name.upper()}"


def file_of(environ: Mapping[str, str] = os.environ) -> Path:
    """Return the path of the settings file, which may not be there."""
    folder = Path(environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser()
    return folder / "epistegraph" / "settings.json"


def _found(environ: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """The settings that have a value which is not a default, each with where it comes from."""
    kept = _kept(file_of(environ))
    found = {}
    for name in NAMES:
        variable = variable_of(name)
        if value := environ.get(variable):
            found[name] = value, variable
        elif value := kept.get(name):
            found[name] = value, "settings file"
    return found


def _kept(file: Path) -> dict[str, str]:
    """What is in the settings file, or {} when there is no file."""
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise ValueError(f"the settings file {file} is not a JSON object")
    for name, value in data.items():
        if name not in NAMES:
            raise ValueError(f"the settings file {file} has an unknown setting {name!r}")
        if not isinstance(value, str):
            raise ValueError(f"{name} in the settings file {file} must be a text")
    return data


def _write(file: Path, data: Mapping[str, str]) -> None:
    """Write the settings file whole or not at all."""
    file.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=file.parent, prefix=file.name + ".")
    try:
        with open(handle, "w", encoding="utf-8") as new:
            new.write(json.dumps(data, indent=2) + "\n")
        os.replace(name, file)
    except BaseException:
        os.unlink(name)
        raise


def _checked(name: str, value: str) -> str:
    """The value as it is to be kept. Raises ValueError when it cannot be used."""
    if not value.strip():
        raise ValueError(f"the value for {name} is empty")
    match name:
        case "library_on" | "embed_ssh" | "embed_on" | "rerank_on" | "vision_on":
            _host(value, name)
        case "embed_url" | "rerank_url" | "vision_url":
            _address(value, name)
        case "read_model":
            provider, _, model = value.partition(":")
            if not provider or not model or _has_gap(value):
                raise ValueError(f"{name} must have the form provider:model, not {value!r}")
        case "most_calls":
            _number(value, name)
            return value.strip()
        case "home" | "reader":
            return _path(value, name)
        case "add_to":
            if value not in (HERE, THERE):
                raise ValueError(
                    f"{name} is {HERE!r} for this computer or {THERE!r} for that of library_on, "
                    f"not {value!r}"
                )
        case "theme" | "theme_dark" | "theme_light":
            from .screen import looks  # which loads Textual

            names = (looks.AUTO, *looks.NAMES) if name == "theme" else looks.NAMES
            if value not in names:
                raise ValueError(f"{name} cannot be {value!r}, only {', '.join(names)}")
    return value


def _number(text: str, label: str) -> float:
    if text.strip() == NO_LIMIT:
        return math.inf
    if not (text.strip().isdecimal() and int(text) > 0):
        raise ValueError(f"{label} must be a whole number above 0, or {NO_LIMIT!r}: {text!r}")
    return int(text)


def _host(text: str, label: str) -> str:
    # ssh would take a name that starts with "-" for an option.
    if text.startswith("-") or _has_gap(text):
        raise ValueError(
            f"{label} must be the name of a host for ssh, without white space and without "
            f'"-" at the start, not {text!r}'
        )
    return text


def _address(text: str, label: str) -> None:
    try:
        parts = urlsplit(text)
        # Reading `port` raises ValueError when it is not a port.
        good = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
    except ValueError:
        good = False
    if not good or _has_gap(text):
        raise ValueError(f"{label} must be an http or https address, not {text!r}")


def _path(text: str, label: str) -> str:
    if not text.startswith("~"):
        return os.path.abspath(text)
    try:
        Path(text).expanduser()
    except RuntimeError:
        raise ValueError(f"{label} names a home folder that is not known: {text!r}") from None
    return text


def _has_gap(text: str) -> bool:
    """Whether white space or a control character is in the text."""
    return any(letter.isspace() or not letter.isprintable() for letter in text)


# Only these two are read on import, and without the settings file, so a wrong value elsewhere
# cannot make the import fail.
EMBED_URL = os.environ.get("EPISTEGRAPH_EMBED_URL") or _EMBED_URL
EMBED_MODEL = os.environ.get("EPISTEGRAPH_EMBED_MODEL") or _EMBED_MODEL
