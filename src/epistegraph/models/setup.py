"""The first start on a computer: what is missing to search and to read files, and getting it."""

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

from .. import config, system
from ..sources import files, intake, source
from . import download, install, jobs, manage, servers
from .jobs import Job

_NEEDED = (jobs.SEARCH, jobs.RERANK)  # without the third, figures without a caption are not found


def lacks(settings: config.Settings) -> list[Job]:
    """The jobs without a model: no place was ever chosen for it, and its usual one is empty.

    None when the library has vectors, because then there was a model, and its server is only off.
    """
    if settings.map.with_suffix(".par.json").is_file():
        return []
    open_ = [job for job in _NEEDED if not manage.is_chosen(settings, job)]
    return [job for job in open_ if servers.trouble(settings, job)]


def lacks_reader(settings: config.Settings, kinds: Collection[str | None]) -> str:
    """Which part of Docling is missing to read files of these kinds: "pdf", "documents" or ""."""
    printed = {"pdf", "image"}
    if printed & set(kinds) and install.lacks_docling(settings):
        return "pdf"
    if set(kinds) - {None, *source.LINED, *printed} and not settings.reader.is_file():
        return "documents"
    return ""


def kinds_of(paths: Sequence[Path], settings: config.Settings) -> set[str | None]:
    """The kinds of the files, and of those in the folders."""
    kinds = set()
    for path in paths:
        found = files.find(path, without=settings.home).files if path.is_dir() else [path]
        kinds |= {files.kind_of(file) for file in found}
    return kinds


def size(settings: config.Settings, some: Sequence[Job], docling: bool = False) -> str:
    """How much room the models for these jobs take that are not here yet, and Docling."""
    models = [jobs.of_job(job)[0] for job in some]
    room = sum(model.size for model in models if not model.is_here(settings))
    if docling:
        return f"about {room / 1e9 + install.docling_gb():.0f} GB"
    return download.size(room)


def question(settings: config.Settings, some: Sequence[Job]) -> str:
    return (
        "Epistegraph finds passages with two small models, and they are not set up yet. "
        f"Put them on this computer, {size(settings, some)}?"
    )


def models(settings: config.Settings, some: Sequence[Job], say: Callable[[str], None]) -> None:
    """Get the usual models for these jobs and use them on this computer. Raises RuntimeError."""
    for job in some:
        manage.use(settings, job, config.HERE, None, None, say, lambda _: False)
        settings = config.read()


def is_unfinished(settings: config.Settings) -> bool:
    """Whether files were read before there was a model, so that they cannot be searched."""
    if settings.map.with_suffix(".par.json").is_file():
        return False
    return bool(intake.Shelf(settings.sources).cards)


def build(settings: config.Settings) -> None:
    """Make searchable what was read before there was a model."""
    if is_unfinished(settings):
        with system.alone(settings.busy):
            intake.build(settings)
