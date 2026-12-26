"""What `epistegraph models` and `/models` do: see, change, start and stop the models."""

import dataclasses
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from .. import config
from ..sources import reembed
from . import download, install, jobs, remote, servers
from .jobs import Job

_WAIT = 120  # seconds until a server that was started must answer


@dataclass(frozen=True, slots=True)
class State:
    """How it stands with a job. `trouble` is "" when it can be done.

    `is_chosen` is whether the person has said where the model runs.
    `container` is the one with its server on another computer, when it was looked for and found.
    """

    model: str
    place: str
    trouble: str
    container: remote.Container | None = None
    is_chosen: bool = True

    @property
    def line(self) -> str:
        if not self.trouble:
            return "ready"
        if self.container and not self.container.running:
            return "off, but it can be started"
        if not self.is_chosen:
            return "not set up"
        return f"does not work: {self.trouble}"


def is_chosen(settings: config.Settings, job: Job) -> bool:
    """Whether the person has said where the model of this job runs."""
    if job.of(settings, "on") or settings.embed_ssh:
        return True
    return job.of(settings, "url") != config.default(f"{job.prefix}_url")


def place_of(settings: config.Settings, job: Job) -> str:
    where = job.where(settings)
    if where == config.HERE:
        return "this computer"
    return urlsplit(job.of(settings, "url")).netloc if where == config.DIRECT else where


def model_of(settings: config.Settings, job: Job) -> str:
    if job.where(settings) != config.HERE:
        return job.of(settings, "model")
    try:
        return jobs.here(settings, job).name
    except ValueError:
        return job.of(settings, "file")


def look(settings: config.Settings, job: Job) -> State:
    """Try the server of a job. When it does not answer, look for its container."""
    trouble, container = servers.trouble(settings, job), None
    if trouble:
        try:
            container = servers.container(settings, job)
        except RuntimeError as error:
            trouble = str(error)
    return State(
        model_of(settings, job),
        place_of(settings, job),
        trouble,
        container,
        is_chosen(settings, job),
    )


def look_at_all(settings: config.Settings) -> list[State]:
    with ThreadPoolExecutor(len(jobs.JOBS)) as pool:
        return list(pool.map(lambda job: look(settings, job), jobs.JOBS))


def pdf_reader(settings: config.Settings) -> str:
    """Say whether PDF files can be read."""
    lack = install.lacks_docling(settings)
    return f"{lack}, but it can be installed" if lack else "ready"


def reading(settings: config.Settings) -> str:
    """Say whether the model that chooses the passages can be called."""
    from . import auth  # loaded only when used: it adds 0.4 s to the start

    uses = auth.model_uses(settings).partition(" (")[0]
    if uses == "uses the sign-in of its own program":
        return "ready with the sign-in of its own program"
    return uses.replace("uses", "ready with", 1)


def overview(settings: config.Settings) -> list[tuple[str, str, str, str]]:
    """A line for every model: its job, its name, where it runs and how it stands."""
    rows = [
        (job.name, state.model, state.place, state.line)
        for job, state in zip(jobs.JOBS, look_at_all(settings), strict=True)
    ]
    if settings.read_model:
        provider, _, name = settings.read_model.partition(":")
        rows.append(("reading", name, provider, reading(settings)))
    else:
        rows.append(("reading", "none", "", "run `epistegraph set read_model provider:model`"))
    return [*rows, ("pdf", "docling", "this computer", pdf_reader(settings))]


def use(
    settings: config.Settings,
    job: Job,
    place: str,
    model: str | None,
    url: str | None,
    say: Callable[[str], None],
    agree: Callable[[str], bool],
) -> bool:
    """Let a job be done in another place or by another model, and return whether it is now.

    What is missing on this computer is downloaded. The server is tried before anything is kept.
    When another model finds the passages, `agree` is asked, and then the library is embedded anew
    before the change. Raises RuntimeError or ValueError when it does not work.
    """
    prefix = job.prefix
    changes: dict[str, str | None] = {}
    if place == config.HERE:
        chosen = jobs.named(job, model or jobs.of_job(job)[0].name)
        install.llama(settings, say)
        jobs.get(chosen, settings, say)
        changes = {"on": config.HERE, "file": chosen.name, "model": chosen.sent}
    elif "://" in place:
        address = urlsplit(place)
        if address.path in ("", "/", "/v1", "/v1/"):  # only the server was named
            place = address._replace(path=job.path).geturl()
        changes = {"on": config.DIRECT, "url": place, "model": model}
    else:
        changes = {"on": place, "url": url, "model": model}
    changes = {f"{prefix}_{name}": value for name, value in changes.items() if value}
    for name, value in changes.items():
        config.check(name, value)
    new = dataclasses.replace(settings, **changes)
    say(f"trying {model_of(new, job)} on {place_of(new, job)}")
    with jobs.reach(new, job) as server:
        there = server()
        names = jobs.names_at(there) if model is None and place != config.HERE else []
        if len(names) == 1 and names[0] != there.model:  # it has one, so that is meant
            changes[f"{prefix}_model"] = names[0]
            new = dataclasses.replace(new, **{f"{prefix}_model": names[0]})
            there = server_with(there, names[0])
        elif names and there.model not in names:
            raise ValueError(f"name the model, the server has {', '.join(names[:20])}")
        try:
            servers.attempt(job, there)
        except Exception as error:
            raise RuntimeError(f"{servers.why(error)}, so nothing was changed") from error
        if job is jobs.SEARCH and settings.map.with_suffix(".par.json").is_file():
            if not _fit_library(settings, new, lambda: there, say, agree):
                return False
    config.keep_all(changes)
    say(f"{job.title}: {model_of(new, job)} on {place_of(new, job)} from now on")
    for name in changes:
        if os.environ.get(config.variable_of(name)):
            say(
                f"but the environment variable {config.variable_of(name)} wins as long as it is set"
            )
    return True


def server_with(server: jobs.Server, model: str) -> jobs.Server:
    return dataclasses.replace(server, model=model)


def _fit_library(
    old: config.Settings,
    new: config.Settings,
    server: Callable[[], jobs.Server],
    say: Callable[[str], None],
    agree: Callable[[str], bool],
) -> bool:
    """Make the vectors of the library fit the new model. Return whether they do."""
    make = reembed.embedder(server)
    say("comparing it with the vectors of your library")
    same, count, seconds = reembed.compare(old, make)
    if same:
        if reembed.name_of(old) != new.embed_model:
            reembed.rename(old, new.embed_model)
        say("it is the same model, so your library stays as it is")
        return True
    spent = f"{seconds / 3600:.1f} hours" if seconds > 5400 else f"{max(1, seconds / 60):.0f} min"
    if not agree(
        f"This is another model, so all {count:,} passages must be embedded again, for about "
        f"{spent}. Until it is done you search with the old one. Start it?"
    ):
        return False
    told = time.monotonic()

    def report(done: int, total: int) -> None:
        nonlocal told
        if time.monotonic() - told > 10 or done == total:
            told = time.monotonic()
            say(f"{done:,} of {total:,} passages")

    reembed.anew(old, make, new.embed_model, report)
    return True


def _container(settings: config.Settings, job: Job) -> tuple[str, remote.Container]:
    where = job.where(settings)
    if where == config.HERE:
        raise ValueError("on this computer it starts when it is needed, and ends with Epistegraph")
    if where == config.DIRECT:
        raise ValueError(f"Epistegraph cannot start or stop what is at {job.of(settings, 'url')}")
    found = servers.container(settings, job)
    if found is None:
        port = urlsplit(job.of(settings, "url")).port
        raise ValueError(f"no Docker container for port {port} on {where}, so start it there")
    return where, found


def start(settings: config.Settings, job: Job) -> str:
    """Start the server of a job on another computer, and wait until it answers."""
    host, found = _container(settings, job)
    if not found.running:
        remote.start(host, found.name)
    end = time.monotonic() + _WAIT
    while trouble := servers.trouble(settings, job):
        if time.monotonic() > end:
            raise RuntimeError(
                f"{found.name} was started on {host}, but does not answer: {trouble}"
            )
        time.sleep(1)
    return f"{found.name} runs on {host}"


def stop(settings: config.Settings, job: Job) -> str:
    host, found = _container(settings, job)
    if found.running:
        remote.stop(host, found.name)
    return f"{found.name} on {host} is stopped"


def delete(settings: config.Settings, model: jobs.Model) -> str:
    job = model.job
    if job.where(settings) == config.HERE and model_of(settings, job) == model.name:
        raise ValueError(f"{model.name} is in use, so let {job.name} run elsewhere first")
    gone = jobs.delete(model, settings)
    return (
        f"{model.name} is removed, {download.size(gone)}" if gone else f"{model.name} is not here"
    )


def keep_key(kept: Any, job: Job, key: str) -> str:
    """Keep a key for the server of a job in an `auth.Kept`, or remove it when it is empty."""
    from . import auth

    if not key:
        was = kept.drop(jobs.key_name(job))
        return f"The key for {job.name} is removed." if was else f"There was no key for {job.name}."
    if not auth.is_key(key):
        raise ValueError("that is not a key, and nothing was kept")
    kept.put(jobs.key_name(job), {"api_key": key})
    return f"The key for {job.name} is kept."
