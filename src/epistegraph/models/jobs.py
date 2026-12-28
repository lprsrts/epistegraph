"""The models that Epistegraph calls through a server: what each is for, and where it runs.

A job is what a model does. Its server runs in one of three places: on this computer, where
Epistegraph starts llama.cpp itself when the model is needed, on another computer that ssh reaches,
or at an address. The reading model is not one of them, it is called through its provider.
"""

import http.client
import json
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .. import config
from . import download, embed, local
from .download import File

_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True, slots=True)
class Job:
    """What a model does. `prefix` is that of its settings, as in `embed_url`."""

    name: str
    title: str
    about: str
    prefix: str
    path: str  # of the address of a server

    def of(self, settings: config.Settings, what: str) -> str | None:
        return getattr(settings, f"{self.prefix}_{what}")

    def where(self, settings: config.Settings) -> str:
        """Return config.HERE, config.DIRECT or the name of a host for ssh."""
        return self.of(settings, "on") or settings.embed_ssh or config.DIRECT


SEARCH = Job(
    "search",
    "Find passages",
    "turns texts into vectors, every search needs it",
    "embed",
    "/v1/embeddings",
)
RERANK = Job(
    "rerank",
    "Put them in order",
    "sorts what was found by how well it fits",
    "rerank",
    "/v1/rerank",
)
FIGURES = Job(
    "figures",
    "Look at figures",
    "describes figures without a caption, only while sources are added",
    "vision",
    "/v1/chat/completions",
)
JOBS = (SEARCH, RERANK, FIGURES)


def _hugging_face(repo: str, name: str, size: int, sha: str) -> File:
    return File(f"https://huggingface.co/{repo}/resolve/main/{name}", size, sha)


@dataclass(frozen=True, slots=True)
class Model:
    """A model that llama.cpp can run on this computer. `sent` is its name in the requests.

    The first file is the model, and a second one is the part that sees. `own` is the path of a file
    that belongs to the person, and then there are no `files`.
    """

    name: str
    job: Job
    sent: str
    about: str
    files: tuple[File, ...] = ()
    options: tuple[str, ...] = ()
    own: Path | None = None

    @property
    def size(self) -> int:
        return sum(file.size for file in self.files)

    def paths(self, settings: config.Settings) -> list[Path]:
        """Where its files are, or will be."""
        if self.own:
            seeing = sorted(self.own.parent.glob("mmproj*.gguf")) if self.job is FIGURES else []
            return [self.own, *seeing[:1]]
        return [settings.models_here / file.name for file in self.files]

    def is_here(self, settings: config.Settings) -> bool:
        return all(path.is_file() for path in self.paths(settings))


_EMBEDDING = ("--embeddings", "-c", "4096", "-b", "4096", "-ub", "4096", "--kv-unified", "-np", "4")
_RERANKING = ("--reranking", "-c", "8192", "-b", "2048", "-ub", "2048", "--kv-unified", "-np", "4")
_SEEING = ("-c", "6144", "-np", "1", "--image-max-tokens", "1200")
_OPTIONS = {"search": _EMBEDDING, "rerank": _RERANKING, "figures": _SEEING}
_LAST = ("--pooling", "last")

# The first one of a job is the one that this was tested with.
CATALOGUE = (
    Model(
        "qwen3-embedding-0.6b",
        SEARCH,
        "qwen3-embedding-4k",
        "small and fast",
        (
            _hugging_face(
                "Qwen/Qwen3-Embedding-0.6B-GGUF",
                "Qwen3-Embedding-0.6B-Q8_0.gguf",
                639150592,
                "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
            ),
        ),
        _EMBEDDING + _LAST,
    ),
    Model(
        "qwen3-embedding-4b",
        SEARCH,
        "qwen3-embedding-4b",
        "larger and several times slower",
        (
            _hugging_face(
                "Qwen/Qwen3-Embedding-4B-GGUF",
                "Qwen3-Embedding-4B-Q4_K_M.gguf",
                2496703776,
                "2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b",
            ),
        ),
        _EMBEDDING + _LAST,
    ),
    Model(
        "qwen3-reranker-0.6b",
        RERANK,
        "qwen3-reranker-0.6b",
        "small and fast",
        (
            _hugging_face(
                "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF",
                "qwen3-reranker-0.6b-q8_0.gguf",
                639153184,
                "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48",
            ),
        ),
        _RERANKING,
    ),
    Model(
        "qwen3-vl-4b",
        FIGURES,
        "qwen3-vl-4b",
        "sees figures, formulas and drawings",
        (
            _hugging_face(
                "Qwen/Qwen3-VL-4B-Instruct-GGUF",
                "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                2497281664,
                "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
            ),
            _hugging_face(
                "Qwen/Qwen3-VL-4B-Instruct-GGUF",
                "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
                453974304,
                "30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d",
            ),
        ),
        _SEEING,
    ),
)


@dataclass(frozen=True, slots=True)
class Server:
    """What a request needs: the address, the name of the model, and a key if there is one."""

    url: str
    model: str
    key: str | None = None


def job_of(name: str) -> Job:
    """Return the job with this name. Raises ValueError."""
    for job in JOBS:
        if job.name == name:
            return job
    raise ValueError(f"there is no job {name!r}, only {', '.join(job.name for job in JOBS)}")


def of_job(job: Job) -> list[Model]:
    return [model for model in CATALOGUE if model.job is job]


def named(job: Job, name: str) -> Model:
    """Return the model of the catalogue, or the one in a GGUF file. Raises ValueError."""
    for model in of_job(job):
        if model.name == name:
            return model
    if not name.lower().endswith(".gguf"):
        known = ", ".join(model.name for model in of_job(job))
        raise ValueError(f"{name!r} is neither one of {known} nor a file that ends in .gguf")
    path = Path(name).expanduser().absolute()
    if not path.is_file():
        raise ValueError(f"there is no file {path}")
    return Model(str(path), job, path.stem, "your own file", (), _OPTIONS[job.name], path)


def here(settings: config.Settings, job: Job) -> Model:
    """Return the model that does the job when it runs on this computer."""
    return named(job, job.of(settings, "file") or of_job(job)[0].name)


def missing(settings: config.Settings, job: Job) -> str:
    """Say what is missing to run the model of the job on this computer, or ""."""
    if local.program(settings) is None:
        return "llama.cpp is not installed"
    try:
        model = here(settings, job)
    except ValueError as error:
        return str(error)
    return "" if model.is_here(settings) else f"{model.name} is not downloaded"


def key_name(job: Job) -> str:
    """The name under which the key for the server of a job is kept."""
    return f"{job.name}-server"


def _key(settings: config.Settings, job: Job) -> str | None:
    """The key for a server at an address. It is never sent where others could read it."""
    try:
        kept = json.loads(settings.auth.read_text(encoding="utf-8"))
        key = kept[key_name(job)]["api_key"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    parts = urlsplit(job.of(settings, "url"))
    if parts.scheme != "https" and parts.hostname not in _LOCAL_HOSTS:
        raise RuntimeError(
            f"a key is only sent over https, and this address is {parts.scheme}://{parts.netloc}"
        )
    return key


@contextmanager
def reach(settings: config.Settings, job: Job) -> Iterator[Callable[[], Server]]:
    """Give the block a function that returns the server of a job.

    The first call starts what is needed: llama.cpp on this computer, or ssh. It is ended with the
    block. The function raises RuntimeError or OSError when the server cannot be had.
    """
    where = job.where(settings)
    if where == config.HERE:
        with local.running(lambda: _command(settings, job), settings.models_here) as address:
            yield lambda: Server(address() + job.path, here(settings, job).sent)
        return
    host = None if where == config.DIRECT else where
    with embed.reach(job.of(settings, "url"), host) as address:
        yield lambda: Server(
            address(),
            job.of(settings, "model"),
            _key(settings, job) if host is None else None,
        )


def _command(settings: config.Settings, job: Job) -> list[str]:
    if lack := missing(settings, job):
        raise RuntimeError(lack)
    model = here(settings, job)
    paths = model.paths(settings)
    seeing = ["--mmproj", str(paths[1])] if len(paths) > 1 else []
    return [str(local.program(settings)), "-m", str(paths[0]), *seeing, "--alias", model.sent] + [
        *model.options,
        "-ngl",
        "99",
    ]


def names_at(server: Server) -> list[str]:
    """Return the names of the models that a server says it has, none when it does not say."""
    address = urlsplit(server.url)
    base = address.path.partition("/v1/")[0]
    request = urllib.request.Request(
        address._replace(path=f"{base}/v1/models", query="").geturl(), headers=embed.headers(server)
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return [str(some["id"]) for some in json.load(response)["data"]]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return []


def get(model: Model, settings: config.Settings, say: Callable[[str], None]) -> None:
    """Download the files of a model that are not here. Raises as `download.get` does."""
    if not model.own:
        for file, path in zip(model.files, model.paths(settings), strict=True):
            download.get(file, path, say)


def delete(model: Model, settings: config.Settings) -> int:
    """Remove the downloaded files of a model, and return how many bytes that gave back."""
    gone = 0
    if model.own:
        raise ValueError(f"{model.name} is your own file, and Epistegraph does not remove it")
    for path in model.paths(settings):
        for some in (path, path.with_name(path.name + ".part")):
            if some.is_file():
                gone += some.stat().st_size
                some.unlink()
    return gone
