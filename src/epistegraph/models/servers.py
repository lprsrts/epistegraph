"""Short trials of the servers of the models. Each says why one does not work."""

import urllib.request
from urllib.parse import urlsplit

from .. import config
from . import embed as embedding
from . import jobs, remote, rerank
from .jobs import Job, Server


def attempt(job: Job, server: Server) -> None:
    """Try a server. Returns nothing, or raises with the reason."""
    if job is jobs.SEARCH:
        embedding.many(["a"], url=server.url, model=server.model, key=server.key, patient=False)
    elif job is jobs.RERANK:
        rerank.scores("a", ["a"], server)
    else:  # only whether it is there: looking at a picture would take seconds
        address = urlsplit(server.url)
        base = address.path.partition("/v1/")[0]
        url = address._replace(path=f"{base}/v1/models", query="").geturl()
        request = urllib.request.Request(url, headers=embedding.headers(server))
        with urllib.request.urlopen(request, timeout=10):
            pass


def trouble(settings: config.Settings, job: Job, start: bool = False) -> str:
    """Return what is wrong with the server of a job, "" for nothing.

    A model on this computer is only started for this with `start`. Otherwise it counts when all
    that it needs is there.
    """
    if job.where(settings) == config.HERE and not start:
        return jobs.missing(settings, job)
    try:
        with jobs.reach(settings, job) as server:
            attempt(job, server())
    except Exception as error:
        return why(error)
    return ""


def why(error: Exception) -> str:
    """Say in plain words why a server did not answer."""
    text = str(error) or type(error).__name__
    if "Connection refused" in text or "Connection reset" in text or "closed connection" in text:
        return "no server answers there"
    if "HTTP Error 401" in text or "HTTP Error 403" in text:
        return "it asks for a key, or for another one"
    if "nodename nor servname" in text or "Name or service not known" in text:
        return "there is no computer with this name"
    return text


def container(settings: config.Settings, job: Job) -> remote.Container | None:
    """The container with the server of a job on another computer, None when there is none."""
    where = job.where(settings)
    if where in (config.HERE, config.DIRECT):
        return None
    return remote.container(where, job.of(settings, "url"))
