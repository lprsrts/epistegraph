"""Sort passages by how well they answer a question, with the reranking server."""

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .embed import headers

if TYPE_CHECKING:
    from .jobs import Server

_READ = 1500  # characters of a passage that the model reads
_TIMEOUT = 60  # seconds


class NoAnswer(RuntimeError):
    """The reranking server cannot be reached, or its answer cannot be read."""


def scores(question: str, texts: Sequence[str], server: "Server") -> list[float]:
    """Return how well each text fits the question, from 0 to 1. Raises NoAnswer."""
    if not texts:
        return []
    documents = [text[:_READ] for text in texts]
    body = {"model": server.model, "query": question, "documents": documents}
    request = urllib.request.Request(
        server.url, json.dumps(body).encode(), headers(server), method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
            answer = json.load(response)
        results = answer["results"] if "results" in answer else answer["data"]
        found = {int(some["index"]): float(some["relevance_score"]) for some in results}
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        raise NoAnswer(str(error) or type(error).__name__) from error
    if found.keys() != set(range(len(texts))):
        raise NoAnswer("the answer does not have a score for each passage")
    return [found[i] for i in range(len(texts))]
