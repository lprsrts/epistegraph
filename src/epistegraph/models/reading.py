"""Send a prompt to the reading model, the one that selects and connects passages."""

import asyncio
import logging
import threading
from collections.abc import Callable
from functools import cache
from typing import Any

from pydantic_ai import ModelRequest
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings, ThinkingEffort

from .. import config

_log = logging.getLogger("epistegraph.reading")


class Unreadable(ValueError):
    """The model gave no answer that can be used. Another call may still give one."""


class NoRoom(Unreadable):
    """The prompt and the answer are together more than the model can hold. A shorter one may do."""

    def __init__(self) -> None:
        super().__init__(
            "The model has too little room for this question. Give its server a larger context, "
            "best 32,000 tokens or more, or choose another model with /model."
        )


class Refused(RuntimeError):
    """The model could not be asked, with what the person can do about it."""


_LONGEST = 16000  # tokens of an answer
_PER_TOKEN = 5.5  # characters: a text has fewer, so a lower count means that some were cut off
_SURE = 6000  # characters from which on that is looked at
_ADVICE = (  # the first that fits
    (ModelAuthenticationError, "refused the key or the sign-in. /login takes a new one."),
    (ModelNotFoundError, "is not known to its provider. /model shows others."),
    (ModelQuotaExceededError, "cannot be used, because the plan or the credit is used up."),
    (ModelRateLimitError, "was asked too often. Wait a moment and ask again."),
    (ModelTimeoutError, "did not answer in time. Ask again, or choose a faster one with /model."),
    (
        ModelConnectionError,
        "cannot be reached. Is its server running? /login changes the address.",
    ),
    (ModelUnavailableError, "is not available at the moment. Ask again later."),
    (ModelServerError, "had an error at its provider. Ask again later."),
)


_starting = threading.Lock()


def loop() -> asyncio.AbstractEventLoop:
    """The event loop of all calls to models, in a thread of its own.

    Pydantic AI shares its connections between calls, and a connection works in one loop only. So
    calls from several threads must meet in the same loop.
    """
    with _starting:  # `cache` alone would let the first calls start a loop each
        return _started_loop()


@cache
def _started_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, name="epistegraph-models", daemon=True).start()
    return loop


def ask(prompt: str, *, model: Model | str, effort: ThinkingEffort = "medium") -> str:
    """Send one prompt to a language model through Pydantic AI and return the text of the answer.

    `model` names the provider and the model the way Pydantic AI does, "provider:model", or is a
    model of Pydantic AI. Pydantic AI takes the key from the environment variable of that provider,
    or the sign-in of a provider that has one. `effort` is how hard a model that thinks should
    think: "minimal", "low", "medium", "high", "xhigh" or "max". The answer can be up to 16,000
    tokens long. A provider that takes no such limit, such as a ChatGPT plan, gets none. A
    service that refuses the limit or the effort, as one with a small model can, is asked once more
    without both.

    Each reply writes one line to the log `epistegraph.reading` at the level INFO: the model, the
    finish reason and the numbers of tokens.

    May be called from several threads at the same time.

    Raises NoRoom when the prompt is too long for the model, Unreadable when the model did not
    finish its answer or the answer has no text, and Refused when the call fails for a reason that
    the person can do something about. The other errors of Pydantic AI are RuntimeErrors and are
    not caught, such as `UserError` when the name of the model is unknown or the key is missing.
    """

    def sent(wishes: ModelSettings | None) -> ModelResponse:
        call = model_request(model, [ModelRequest.user_text_prompt(prompt)], model_settings=wishes)
        return asyncio.run_coroutine_threadsafe(call, loop()).result()

    try:
        try:
            reply = sent({"max_tokens": _LONGEST, "thinking": effort})
        except ModelHTTPError as error:
            if error.status_code not in (400, 422):
                raise
            reply = sent(None)
    except ModelAPIError as error:
        _log.info("ask: %s", error)
        if _is_too_long(error):
            raise NoRoom from error
        for kind, advice in _ADVICE:
            if isinstance(error, kind):
                raise Refused(f"{error.model_name} {advice}") from error
        raise
    _log.info(
        "ask: model=%s finish=%s in=%s out=%s",
        reply.model_name,
        reply.finish_reason,
        reply.usage.input_tokens,
        reply.usage.output_tokens,
    )
    read, written = reply.usage.input_tokens, reply.usage.output_tokens
    # Some servers cut off the beginning of a long prompt and say nothing.
    if len(prompt) > _SURE and 0 < read * _PER_TOKEN < len(prompt):
        raise NoRoom
    if reply.finish_reason == "length" and written < _LONGEST:
        raise NoRoom
    if reply.finish_reason not in ("stop", None):
        raise Unreadable(
            f"The model did not finish its answer. Finish reason: {reply.finish_reason}."
        )
    text = reply.text
    if not text:
        raise Unreadable("The reply of the model has no text.")
    return text


def _is_too_long(error: ModelAPIError) -> bool:
    if isinstance(error, ModelContextWindowExceededError):
        return True
    # Pydantic AI does not know the words of every server.
    return (
        isinstance(error, ModelHTTPError)
        and error.status_code in (400, 413, 422)
        and "context" in str(error.body).lower()
    )


def reader(settings: config.Settings) -> Callable[[str], str] | None:
    """Return the function that asks the model of the settings, or None when none is set.

    The model is made at the first call, with the key or the sign-in that `login` kept.
    """
    name = settings.read_model
    if not name:
        return None
    made: list[Any] = []
    making = threading.Lock()  # the first calls come from several threads at once

    def asking(prompt: str) -> str:
        with making:
            if not made:
                from . import auth  # loaded only when used: it adds 0.4 s to the start

                made.append(auth.model(name, auth.Kept(settings.auth)))
        return ask(prompt, model=made[0])

    return asking
