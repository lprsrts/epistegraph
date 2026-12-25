"""Send a prompt to the reading model, the one that selects and connects passages."""

import asyncio
import logging
import threading
from collections.abc import Callable
from functools import cache
from typing import Any

from pydantic_ai import ModelRequest
from pydantic_ai.direct import model_request
from pydantic_ai.models import Model
from pydantic_ai.settings import ThinkingEffort

from .. import config

_log = logging.getLogger("epistegraph.reading")


class Unreadable(ValueError):
    """The model gave no answer that can be used. Another call may still give one."""


_starting = threading.Lock()


def _loop() -> asyncio.AbstractEventLoop:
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
    tokens long. A provider that takes no such limit, such as a ChatGPT plan, gets none.

    Each reply writes one line to the log `epistegraph.reading` at the level INFO: the model, the
    finish reason and the numbers of tokens.

    May be called from several threads at the same time.

    Raises Unreadable when the model did not finish its answer or the answer has no text. The
    errors of Pydantic AI are RuntimeErrors and are not caught: `UserError` when the name of
    the model is unknown or the key is missing, `ModelAPIError` when the call fails.
    """
    call = model_request(
        model,
        [ModelRequest.user_text_prompt(prompt)],
        model_settings={"max_tokens": 16000, "thinking": effort},
    )
    reply = asyncio.run_coroutine_threadsafe(call, _loop()).result()
    _log.info(
        "ask: model=%s finish=%s in=%s out=%s",
        reply.model_name,
        reply.finish_reason,
        reply.usage.input_tokens,
        reply.usage.output_tokens,
    )
    if reply.finish_reason not in ("stop", None):
        raise Unreadable(
            f"The model did not finish its answer. Finish reason: {reply.finish_reason}."
        )
    text = reply.text
    if not text:
        raise Unreadable("The reply of the model has no text.")
    return text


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
