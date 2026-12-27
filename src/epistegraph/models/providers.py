"""The providers of language models, as Pydantic AI knows them.

Nothing here names one. Which there are, what each needs and which models it has comes from
Pydantic AI, and a service without names there, such as one on this computer, is asked itself.
"""

import asyncio
import contextlib
import inspect
import pkgutil
import threading
import time
from collections.abc import Callable, Iterable
from functools import cache
from typing import get_args

import pydantic_ai.providers
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import KnownModelName, infer_model
from pydantic_ai.providers import infer_provider_class

from . import auth, reading

_LOOK = 2.0  # seconds to see what is there for each provider; some look for it in the network
_ANSWER = 4.0  # seconds for a service to say which models it has


@cache
def every() -> dict[str, type]:
    """The classes of the providers that run language models and whose package is installed, by
    their names.
    """
    found: dict[type, str] = {}
    for module in pkgutil.iter_modules(pydantic_ai.providers.__path__):
        name = module.name.replace("_", "-")
        if name.startswith("-"):
            continue
        try:
            made = infer_provider_class(name)
        except (ValueError, ImportError):  # a helper, or not installed
            continue
        if hasattr(made, "__deprecated__") or not _has_models(name, made):
            continue
        if len(name) < len(found.get(made, name + " ")):  # some have several names
            found[made] = name
    return {name: made for made, name in sorted(found.items(), key=lambda some: some[1])}


def _has_models(name: str, made: type) -> bool:
    """Whether it runs language models. Others only speak, or turn texts into vectors."""
    try:
        infer_model(f"{name}:x", provider_factory=lambda _: made.__new__(made))
    except UserError as error:
        return not str(error).startswith("Unknown model")
    except Exception:
        return True  # it came as far as to use the provider, which is an empty one here
    return True


@cache
def needs(name: str) -> str:
    """What has to be given for it: "api_key", "base_url" for the address of a server, or "" when
    that is not enough.
    """
    made = infer_provider_class(name)
    takes = inspect.signature(made.__init__).parameters
    for some, value in (("api_key", "x"), ("base_url", "http://localhost")):
        if some in takes:
            try:
                made(**{some: value})
                return some
            except Exception:
                continue
    return ""


@cache
def _known() -> dict[str, list[str]]:
    """The names of models that Pydantic AI lists, by provider."""
    known: dict[str, list[str]] = {}
    for name in get_args(getattr(KnownModelName, "__value__", KnownModelName)):
        provider, _, bare = name.partition(":")
        known.setdefault(provider, []).append(bare)
    return known


def listed(name: str) -> list[str]:
    """The models that Pydantic AI lists for a provider, or for the one that it is a kind of."""
    known, made = _known(), every().get(name)
    if name in known:
        return known[name]
    for other, parent in every().items():
        if made and parent in made.__mro__[1:] and other in known:
            return known[other]
    while "-" in name:  # another way to the models of the same house
        name = name.rpartition("-")[0]
        if name in known:
            return known[name]
    return []


def _asked(name: str, kept: auth.Kept) -> list[str]:
    """The models that a service says it has.

    One whose class takes no `base_url` is not asked: without an address it would be another one.
    """
    if "base_url" not in inspect.signature(infer_provider_class(name).__init__).parameters:
        return []
    client = getattr(auth.provider(name, kept), "client", None)
    ask = getattr(getattr(client, "models", None), "list", None)
    if ask is None:
        return []

    async def names() -> list[str]:
        async with asyncio.timeout(_ANSWER):
            return [some.id for some in (await ask()).data]

    return asyncio.run_coroutine_threadsafe(names(), reading.loop()).result()


def _together[T](do: Callable[[str], T], names: Iterable[str], seconds: float) -> dict[str, T]:
    """What `do` gives for each name, all at once, without those that fail or take too long."""
    found: dict[str, T] = {}

    def one(name: str) -> None:
        with contextlib.suppress(Exception):
            found[name] = do(name)

    # Not a pool: the end of the program would wait for the slow ones.
    threads = [threading.Thread(target=one, args=(name,), daemon=True) for name in names]
    end = time.monotonic() + seconds
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0, end - time.monotonic()))
    return dict(found)


def ready(kept: auth.Kept) -> list[tuple[str, str, list[str]]]:
    """The providers that can be used now: the name of each, what it uses, as `auth.found` says it,
    and its models. A service that does not answer is left out.
    """
    there = _together(lambda name: auth.found(name, kept), every(), _LOOK)
    models = {name: listed(name) for name, where in there.items() if where}
    unnamed = [name for name, some in models.items() if not some]
    models |= _together(lambda name: _asked(name, kept), unnamed, _ANSWER + 1)
    return [
        (name, there[name], sorted(some, reverse=True))
        for name in every()
        if (some := models.get(name))
    ]
