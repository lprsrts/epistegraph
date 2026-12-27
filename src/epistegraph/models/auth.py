"""The keys, the addresses and the sign-ins of the model providers.

`login` keeps them in one file that only its owner can read. A provider that takes a key or the
address of a server gets the kept one when the environment has none. The sign-in with ChatGPT is
made in the browser with the parts of Pydantic AI and is kept in the same file. Claude Code and the
Codex CLI keep their own sign-ins, and Pydantic AI uses them without this module.
"""

import asyncio
import dataclasses
import inspect
import json
import os
import tempfile
import uuid
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers import Provider, infer_provider, infer_provider_class
from pydantic_ai.providers.openai_chatgpt import (
    OpenAIChatGPTCredentials,
    OpenAIChatGPTCredentialSource,
    OpenAIChatGPTOAuthFlow,
    OpenAIChatGPTProvider,
)

from .. import config

CHATGPT = "openai-chatgpt"
# The providers whose sign-in another program keeps, with the command that signs in there.
OWN = {"claude-agent": "claude auth login", "openai-codex": "codex login"}


class Kept:
    """What `login` keeps: one JSON file that only its owner can read.

    The file holds one entry for each provider: `{"api_key": ...}` for a key,
    `{"base_url": ...}` for the address of a server, also both, and for the sign-in with ChatGPT
    `host_id`, a name for this installation that OpenAI asks for, and every field of the
    credentials.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> dict[str, dict[str, Any]]:
        """Return every entry, by the name of its provider.

        Raises `UserError` when the file cannot be used.
        """
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except ValueError:
            data = None
        if not isinstance(data, dict) or not all(isinstance(e, dict) for e in data.values()):
            raise UserError(
                f"The file {self.path} cannot be used. Delete it and run `epistegraph login` again."
            )
        return data

    def get(self, provider: str) -> dict[str, Any]:
        """Return the entry of `provider`, or {} when there is none."""
        return self.read().get(provider, {})

    def put(self, provider: str, entry: dict[str, Any]) -> None:
        """Keep `entry` for `provider` in place of its old entry."""
        self._write({**self.read(), provider: entry})

    def drop(self, provider: str) -> bool:
        """Remove the entry of `provider`. Return whether there was one."""
        data = self.read()
        if provider not in data:
            return False
        del data[provider]
        self._write(data)
        return True

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        parent = self.path.parent
        parent.mkdir(parents=True, exist_ok=True)
        # Only its owner can read a file that mkstemp makes.
        handle, name = tempfile.mkstemp(dir=parent, prefix=self.path.name + ".")
        try:
            with open(handle, "w", encoding="utf-8") as file:
                file.write(json.dumps(data, indent=2) + "\n")
            os.replace(name, self.path)
        except BaseException:
            os.unlink(name)
            raise


class ChatGPT(OpenAIChatGPTCredentialSource):
    """The sign-in with ChatGPT, as the entry "openai-chatgpt" of the kept file."""

    def __init__(self, kept: Kept) -> None:
        self.kept = kept

    def host(self) -> str:
        """Return the name of this installation, made and kept at the first call."""
        entry = self.kept.get(CHATGPT)
        if not entry.get("host_id"):
            entry = {**entry, "host_id": uuid.uuid4().urn}
            self.kept.put(CHATGPT, entry)
        return entry["host_id"]

    def credentials(self) -> OpenAIChatGPTCredentials | None:
        """Return the kept sign-in, or None when there is none.

        Raises `UserError` when it cannot be used.
        """
        entry = self.kept.get(CHATGPT)
        rest = {name: value for name, value in entry.items() if name != "host_id"}
        try:
            return OpenAIChatGPTCredentials(**rest) if rest else None
        except TypeError:
            raise UserError(
                f"The sign-in with ChatGPT in {self.kept.path} cannot be used. Run "
                "`epistegraph logout openai-chatgpt`, then `epistegraph login openai-chatgpt`."
            ) from None

    async def load(self) -> OpenAIChatGPTCredentials:
        """Return the kept sign-in. Raises `UserError` when there is none."""
        credentials = self.credentials()
        if credentials is None:
            raise UserError(
                "Not signed in with ChatGPT: run `epistegraph login openai-chatgpt` first."
            )
        return credentials

    async def save(self, credentials: OpenAIChatGPTCredentials) -> None:
        """Keep these credentials in place of the old ones."""
        self.kept.put(CHATGPT, {"host_id": self.host(), **dataclasses.asdict(credentials)})


def chatgpt(
    kept: Kept, *, show: Callable[[str], object] = webbrowser.open, wait: float = 300
) -> OpenAIChatGPTCredentials:
    """Sign in with ChatGPT in the browser and keep the sign-in in `kept`.

    `show` gets the address of the sign-in page and opens it. The browser then comes back to port
    1455 of this computer, and the function waits for that up to `wait` seconds. A sign-in that is
    kept already is made again for the same account, and one that did not allow the use of the plan
    asks for it again. What OpenAI gives is kept also when the plan may not be used:
    `plan_usage_granted` of the result says which it is.

    Raises TimeoutError when the browser does not come back in time, OSError when the port is
    taken, and Pydantic AI's `UserError` or `ModelAPIError` when the sign-in is refused or fails.
    """
    source = ChatGPT(kept)
    old = source.credentials()
    flow = OpenAIChatGPTOAuthFlow(
        app_name="Epistegraph",
        host_id=source.host(),
        client_id=old.client_id if old else None,
        id_token_hint=old.id_token if old else None,
    )
    again = {"prompt": "consent"} if old and not old.plan_usage_granted else None
    url = flow.authorization_url(extra_params=again)

    async def sign_in() -> OpenAIChatGPTCredentials:
        async with asyncio.timeout(wait):
            back = asyncio.create_task(flow.exchange_code_from_callback())
            # Time for the listener to start, or to fail when the port is taken.
            await asyncio.sleep(0.2)
            if not back.done():
                show(url)
            new = await back
        await source.save(new)
        return new

    try:
        return asyncio.run(sign_in())
    except TimeoutError:
        raise TimeoutError(f"the browser did not come back within {wait:g} seconds") from None


def _class(provider: str) -> type:
    try:
        return infer_provider_class(provider)
    except (ValueError, ImportError) as error:
        raise UserError(str(error)) from None


def takes_key(provider: str) -> bool:
    """Say whether a key can be kept for the provider of this name.

    A name that starts with "gateway/" takes none: the key of Pydantic AI's gateway comes from
    the environment only.

    Raises `UserError` when Pydantic AI does not know the name, or the package of the provider is
    not installed.
    """
    made = _class(provider)
    if provider.startswith("gateway/"):
        return False
    return "api_key" in inspect.signature(made.__init__).parameters


def is_key(text: object) -> bool:
    """Say whether `text` can be a key: a text that is not empty and has no space or line break."""
    return isinstance(text, str) and bool(text) and not any(letter.isspace() for letter in text)


def key(provider: str, kept: Kept) -> str | None:
    """Return the kept key of `provider`, or None when none is kept or the provider takes none.

    Raises `UserError` when what is kept cannot be a key, and as `takes_key` does.
    """
    entry = kept.get(provider)
    if not takes_key(provider) or "api_key" not in entry:
        return None
    if not is_key(entry["api_key"]):
        raise UserError(
            f"The key for {provider} in {kept.path} cannot be used. "
            f"Run `epistegraph login {provider}` again."
        )
    return entry["api_key"]


def is_address(text: object) -> bool:
    """Say whether `text` can be the address of a server."""
    if not is_key(text):
        return False
    parts = urlsplit(text)
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def _given(name: str, kept: Kept) -> dict[str, str]:
    """What is kept for a provider, as its class takes it."""
    given = {"api_key": mine} if (mine := key(name, kept)) else {}
    address = kept.get(name).get("base_url")
    if address is not None:
        if not is_address(address):
            raise UserError(
                f"The address for {name} in {kept.path} cannot be used. "
                f"Run `epistegraph login {name}` again."
            )
        given["base_url"] = address
    return given


def provider(name: str, kept: Kept) -> Provider[Any]:
    """Return the provider with what is kept for it, or with what Pydantic AI finds by itself.

    Raises `UserError` when there is neither.
    """
    try:
        return infer_provider(name)
    except UserError:
        if not (given := _given(name, kept)):
            raise
        return _class(name)(**given)


def found(provider: str, kept: Kept) -> str | None:
    """Say what a call to `provider` would use: "sign-in", "own", "key", "address" or None.

    "sign-in" is the kept sign-in with ChatGPT. "own" is what Pydantic AI finds by itself: the
    environment variables of the provider, or the sign-in of Claude Code or of the Codex CLI. For
    some providers an address alone in the environment is enough, and then a kept key is not
    used. Whether Claude Code is signed in is not looked at. "key" is the kept key, and "address"
    that of a server. None means that there is nothing.

    Raises `UserError` as `key` does.
    """
    if provider == CHATGPT:
        return "sign-in" if ChatGPT(kept).credentials() else None
    _class(provider)
    try:
        infer_provider(provider)
    except UserError:
        given = _given(provider, kept)
        return "address" if "base_url" in given else "key" if given else None
    return "own"


def model(name: str, kept: Kept) -> Model | str:
    """Return the model `name`, "provider:model", with what is kept for its provider.

    "openai-chatgpt" gets the kept sign-in with ChatGPT: it is read at the first call of the model,
    and a renewed one is written back. Another provider gets its kept key when the environment has
    none. In every other case the name comes back as it is, and Pydantic AI finds the key or the
    sign-in by itself.

    Raises `UserError` when a provider that takes a key has none, and as `key` does.
    """
    provider, _, bare = name.partition(":")
    if not bare:
        return name
    if provider == CHATGPT:
        source = ChatGPT(kept)
        return OpenAIResponsesModel(bare, provider=OpenAIChatGPTProvider(credential_source=source))
    where = found(provider, kept)
    if where in ("key", "address"):
        given = _given(provider, kept)
        return infer_model(name, provider_factory=lambda known: _class(known)(**given))
    if where is None and takes_key(provider):
        raise UserError(
            f"Nothing found for {provider}: set the environment variable of the provider, "
            f"or run `epistegraph login {provider}`."
        )
    return name


def model_uses(settings: config.Settings) -> str:
    """Say what a call to the reading model would use: a sign-in, a key, or nothing found.

    A reading model must be set. Raises Pydantic AI's `UserError` when its provider is not known or
    what is kept for it cannot be used.
    """
    provider = (settings.read_model or "").partition(":")[0]
    where = found(provider, Kept(settings.auth))
    own = OWN.get(provider)
    if where == "sign-in":
        return "uses the kept sign-in"
    if where == "key":
        return "uses the kept key"
    if where == "address":
        return "uses the server at the kept address"
    if where == "own":
        return f"uses the sign-in of its own program (`{own}`)" if own else "uses the environment"
    if own:
        return f"nothing found, run `{own}`"
    if provider == CHATGPT or takes_key(provider):
        return f"nothing found, run `epistegraph login {provider}`"
    return "nothing found in the environment"
