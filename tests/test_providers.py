"""The providers come from Pydantic AI, and a server is asked for its models."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelHTTPError,
    ModelNotFoundError,
    UserError,
)
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from epistegraph.models import auth, providers, reading

_connect = socket.socket.connect  # before the tests are kept from the network


class _Server(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(
            {"object": "list", "data": [{"id": "tiny-model", "object": "model", "created": 0}]}
        ).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


@pytest.fixture
def address(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def only_here(self, to):
        assert to[:2] == server.server_address, "a test wanted to use the network"
        return _connect(self, to)

    monkeypatch.setattr(socket.socket, "connect", only_here)
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture
def kept(tmp_path, monkeypatch):
    for name in ("OLLAMA_BASE_URL", "OLLAMA_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return auth.Kept(tmp_path / "auth.json")


def test_only_providers_of_language_models_are_there():
    there = providers.every()
    assert {"ollama", "vllm", "openai", "deepseek"} <= set(there)
    assert not {"elevenlabs", "deepgram", "sentence-transformers"} & set(there)


def test_each_says_what_it_needs():
    assert providers.needs("ollama") == "base_url"
    assert providers.needs("deepseek") == "api_key"


def test_a_server_is_asked_for_its_models(kept, address):
    kept.put("ollama", {"base_url": address})
    assert ("ollama", "address", ["tiny-model"]) in providers.ready(kept)
    assert auth.model("ollama:tiny-model", kept).base_url.rstrip("/") == address


def test_a_server_that_does_not_answer_is_left_out(kept):
    kept.put("ollama", {"base_url": "http://127.0.0.1:9/v1"})
    assert "ollama" not in [name for name, *_ in providers.ready(kept)]


def test_a_kept_key_makes_the_listed_models_ready(kept):
    kept.put("deepseek", {"api_key": "x"})
    (names,) = [some for name, _, some in providers.ready(kept) if name == "deepseek"]
    assert names


def test_a_wrong_address_is_said(kept):
    kept.put("ollama", {"base_url": "localhost"})
    with pytest.raises(UserError, match="cannot be used"):
        auth.found("ollama", kept)


def test_a_service_that_refuses_the_limit_is_asked_without_it():
    seen = []

    def answer(_, info):
        seen.append(info.model_settings)
        if info.model_settings:
            raise ModelHTTPError(400, "small", "max_tokens is too large")
        return ModelResponse([TextPart("yes")])

    assert reading.ask("?", model=FunctionModel(answer)) == "yes"
    assert len(seen) == 2


def _failing(error):
    def answer(*_):
        raise error

    return FunctionModel(answer)


@pytest.mark.parametrize(
    "said",
    [
        "request (7822 tokens) exceeds the available context size (6144 tokens)",
        "the input length exceeds the context length",
    ],
)
def test_a_prompt_that_is_too_long_is_told_from_other_errors(said):
    error = ModelHTTPError(400, "small", {"message": said})
    with pytest.raises(reading.NoRoom):
        reading.ask("?", model=_failing(error))


@pytest.mark.parametrize(
    ("kind", "advice"),
    [
        (ModelAuthenticationError, "/login takes a new one"),
        (ModelNotFoundError, "/model shows others"),
        (ModelConnectionError, "Is its server running"),
    ],
)
def test_a_failure_says_what_to_do(kind, advice):
    with pytest.raises(reading.Refused, match=advice):
        reading.ask("?", model=_failing(kind("small", "the words of the server")))


def _answering(read, written=5, finish="stop"):
    usage = RequestUsage(input_tokens=read, output_tokens=written)
    return FunctionModel(
        lambda *_: ModelResponse([TextPart("yes")], usage=usage, finish_reason=finish)
    )


def test_a_prompt_that_was_cut_off_in_silence_is_noticed():
    with pytest.raises(reading.NoRoom):
        reading.ask("word " * 6000, model=_answering(4096))
    assert reading.ask("word " * 6000, model=_answering(6010)) == "yes"
    assert reading.ask("word " * 6000, model=_answering(0)) == "yes"  # it does not count


def test_an_answer_that_ran_out_of_room_is_noticed():
    with pytest.raises(reading.NoRoom):
        reading.ask("?", model=_answering(6000, 144, "length"))
    with pytest.raises(reading.Unreadable) as other:
        reading.ask("?", model=_answering(6000, 16000, "length"))
    assert not isinstance(other.value, reading.NoRoom)
