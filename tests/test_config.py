"""Unit tests for configuration, validation, and mocked Groq client behavior."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from groq import (
    APIConnectionError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)

from config import (
    AppConfig,
    ConfigurationError,
    load_config,
    resolve_context_limit,
)
from groq_client import GroqChatClient, GroqClientError


def _fake_response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=request)


def test_missing_api_key_handled_gracefully(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_MODEL=llama-3.1-8b-instant\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override_env=True, validate_settings=True)
    assert cfg.is_api_key_configured is False
    assert cfg.groq_model == "llama-3.1-8b-instant"

    errors = cfg.validate(require_api_key=True)
    assert any("GROQ_API_KEY" in err for err in errors)


def test_placeholder_api_key_treated_as_missing(monkeypatch):
    cfg = AppConfig(groq_api_key="your_groq_api_key_here")
    assert cfg.is_api_key_configured is False


def test_model_configuration_loaded_from_env(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_API_KEY=gsk_test_secret_12345\n"
        "GROQ_MODEL=mixtral-8x7b-32768\n"
        "GROQ_TEMPERATURE=0.5\n",
        encoding="utf-8",
    )

    cfg = load_config(env_path=env_file, override_env=True)
    assert cfg.is_api_key_configured is True
    assert cfg.groq_model == "mixtral-8x7b-32768"
    assert cfg.temperature == 0.5
    assert "gsk_test_secret_12345" not in repr(cfg)
    assert "gsk_test_secret_12345" not in str(cfg.safe_summary())


@pytest.mark.parametrize("bad_temp", [-0.1, 2.1])
def test_invalid_temperature_rejected(bad_temp):
    cfg = AppConfig(groq_api_key="gsk_valid", temperature=bad_temp)
    with pytest.raises(ConfigurationError, match="Temperature"):
        cfg.validate_or_raise()


def test_invalid_token_settings_rejected():
    cfg_zero_reserve = AppConfig(reserved_output_tokens=0, max_response_tokens=0)
    errors = cfg_zero_reserve.validate()
    assert any("Reserved output tokens" in e for e in errors)

    cfg_neg_margin = AppConfig(safety_margin=-10)
    errors = cfg_neg_margin.validate()
    assert any("Safety margin" in e for e in errors)

    cfg_exceed_reserve = AppConfig(
        reserved_output_tokens=512,
        max_response_tokens=1024,
    )
    errors = cfg_exceed_reserve.validate()
    assert any("exceed reserved output tokens" in e for e in errors)

    cfg_budget_exhausted = AppConfig(
        manual_context_limit=1024,
        reserved_output_tokens=800,
        safety_margin=300,
    )
    errors = cfg_budget_exhausted.validate()
    assert any("Available input budget" in e for e in errors)


def test_context_override_and_registry_validation():
    known = resolve_context_limit("llama-3.3-70b-versatile")
    assert known.source == "known_registry"
    assert known.is_estimate is False
    assert known.limit == 131072

    unknown = resolve_context_limit("custom-unlisted-model", conservative_default=4096)
    assert unknown.source == "conservative_estimate"
    assert unknown.is_estimate is True
    assert unknown.limit == 4096

    override = resolve_context_limit("custom-unlisted-model", manual_override=16384)
    assert override.source == "user_override"
    assert override.is_estimate is False
    assert override.limit == 16384

    with pytest.raises(ConfigurationError, match="at least 512"):
        resolve_context_limit("llama-3.3-70b-versatile", manual_override=256)


def test_groq_client_mocked_completions_and_model_check():
    fake_models_resp = SimpleNamespace(
        data=[SimpleNamespace(id="llama-3.3-70b-versatile"), SimpleNamespace(id="gemma2-9b-it")]
    )
    fake_completion_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Hello from mocked Groq!"))]
    )
    fake_stream = iter(
        [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
        ]
    )

    class FakeSDK:
        def __init__(self) -> None:
            self.models = SimpleNamespace(list=lambda: fake_models_resp)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=self._create,
                )
            )

        def _create(self, **kwargs):
            if kwargs.get("stream"):
                return fake_stream
            return fake_completion_resp

    client = GroqChatClient(api_key="gsk_secret_token", client=FakeSDK())

    ok_check = client.verify_model_available("llama-3.3-70b-versatile")
    assert ok_check.available is True

    bad_check = client.verify_model_available("nonexistent-model")
    assert bad_check.available is False
    assert "nonexistent-model" in bad_check.message

    reply = client.chat_completion(
        messages=[{"role": "user", "content": "Hi"}],
        model="llama-3.3-70b-versatile",
        stream=False,
    )
    assert reply == "Hello from mocked Groq!"

    chunks = list(
        client.chat_completion(
            messages=[{"role": "user", "content": "Hi"}],
            model="llama-3.3-70b-versatile",
            stream=True,
        )
    )
    assert "".join(chunks) == "Hello world"


def test_groq_client_error_translation_does_not_leak_key():
    secret = "gsk_super_secret_key_999"

    class FailingSDK:
        def __init__(self, exc) -> None:
            self.models = SimpleNamespace(list=lambda: self._raise(exc))
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_: self._raise(exc))
            )

        @staticmethod
        def _raise(exc):
            raise exc

    auth_err = AuthenticationError(
        message=f"Invalid key {secret}",
        response=_fake_response(401),
        body=None,
    )
    client_auth = GroqChatClient(api_key=secret, client=FailingSDK(auth_err))
    with pytest.raises(GroqClientError) as exc_info:
        client_auth.chat_completion([{"role": "user", "content": "Hi"}], model="m")
    assert secret not in str(exc_info.value)
    assert "Authentication failed" in str(exc_info.value)

    not_found = NotFoundError(
        message="model not found",
        response=_fake_response(404),
        body=None,
    )
    client_nf = GroqChatClient(api_key=secret, client=FailingSDK(not_found))
    with pytest.raises(GroqClientError, match="not found"):
        client_nf.chat_completion([{"role": "user", "content": "Hi"}], model="bad-model")

    rate_err = RateLimitError(
        message="rate limit",
        response=_fake_response(429),
        body=None,
    )
    client_rl = GroqChatClient(api_key=secret, client=FailingSDK(rate_err))
    with pytest.raises(GroqClientError, match="rate limit"):
        client_rl.chat_completion([{"role": "user", "content": "Hi"}], model="m")

    conn_err = APIConnectionError(
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    )
    client_conn = GroqChatClient(api_key=secret, client=FailingSDK(conn_err))
    with pytest.raises(GroqClientError, match="Could not connect"):
        client_conn.chat_completion([{"role": "user", "content": "Hi"}], model="m")
