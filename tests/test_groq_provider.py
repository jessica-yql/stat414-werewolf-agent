"""Offline tests for the Groq provider (the mocked client never uses network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from examples.llm.providers import (
    DEFAULT_GROQ_MAX_COMPLETION_TOKENS,
    GroqProvider,
    ProviderBadRequestError,
    ProviderError,
    ProviderRateLimitError,
    provider_from_env,
)


class MockCompletions:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class MockGroqClient:
    def __init__(self, *responses):
        self.chat = SimpleNamespace(completions=MockCompletions(*responses))


def _response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, refusal=None))]
    )


def test_default_completion_limit_is_512_tokens():
    assert DEFAULT_GROQ_MAX_COMPLETION_TOKENS == 512
    provider = _provider(_response('{"ok":true}'))
    provider.complete_structured([], "decision", {"type": "object"})
    assert provider._client.chat.completions.calls[0]["max_completion_tokens"] == 512


def _provider(*responses, **kwargs):
    return GroqProvider("fake-groq-key", "configured-test-model", client=MockGroqClient(*responses), **kwargs)


def test_groq_success_returns_json_and_sends_configured_model_schema_and_timeout():
    provider = _provider(_response('{"action_id":"3"}'), max_completion_tokens=700)
    messages = [{"role": "user", "content": "choose from legal actions"}]
    answer = provider.complete_structured(messages, "choose_action", {"type": "object"}, timeout=4.5)
    request = provider._client.chat.completions.calls[0]

    assert answer == {"action_id": "3"}
    assert request["model"] == "configured-test-model"
    assert request["response_format"] == {"type": "json_object"}
    assert request["max_completion_tokens"] == 700
    assert request["timeout"] == 4.5
    assert '"type": "object"' in request["messages"][-1]["content"]
    assert messages == [{"role": "user", "content": "choose from legal actions"}]


def test_gpt_oss_20b_uses_strict_schema_output_instead_of_schema_as_prompt_text():
    provider = GroqProvider("fake-groq-key", "openai/gpt-oss-20b", client=MockGroqClient(_response('{"action_id":"2"}')))
    schema = {
        "type": "object",
        "properties": {"action_id": {"type": "string", "enum": ["1", "2"]}},
        "required": ["action_id"],
        "additionalProperties": False,
    }
    messages = [{"role": "user", "content": "Choose one action. Return JSON."}]

    answer = provider.complete_structured(messages, "choose_action", schema)
    request = provider._client.chat.completions.calls[0]

    assert answer == {"action_id": "2"}
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "choose_action", "strict": True, "schema": schema},
    }
    assert request["messages"] == messages
    assert "JSON Schema" not in request["messages"][-1]["content"]


@pytest.mark.parametrize(
    ("failed_generation", "expected"),
    [
        ('{"action_id":', "incomplete_json"),
        ('{"action_id":oops}', "invalid_json"),
        ('{"action_id":"2"}', "valid_json_object"),
        ({"reason": "invalid JSON", "attempted_arguments": "sensitive output"}, "object/structured_details"),
    ],
)
def test_failed_generation_is_classified_without_logging_generated_text(failed_generation, expected):
    error_type = type("BadRequestError", (RuntimeError,), {})
    error = error_type("raw exception text")
    error.status_code = 400
    error.body = {
        "error": {
            "message": "Failed to validate JSON. Please adjust your prompt.",
            "failed_generation": failed_generation,
        }
    }
    provider = _provider(error)

    with pytest.raises(ProviderBadRequestError) as caught:
        provider.complete_structured([], "decision", {})

    diagnostic = str(caught.value)
    assert "; failed_generation=" in diagnostic
    assert expected in diagnostic
    assert "action_id" not in diagnostic
    assert "sensitive output" not in diagnostic
    assert "raw exception text" not in diagnostic


def test_groq_does_not_send_model_specific_reasoning_unless_configured():
    provider = _provider(_response('{"ok":true}'))
    provider.complete_structured([], "decision", {"type": "object"})
    assert "reasoning_effort" not in provider._client.chat.completions.calls[0]


def test_groq_sends_explicit_reasoning_effort_only_when_configured():
    provider = _provider(_response('{"ok":true}'), reasoning_effort="low")
    provider.complete_structured([], "decision", {"type": "object"})
    assert provider._client.chat.completions.calls[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize("content", [None, "", "   "])
def test_groq_empty_responses_are_provider_errors(content):
    with pytest.raises(ProviderError, match="empty assistant response"):
        _provider(_response(content)).complete_structured([], "x", {})


@pytest.mark.parametrize("error_name", ["APITimeoutError", "APIStatusError"])
def test_groq_api_errors_are_sanitized_and_safe_for_agent_fallback(error_name):
    error_type = type(error_name, (RuntimeError,), {})
    provider = _provider(error_type("fake-secret-key and provider body"))
    with pytest.raises(ProviderError, match=error_name) as caught:
        provider.complete_structured([], "x", {})
    assert "fake-secret-key" not in str(caught.value)
    assert "provider body" not in str(caught.value)


def test_rate_limit_diagnostic_contains_only_allowlisted_response_headers():
    error_type = type("RateLimitError", (RuntimeError,), {})
    error = error_type("secret response body")
    error.status_code = 429
    error.response = SimpleNamespace(headers={
        "retry-after": "2",
        "x-ratelimit-remaining-tokens": "0",
        "x-ratelimit-reset-tokens": "7.6s",
        "x-ratelimit-remaining-requests": "999",
        "x-ratelimit-reset-requests": "1h",
        "authorization": "Bearer fake-secret-key",
        "x-private": "secret response body",
    })
    provider = _provider(error)

    with pytest.raises(ProviderRateLimitError) as caught:
        provider.complete_structured([], "decision", {})

    diagnostic = str(caught.value)
    assert "HTTP 429" in diagnostic
    for safe in ("retry-after=2", "x-ratelimit-remaining-tokens=0", "x-ratelimit-reset-tokens=7.6s",
                 "x-ratelimit-remaining-requests=999", "x-ratelimit-reset-requests=1h"):
        assert safe in diagnostic
    assert "authorization" not in diagnostic
    assert "fake-secret-key" not in diagnostic
    assert "secret response body" not in diagnostic


def test_bad_request_includes_sanitized_status_and_provider_message_only():
    error_type = type("BadRequestError", (RuntimeError,), {})
    error = error_type("raw exception text must not be used")
    error.status_code = 400
    error.body = {
        "error": {
            "message": "Invalid parameter reasoning_effort; echoed private observation: Seer found Player9 is a Werewolf. gsk_abcdefghijk",
            "type": "invalid_request_error",
        }
    }
    provider = _provider(error)
    prompt = json.dumps({"state": json.dumps({"observation": "Seer found Player9 is a Werewolf."})})

    with pytest.raises(ProviderBadRequestError) as caught:
        provider.complete_structured([{"role": "user", "content": prompt}], "decision", {})

    diagnostic = str(caught.value)
    assert "HTTP 400" in diagnostic
    assert "Invalid parameter reasoning_effort" in diagnostic
    assert "private observation" in diagnostic
    assert "Seer found Player9 is a Werewolf" not in diagnostic
    assert "gsk_abcdefghijk" not in diagnostic
    assert "raw exception text" not in diagnostic
    assert "authorization" not in diagnostic.lower()


def test_bad_request_without_structured_message_does_not_dump_exception_or_body():
    error_type = type("BadRequestError", (RuntimeError,), {})
    error = error_type("sensitive raw exception")
    error.status_code = 400
    error.body = "private raw response content"
    provider = _provider(error)

    with pytest.raises(ProviderBadRequestError) as caught:
        provider.complete_structured([], "decision", {})

    assert str(caught.value) == "Groq request failed (HTTP 400): provider supplied no safe error message"


def test_json_validation_error_without_failed_generation_is_still_classified():
    error_type = type("BadRequestError", (RuntimeError,), {})
    error = error_type("raw exception text")
    error.status_code = 400
    error.body = {"error": {"message": "Failed to validate JSON. Please adjust your prompt."}}
    provider = _provider(error)

    with pytest.raises(ProviderBadRequestError) as caught:
        provider.complete_structured([], "decision", {})

    assert str(caught.value) == (
        "Groq request failed (HTTP 400): JSON generation validation failed; failed_generation=unavailable"
    )


def test_successful_token_usage_is_logged_as_counts_only(caplog):
    response = _response('{"ok":true}')
    response.usage = SimpleNamespace(prompt_tokens=120, completion_tokens=17, total_tokens=137)
    provider = _provider(response)

    with caplog.at_level("DEBUG", logger="examples.llm.providers"):
        provider.complete_structured([{"role": "user", "content": "private game data"}], "decision", {})

    assert "prompt=120 completion=17 total=137" in caplog.text
    assert "private game data" not in caplog.text


def test_groq_rejects_non_object_json():
    with pytest.raises(ProviderError, match="not a JSON object"):
        _provider(_response('["not", "an", "object"]')).complete_structured([], "x", {})


def test_provider_from_env_requires_groq_key_without_openai_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "configured-model")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
        provider_from_env()


def test_provider_from_env_requires_explicit_groq_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_MODEL is not set"):
        provider_from_env()


def test_provider_from_env_uses_groq_configuration_without_openai_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "custom-groq-model")
    monkeypatch.setenv("GROQ_MAX_COMPLETION_TOKENS", "900")
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "medium")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provider = provider_from_env()

    assert isinstance(provider, GroqProvider)
    assert provider.model == "custom-groq-model"
    assert provider._max_completion_tokens == 900
    assert provider._reasoning_effort == "medium"
    assert "fake-groq-key" not in repr(provider)


def test_groq_provider_from_env_validates_token_limit(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "custom-groq-model")
    monkeypatch.setenv("GROQ_MAX_COMPLETION_TOKENS", "not-an-integer")
    with pytest.raises(RuntimeError, match="GROQ_MAX_COMPLETION_TOKENS"):
        provider_from_env()


def test_general_llm_factory_loads_dotenv_from_project_root(monkeypatch):
    from examples import llm_agent

    calls = []
    monkeypatch.setattr(llm_agent, "load_dotenv", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(llm_agent, "provider_from_env", lambda: _provider(_response('{"ok":true}')))
    llm_agent.create_agent()
    assert calls == [{"dotenv_path": llm_agent.PROJECT_ROOT / ".env", "override": False}]
