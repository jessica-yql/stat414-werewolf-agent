"""The model-calling layer for the example LLM agent.

An ``LLMProvider`` has one job: send chat messages and return a JSON object
that matches a given schema. Game logic never talks to a vendor API
directly, so adding another provider (Claude, Gemini, a local model) means
writing one class with ``complete_structured`` and choosing it in
``provider_from_env`` — nothing else changes.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Protocol

import httpx

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_GROQ_MAX_COMPLETION_TOKENS = 512
GROQ_STRICT_JSON_SCHEMA_MODELS = frozenset({"openai/gpt-oss-20b"})
_GROQ_RATE_LIMIT_HEADERS = (
    "retry-after",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
)
_logger = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """The model request failed or its reply wasn't a JSON object."""


class LLMProvider(Protocol):
    model: str

    def complete_structured(
        self, messages: list[dict], schema_name: str, schema: dict, *, timeout: float | None = None
    ) -> dict:
        """Return the model's answer as a dict matching ``schema``, or raise
        ``ProviderError``. ``timeout`` (seconds), when given, bounds this one
        request: a game with a clock (Pokémon) passes what's left of the
        decision's time. A provider without the parameter still works; the
        agent then only limits how many requests it makes.
        """
        ...


class OpenAIProvider:
    """OpenAI Chat Completions with strict structured output, over the
    starter's existing ``httpx`` dependency (no SDK).

    The API key only ever goes into the Authorization header — never into
    ``repr``, logs, or error messages (provider error bodies can echo parts
    of the key, so only the HTTP status is reported).
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"OpenAIProvider(model={self.model!r})"

    def complete_structured(
        self, messages: list[dict], schema_name: str, schema: dict, *, timeout: float | None = None
    ) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        # Only a game with a clock passes a timeout; otherwise the client's own applies.
        extra = {"timeout": timeout} if timeout is not None else {}
        try:
            response = self._http.post("/chat/completions", json=body, **extra)
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenAI request failed ({type(exc).__name__})") from None
        if response.status_code != 200:
            raise ProviderError(f"OpenAI request failed (HTTP {response.status_code})")
        try:
            message = response.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("OpenAI response had no message") from None
        if message.get("refusal"):
            raise ProviderError("the model refused to answer")
        try:
            data = json.loads(message.get("content") or "")
        except ValueError:
            raise ProviderError("the model's reply was not valid JSON") from None
        if not isinstance(data, dict):
            raise ProviderError("the model's reply was not a JSON object")
        return data


class ProviderRateLimitError(ProviderError):
    """A sanitized provider rate-limit response; callers should not retry immediately."""


class ProviderBadRequestError(ProviderError):
    """A sanitized HTTP 400 diagnostic from a provider."""


class GroqProvider:
    """Groq Chat Completions provider using the installed ``groq`` SDK.

    JSON Object mode works across a broader set of Groq models than strict
    JSON Schema mode. The requested schema is included in the prompt, then
    ``LLMAgent`` validates the parsed answer and retries/falls back as usual.
    The API key is only passed to the SDK client and is never included in
    representations or provider errors.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        max_completion_tokens: int = DEFAULT_GROQ_MAX_COMPLETION_TOKENS,
        reasoning_effort: str | None = None,
        client=None,
    ) -> None:
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set — configure it in the environment or project .env.")
        if not model:
            raise RuntimeError("GROQ_MODEL is not set — configure a supported Groq model in the environment or project .env.")
        if max_completion_tokens <= 0:
            raise ValueError("max_completion_tokens must be a positive integer")
        self.model = model
        self._max_completion_tokens = max_completion_tokens
        self._reasoning_effort = reasoning_effort
        if client is None:
            try:
                from groq import Groq
            except ImportError:
                raise RuntimeError("The optional 'groq' package is required; install the project with the 'groq' extra.") from None
            # LLMAgent owns the one retry and safe fallback; avoid nested SDK retries.
            self._client = Groq(api_key=api_key, timeout=timeout, max_retries=0)
        else:
            self._client = client

    def __repr__(self) -> str:
        return f"GroqProvider(model={self.model!r})"

    def complete_structured(
        self, messages: list[dict], schema_name: str, schema: dict, *, timeout: float | None = None
    ) -> dict:
        request_messages = [dict(message) for message in messages]
        strict_schema_mode = self.model in GROQ_STRICT_JSON_SCHEMA_MODELS
        if strict_schema_mode:
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        else:
            response_format = {"type": "json_object"}
            schema_prompt = (
                f"\n\nReturn only a JSON object named for this decision ({schema_name}) "
                f"that conforms to this JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}"
            )
            if request_messages:
                last = dict(request_messages[-1])
                last["content"] = f"{last.get('content') or ''}{schema_prompt}"
                request_messages[-1] = last
            else:
                request_messages.append({"role": "user", "content": schema_prompt.strip()})

        request: dict = {
            "model": self.model,
            "messages": request_messages,
            "response_format": response_format,
            "max_completion_tokens": self._max_completion_tokens,
        }
        if timeout is not None:
            request["timeout"] = timeout
        # Reasoning parameters differ across model families. Send one only
        # when the operator explicitly configured a compatible value.
        if self._reasoning_effort:
            request["reasoning_effort"] = self._reasoning_effort
        try:
            response = self._client.chat.completions.create(**request)
        except Exception as exc:  # SDK/API exceptions may include sensitive request details
            if _is_rate_limit_error(exc):
                details = _safe_rate_limit_details(exc)
                raise ProviderRateLimitError("Groq rate limit (HTTP 429)" + details) from None
            if _is_bad_request_error(exc):
                failure = _json_generation_diagnostic(exc)
                if failure is not None:
                    message = f"JSON generation validation failed; {failure}"
                else:
                    message = _safe_bad_request_message(exc, request_messages)
                raise ProviderBadRequestError(f"Groq request failed (HTTP 400): {message}") from None
            raise ProviderError(f"Groq request failed ({type(exc).__name__})") from None

        usage = _response_field(response, "usage")
        if usage is not None:
            counts = {
                name: _response_field(usage, name)
                for name in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
            if all(isinstance(value, int) and not isinstance(value, bool) for value in counts.values()):
                _logger.debug(
                    "Groq token usage prompt=%d completion=%d total=%d",
                    counts["prompt_tokens"], counts["completion_tokens"], counts["total_tokens"],
                )

        try:
            choices = response.get("choices") if isinstance(response, dict) else response.choices
            first = choices[0]
            message = first.get("message") if isinstance(first, dict) else first.message
            content = message.get("content") if isinstance(message, dict) else message.content
            refusal = message.get("refusal") if isinstance(message, dict) else getattr(message, "refusal", None)
        except (AttributeError, IndexError, KeyError, TypeError):
            raise ProviderError("Groq response had no assistant message") from None
        if refusal:
            raise ProviderError("the model refused to answer")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("Groq returned an empty assistant response")
        try:
            data = json.loads(content)
        except ValueError:
            raise ProviderError("the model's reply was not valid JSON") from None
        if not isinstance(data, dict):
            raise ProviderError("the model's reply was not a JSON object")
        return data


def _response_field(value, name: str):
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _is_rate_limit_error(exc: Exception) -> bool:
    return type(exc).__name__ == "RateLimitError" or getattr(exc, "status_code", None) == 429


def _is_bad_request_error(exc: Exception) -> bool:
    return type(exc).__name__ == "BadRequestError" or getattr(exc, "status_code", None) == 400


def _safe_bad_request_message(exc: Exception, request_messages: list[dict]) -> str:
    """Return a short error.message field with credentials and prompt text removed."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if not isinstance(message, str) or not message.strip():
        return "provider supplied no safe error message"

    text = message.strip()
    # A malformed-request response normally names a parameter, but defensively
    # redact prompt strings if the provider happens to echo any of them.
    for secret_or_prompt in sorted(_request_strings(request_messages), key=len, reverse=True):
        if len(secret_or_prompt) >= 8:
            text = text.replace(secret_or_prompt, "[request text omitted]")
    text = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [redacted]", text)
    text = re.sub(r"\b(?:gsk_|sk-)[A-Za-z0-9_-]{8,}\b", "[credential redacted]", text)
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    return text[:300] or "provider supplied no safe error message"


def _json_generation_diagnostic(exc: Exception) -> str | None:
    """Summarize failed_generation without exposing its generated contents."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None
    failed = error.get("failed_generation")
    if failed is None:
        message = error.get("message")
        if isinstance(message, str) and "failed to validate json" in message.lower():
            return "failed_generation=unavailable"
        return None
    if isinstance(failed, str):
        try:
            parsed = json.loads(failed)
        except json.JSONDecodeError as parse_error:
            end = len(failed.rstrip())
            kind = "incomplete_json" if parse_error.pos >= end else "invalid_json"
        else:
            kind = "valid_json_object" if isinstance(parsed, dict) else "valid_non_object_json"
        return f"failed_generation=string/{kind}/chars:{len(failed)}"
    if isinstance(failed, dict):
        return "failed_generation=object/structured_details"
    if isinstance(failed, list):
        return "failed_generation=array/structured_details"
    return f"failed_generation={type(failed).__name__}/unrecognized"


def _request_strings(request_messages: list[dict]) -> set[str]:
    """Collect request text values for exact-match redaction without logging them."""
    values: set[str] = set()

    def collect(value) -> None:
        if isinstance(value, str):
            values.add(value)
            # State is JSON nested in the user content; inspect its string
            # fields so an echoed role observation can be redacted too.
            try:
                parsed = json.loads(value)
            except (TypeError, ValueError):
                try:
                    parsed, _ = json.JSONDecoder().raw_decode(value.lstrip())
                except (TypeError, ValueError):
                    return
            if parsed != value:
                collect(parsed)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for item in request_messages:
        if isinstance(item, dict):
            collect(item.get("content"))
    return values


def _safe_rate_limit_details(exc: Exception) -> str:
    """Format only the allowlisted numeric/timing headers from an SDK error."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return ""
    items = []
    for name in _GROQ_RATE_LIMIT_HEADERS:
        value = headers.get(name)
        if value is None:
            continue
        # Header values are limited to short timing/count syntax; never dump
        # arbitrary values from an error response into logs.
        value = str(value).strip()
        if not value or len(value) > 64 or any(ch not in "0123456789.hms" for ch in value):
            continue
        items.append(f"{name}={value}")
    return "" if not items else " (" + ", ".join(items) + ")"


def provider_from_env() -> LLMProvider:
    """Build the configured provider (``LLM_PROVIDER=openai|groq``)."""
    provider_name = (os.environ.get("LLM_PROVIDER") or "openai").strip().lower()
    if provider_name == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set — configure it in the environment or project .env.")
        model = os.environ.get("GROQ_MODEL")
        if not model:
            raise RuntimeError("GROQ_MODEL is not set — configure a supported Groq model in the environment or project .env.")
        raw_tokens = os.environ.get("GROQ_MAX_COMPLETION_TOKENS")
        try:
            max_tokens = int(raw_tokens) if raw_tokens else DEFAULT_GROQ_MAX_COMPLETION_TOKENS
        except ValueError:
            raise RuntimeError("GROQ_MAX_COMPLETION_TOKENS must be a positive integer.") from None
        if max_tokens <= 0:
            raise RuntimeError("GROQ_MAX_COMPLETION_TOKENS must be a positive integer.")
        return GroqProvider(
            api_key,
            model,
            max_completion_tokens=max_tokens,
            reasoning_effort=os.environ.get("GROQ_REASONING_EFFORT") or None,
        )
    if provider_name != "openai":
        raise RuntimeError("LLM_PROVIDER must be 'openai' or 'groq'.")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set — add it to your environment or the starter's .env.")
    return OpenAIProvider(
        api_key,
        os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
        base_url=os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL,
    )
