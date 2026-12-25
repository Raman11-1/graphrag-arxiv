"""Google Gemini backend (free tier via Google AI Studio).

Talks to the Gemini REST API directly with httpx rather than through Google's
SDK: the surface we need is two request shapes, and plain HTTP keeps the
dependency footprint and the error shapes under our control.

* Endpoint: ``POST {BASE}/models/{model}:generateContent`` with the key in the
  ``x-goog-api-key`` header (works for both ``AIza...`` and ``AQ....`` keys).
* Structured output: ``generationConfig.responseMimeType = application/json``
  plus ``responseJsonSchema`` (full JSON Schema, so Pydantic's ``$defs`` /
  ``$ref`` output is accepted). If a model rejects the schema with a 400 we
  retry once with JSON mode only and the schema spelled out in the prompt.
* Usage: ``usageMetadata.promptTokenCount`` / ``candidatesTokenCount`` /
  ``thoughtsTokenCount``. Thinking tokens are billed as output, so they are
  counted as output here.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

# Module import, not `from ... import METER` -- see mistral_backend.py for why.
from graphrag.llm import meter as meter_module
from graphrag.llm.base import LLMError, LLMResponse, SchemaValidationError, Usage
from graphrag.llm.mistral_backend import MistralBackend
from graphrag.llm.rate_limit import TokenBucket, with_retry
from graphrag.logging import get_logger

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiHTTPError(LLMError):
    """A non-2xx response. Carries ``status_code`` and ``response`` so the
    shared retry logic recognises 429 / 5xx and honours Retry-After."""

    def __init__(self, status_code: int, message: str, response: httpx.Response) -> None:
        super().__init__(f"Gemini HTTP {status_code}: {message}")
        self.status_code = status_code
        self.response = response


def _usage_from(body: dict[str, Any]) -> Usage:
    u = body.get("usageMetadata") or {}
    return Usage(
        input_tokens=u.get("promptTokenCount", 0) or 0,
        output_tokens=(u.get("candidatesTokenCount", 0) or 0)
        + (u.get("thoughtsTokenCount", 0) or 0),
    )


def _text_from(body: dict[str, Any]) -> tuple[str, str | None]:
    """Concatenated answer text (thought parts excluded) and the finish reason."""
    candidates = body.get("candidates") or []
    if not candidates:
        feedback = body.get("promptFeedback") or {}
        reason = feedback.get("blockReason")
        if reason:
            raise LLMError(f"Gemini blocked the prompt: {reason}")
        return "", None
    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text, cand.get("finishReason")


class GeminiBackend:
    """LLMBackend over the Gemini API."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        rps: float = 0.25,
        max_attempts: int = 6,
        # Gemini occasionally stalls a request without answering; a shorter
        # timeout hands it to the retry loop instead of hanging for minutes.
        timeout_s: float = 60.0,
    ) -> None:
        if not api_key:
            raise LLMError(
                "GEMINI_API_KEY is not set. Create a free key at "
                "https://aistudio.google.com/apikey and add it to your .env file."
            )
        self._client = httpx.Client(
            base_url=BASE_URL,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            timeout=timeout_s,
        )
        self._bucket = TokenBucket(rate=rps)
        self._max_attempts = max_attempts

    # -- internals ------------------------------------------------------

    def _post(self, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.post(f"/models/{model}:generateContent", json=payload)
        if resp.status_code >= 400:
            try:
                message = resp.json().get("error", {}).get("message", resp.text)
            except ValueError:
                message = resp.text
            raise GeminiHTTPError(resp.status_code, message[:500], resp)
        return resp.json()

    def _call(self, payload: dict[str, Any], *, stage: str, model: str):
        """Throttle, budget-check, execute with retry, then record usage."""
        meter_module.METER.check_budget()
        self._bucket.acquire()

        def attempt() -> dict[str, Any]:
            try:
                return self._post(model, payload)
            except httpx.TimeoutException as exc:  # make it retryable
                raise TimeoutError(str(exc)) from exc
            except httpx.TransportError as exc:
                raise ConnectionError(str(exc)) from exc

        body = with_retry(attempt, max_attempts=self._max_attempts, label=f"gemini {stage}")
        usage = _usage_from(body)
        meter_module.METER.record(stage=stage, model=model, usage=usage)
        return body, usage

    @staticmethod
    def _payload(
        system: str, user: str, generation_config: dict[str, Any]
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": generation_config,
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        return payload

    # -- LLMBackend -----------------------------------------------------

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        max_tokens: int = 4096,
        temperature: float | None = None,
        stage: str = "complete",
        cache_key: str | None = None,  # accepted for interface parity; unused
    ) -> LLMResponse[BaseModel]:
        config: dict[str, Any] = {"maxOutputTokens": max_tokens}
        if temperature is not None:
            config["temperature"] = temperature

        body, usage = self._call(self._payload(system, user, config), stage=stage, model=model)
        text, _ = _text_from(body)
        return LLMResponse(text=text, usage=usage, model=model, raw=body)

    def parse(
        self,
        *,
        system: str,
        user: str,
        model: str,
        schema: type[T],
        max_tokens: int = 4096,
        stage: str = "parse",
        cache_key: str | None = None,  # accepted for interface parity; unused
    ) -> LLMResponse[T]:
        """Structured call validated against ``schema``."""
        json_schema = schema.model_json_schema()
        config: dict[str, Any] = {
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
            "responseJsonSchema": json_schema,
        }
        try:
            body, usage = self._call(
                self._payload(system, user, config), stage=stage, model=model
            )
        except GeminiHTTPError as exc:
            if exc.status_code != 400:
                raise
            # Schema rejected by this model: fall back to plain JSON mode with
            # the schema in the prompt, and let local validation enforce it.
            log.warning("gemini_schema_rejected", model=model, error=str(exc)[:200])
            config.pop("responseJsonSchema")
            user = (
                f"{user}\n\nRespond with a single JSON object that conforms to this "
                f"JSON Schema:\n{json.dumps(json_schema)}"
            )
            body, usage = self._call(
                self._payload(system, user, config), stage=stage, model=model
            )

        raw_text, finish = _text_from(body)
        if finish == "MAX_TOKENS":
            raise SchemaValidationError(
                f"{model} hit the {max_tokens}-token output limit and returned "
                f"truncated JSON ({len(raw_text)} chars). Raise max_tokens, or "
                f"reduce how much this window is asked to produce."
            )

        recovered = MistralBackend._recover(raw_text, schema)
        if recovered is not None:
            return LLMResponse(text=raw_text, usage=usage, model=model, parsed=recovered, raw=body)

        raise SchemaValidationError(
            f"{model} did not return valid {schema.__name__}. "
            f"First 300 chars of response: {raw_text[:300]!r}"
        )
