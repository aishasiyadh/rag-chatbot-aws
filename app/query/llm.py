"""One small interface over two free LLM providers.

Both are called with plain HTTPS requests (no vendor SDKs), which keeps the
Lambda package small and makes the switch a single LLM_PROVIDER setting.
Rate-limit (429) and temporary server errors are retried with backoff, since
free tiers hit their per-minute limits quickly. If the model is still
overloaded or too slow, FallbackLLM switches to a second model, which has its
own quota and is often less busy.
"""

from __future__ import annotations

import time
from typing import Protocol

import requests

from app.common.config import Settings

RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """retryable=True means another model might succeed (overload, timeout,
    rate limit); False means the request itself is wrong (bad key or model)."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class LLM(Protocol):
    name: str
    last_model: str | None

    def generate(self, system: str, user: str) -> str: ...


class _HttpLLM:
    url: str
    name: str

    def __init__(self, api_key: str, model: str, session: requests.Session | None = None,
                 timeout: float = 60, max_attempts: int = 4, base_delay: float = 2.0):
        if not api_key or not model:
            raise LLMError(f"{type(self).__name__} needs an API key and a model name; check .env")
        self.api_key, self.model = api_key, model
        self.session = session or requests.Session()
        self.timeout, self.max_attempts, self.base_delay = timeout, max_attempts, base_delay
        self.last_model: str | None = None

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self.session.post(url, headers=headers, json=body, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                # A slow model rarely gets faster on retry; let the fallback take over.
                raise LLMError(f"{self.name} ({self.model}) did not respond: "
                               f"{type(exc).__name__}", retryable=True) from None
            if resp.status_code == 200:
                self.last_model = self.model
                return resp.json()
            if resp.status_code in RETRY_STATUS and attempt < self.max_attempts:
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else self.base_delay * 2 ** (attempt - 1)
                time.sleep(delay)
                continue
            # Never include headers in the error: they carry the API key.
            raise LLMError(f"{self.name} ({self.model}) returned HTTP {resp.status_code}: "
                           f"{resp.text[:300]}", retryable=resp.status_code in RETRY_STATUS)
        raise LLMError(f"{self.name}: retries exhausted", retryable=True)


class GeminiLLM(_HttpLLM):
    name = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def generate(self, system: str, user: str) -> str:
        data = self._post(
            f"{self.base_url}/{self.model}:generateContent",
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            body={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0},
            },
        )
        candidates = data.get("candidates") or []
        if not candidates:
            reason = data.get("promptFeedback", {}).get("blockReason", "no candidates")
            raise LLMError(f"gemini returned no answer ({reason})")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            raise LLMError(f"gemini returned an empty answer ({candidates[0].get('finishReason')})")
        return text


class OpenRouterLLM(_HttpLLM):
    name = "openrouter"
    url = "https://openrouter.ai/api/v1/chat/completions"

    def generate(self, system: str, user: str) -> str:
        data = self._post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            body={
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
            },
        )
        try:
            text = (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError) as exc:
            raise LLMError(f"openrouter returned an unexpected response: {str(data)[:300]}") from exc
        if not text:
            raise LLMError("openrouter returned an empty answer")
        return text


class FallbackLLM:
    """Try the primary model; on overload, rate limit or timeout use the fallback."""

    def __init__(self, primary: LLM, fallback: LLM):
        self.primary, self.fallback = primary, fallback
        self.name = f"{primary.name} with fallback"
        self.last_model: str | None = None

    def generate(self, system: str, user: str) -> str:
        try:
            text = self.primary.generate(system, user)
            self.last_model = self.primary.last_model
        except LLMError as exc:
            if not exc.retryable:
                raise
            text = self.fallback.generate(system, user)
            self.last_model = self.fallback.last_model
        return text


def make_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "gemini":
        primary = GeminiLLM(settings.gemini_api_key, settings.gemini_model)
        if settings.gemini_fallback_model:
            return FallbackLLM(primary, GeminiLLM(settings.gemini_api_key,
                                                  settings.gemini_fallback_model))
        return primary
    if settings.llm_provider == "openrouter":
        return OpenRouterLLM(settings.openrouter_api_key, settings.openrouter_model)
    raise LLMError(f"Unknown LLM_PROVIDER {settings.llm_provider!r}; use gemini or openrouter")
