"""Injectable providers. The default mock is deterministic and makes no network calls."""

import hashlib
import os
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .prompts import SYSTEM_PROMPT


class LLMProvider(Protocol):
    async def complete(self, prompt: str, *, seed: int) -> str: ...


class ProviderError(RuntimeError):
    """Sanitized provider failure; never includes response bodies or credentials."""


class MockProvider:
    async def complete(self, prompt: str, *, seed: int) -> str:
        digest = hashlib.sha256(f"{seed}:{prompt}".encode()).hexdigest()[:16]
        return f'```python\ndef solution():\n    return "mock-{digest}"\n```'


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    provider: Literal["mock", "http"] = "mock"
    base_url: str = "https://api.openai.com/v1"
    model: str = ""
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    temperature: float = Field(default=0.7, ge=0, le=2, allow_inf_nan=False)
    max_tokens: int = Field(default=1024, gt=0)

    @classmethod
    def from_env(cls) -> "ProviderConfig":
        return cls(
            provider=os.getenv("LLM_PROVIDER", "mock"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("MODEL_NAME", ""),
            api_key=SecretStr(os.getenv("MODEL_API_KEY", "")),
            timeout_seconds=os.getenv("LLM_TIMEOUT_SECONDS", "30"),
            temperature=os.getenv("LLM_TEMPERATURE", "0.7"),
            max_tokens=os.getenv("LLM_MAX_TOKENS", "1024"),
        )


class HTTPProvider:
    """OpenAI-compatible chat completions; one HTTP request per candidate, no retries.

    Caller owns an injected client's lifecycle. Otherwise each call closes its client.
    Remote seed support and reproducibility depend on the configured server.
    """

    def __init__(self, config: ProviderConfig, *, client: httpx.AsyncClient | None = None):
        if not config.model.strip() or not config.api_key.get_secret_value().strip():
            raise ValueError("HTTP provider requires a model and API key")
        url = httpx.URL(config.base_url)
        if url.scheme != "https" or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("base URL must be HTTPS without credentials, query, or fragment")
        self.config = config
        self.client = client

    async def complete(self, prompt: str, *, seed: int) -> str:
        try:
            if self.client is not None:
                return await self._request(self.client, prompt, seed)
            async with httpx.AsyncClient() as client:
                return await self._request(client, prompt, seed)
        except httpx.TimeoutException:
            raise ProviderError("provider_timeout") from None
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("provider_error") from None

    async def _request(self, client: httpx.AsyncClient, prompt: str, seed: int) -> str:
        response = await client.post(
            self.config.base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {self.config.api_key.get_secret_value()}"},
            json={"model": self.config.model, "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ], "seed": seed, "temperature": self.config.temperature,
                  "max_tokens": self.config.max_tokens},
            timeout=self.config.timeout_seconds,
            follow_redirects=False,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ProviderError("provider_incomplete")
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ProviderError("provider_invalid_response")
        return content


def create_provider(config: ProviderConfig | None = None) -> LLMProvider:
    config = config if config is not None else ProviderConfig.from_env()
    return MockProvider() if config.provider == "mock" else HTTPProvider(config)
