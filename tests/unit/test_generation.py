import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from assistant.contracts.models import ARMS, Example, GenerationRequest, Task
from assistant.generation import GenerationService, MockProvider, ProviderConfig, create_provider
from assistant.generation.extraction import ExtractionError, extract_candidate
from assistant.generation.prompts import build_prompt
from assistant.generation.providers import HTTPProvider, ProviderError


def request_for(arm):
    return GenerationRequest(
        task=Task(id="task", instruction="Write an identity function.", test_suite_id="trusted"),
        arm=arm, seed=17,
        examples=(Example(instruction="Return zero.", reference_code="def zero(): return 0"),)
        if arm.prompt_mode == "few_shot" else (),
    )


@pytest.mark.parametrize("arm", ARMS, ids=lambda arm: arm.id)
def test_all_strategies(arm):
    calls = []

    class RecordingMock(MockProvider):
        async def complete(self, prompt, *, seed):
            calls.append((prompt, seed))
            return await super().complete(prompt, seed=seed)

    ticks = iter([10.0, 12.5])
    request = request_for(arm)
    batch = asyncio.run(GenerationService(RecordingMock(), clock=lambda: next(ticks)).generate(request))
    assert batch.arm_id == arm.id
    assert batch.task_id == request.task.id
    assert len(batch.candidates) == arm.sample_count
    assert len({c.id for c in batch.candidates}) == arm.sample_count
    assert batch.error is None
    assert batch.duration_seconds == 2.5
    assert [seed for _, seed in calls] == list(range(17, 17 + arm.sample_count))
    prompt = json.loads(calls[0][0])
    assert len(prompt["examples"]) == (1 if arm.prompt_mode == "few_shot" else 0)
    assert "test_suite_id" not in calls[0][0]
    repeat = asyncio.run(GenerationService(MockProvider()).generate(request))
    assert [c.source_code for c in batch.candidates] == [c.source_code for c in repeat.candidates]


@pytest.mark.parametrize("arm", ARMS, ids=lambda arm: arm.id)
def test_example_validation(arm):
    payload = request_for(arm).model_dump()
    payload["examples"] = () if arm.prompt_mode == "few_shot" else [
        {"instruction": "x", "reference_code": "x = 1"}]
    with pytest.raises(ValidationError):
        GenerationRequest(**payload)


@pytest.mark.parametrize("source", ["x = 1", "```python\nx = 1\n```", "Text\n```py\nx = 1\n```"])
def test_extract(source):
    assert extract_candidate(source) == "x = 1"


@pytest.mark.parametrize("source", ["", "# comment", "not python!", "```python\nx=1", "```js\nx=1\n```",
                                        "```python\nx=1\n```\n```python\nx=2\n```"])
def test_invalid_extraction(source):
    with pytest.raises(ExtractionError):
        extract_candidate(source)


def test_partial_failures_are_sanitized_and_remaining_samples_attempted():
    class FailingProvider:
        async def complete(self, prompt, *, seed):
            if seed == 17:
                raise RuntimeError("secret credential and private prompt")
            if seed == 18:
                return "invalid python!"
            return "x = 1"

    batch = asyncio.run(GenerationService(FailingProvider()).generate(request_for(ARMS[1])))
    assert len(batch.candidates) == 1
    assert batch.candidates[0].id.endswith(":3")
    assert batch.error == "sample_1:provider_error;sample_2:invalid_candidate"
    assert "secret" not in batch.model_dump_json()


def test_all_failures_and_timeout():
    class TimeoutProvider:
        async def complete(self, prompt, *, seed):
            raise TimeoutError("sensitive")

    batch = asyncio.run(GenerationService(TimeoutProvider()).generate(request_for(ARMS[0])))
    assert not batch.candidates
    assert batch.error == "sample_1:provider_timeout"


@pytest.mark.parametrize("code,expected", [
    ("provider_timeout", "provider_timeout"),
    ("provider_incomplete", "provider_incomplete"),
    ("private details", "provider_error"),
])
def test_provider_error_codes(code, expected):
    class ErrorProvider:
        async def complete(self, prompt, *, seed):
            raise ProviderError(code)

    batch = asyncio.run(GenerationService(ErrorProvider()).generate(request_for(ARMS[0])))
    assert batch.error == f"sample_1:{expected}"


def test_cancellation_propagates():
    class CancelledProvider:
        async def complete(self, prompt, *, seed):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(GenerationService(CancelledProvider()).generate(request_for(ARMS[0])))


def test_mock_configuration(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    assert isinstance(create_provider(), MockProvider)
    assert isinstance(create_provider(ProviderConfig()), MockProvider)
    prompt = build_prompt(request_for(ARMS[0]))
    assert asyncio.run(MockProvider().complete(prompt, seed=1)) != asyncio.run(MockProvider().complete(prompt, seed=2))


def config(**kwargs):
    return ProviderConfig(provider="http", model="test-model", api_key=SecretStr("test-placeholder"), **kwargs)


def test_http_request_uses_mock_transport():
    def handler(request):
        body = json.loads(request.content)
        assert request.url == "https://api.openai.com/v1/chat/completions"
        assert body["model"] == "test-model"
        assert body["seed"] == 17
        assert body["messages"][1]["content"] == "task prompt"
        assert request.headers["Authorization"] == "Bearer test-placeholder"
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "x=1"}}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await HTTPProvider(config(), client=client).complete("task prompt", seed=17)

    assert asyncio.run(run()) == "x=1"


@pytest.mark.parametrize("case", ["timeout", "status", "json", "shape", "truncated", "null"])
def test_http_errors_sanitized(case):
    def handler(request):
        if case == "timeout":
            raise httpx.ReadTimeout("private", request=request)
        if case == "status":
            return httpx.Response(401, text="private")
        if case == "json":
            return httpx.Response(200, text="private")
        if case == "shape":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"choices": [{"finish_reason": "length" if case == "truncated" else "stop",
                                                       "message": {"content": None}}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await HTTPProvider(config(), client=client).complete("prompt", seed=1)

    with pytest.raises(ProviderError) as error:
        asyncio.run(run())
    assert "private" not in str(error.value)


def test_http_requires_explicit_credentials_and_safe_url():
    with pytest.raises(ValueError):
        create_provider(ProviderConfig(provider="http"))
    with pytest.raises(ValueError):
        HTTPProvider(config(base_url="http://example.com"))
    assert "test-placeholder" not in repr(config())
