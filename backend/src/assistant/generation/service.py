"""Generate candidates for any of the six arms; never execute generated source."""

from time import perf_counter
from typing import Callable
from uuid import uuid4

from assistant.contracts.models import Candidate, GenerationBatch, GenerationRequest

from .extraction import ExtractionError, extract_candidate
from .prompts import build_prompt
from .providers import LLMProvider, ProviderError


class GenerationService:
    def __init__(self, provider: LLMProvider, *, clock: Callable[[], float] = perf_counter):
        self.provider = provider
        self.clock = clock

    async def generate(self, request: GenerationRequest) -> GenerationBatch:
        started = self.clock()
        batch_id = str(uuid4())
        prompt = build_prompt(request)
        candidates = []
        errors = []
        for index in range(request.arm.sample_count):
            try:
                response = await self.provider.complete(prompt, seed=request.seed + index)
                source = extract_candidate(response)
            except ExtractionError:
                errors.append(f"sample_{index + 1}:invalid_candidate")
            except ProviderError as exc:
                code = str(exc)
                if code not in {"provider_timeout", "provider_error", "provider_incomplete", "provider_invalid_response"}:
                    code = "provider_error"
                errors.append(f"sample_{index + 1}:{code}")
            except TimeoutError:
                errors.append(f"sample_{index + 1}:provider_timeout")
            except Exception:
                # Never expose provider exception text (may contain secrets/prompts).
                # Cancellation inherits BaseException and is intentionally propagated.
                errors.append(f"sample_{index + 1}:provider_error")
            else:
                candidates.append(Candidate(
                    id=f"{batch_id}:{index + 1}", task_id=request.task.id,
                    arm_id=request.arm.id, source_code=source,
                ))
        return GenerationBatch(
            id=batch_id, task_id=request.task.id, arm_id=request.arm.id,
            candidates=tuple(candidates), duration_seconds=max(0, self.clock() - started),
            error=";".join(errors) or None,
        )
