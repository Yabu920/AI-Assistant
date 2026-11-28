"""Pure reward calculation; no testing, generation, or learner dependencies."""

from math import isfinite
from numbers import Real
from typing import Sequence

from assistant.contracts.models import ARMS, BatchReward, GenerationBatch, TestResult


class InfrastructureFailure(RuntimeError):
    """Abort the batch without a learner update."""


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and nonnegative")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite and nonnegative") from None
    if not isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


class BestCandidateReward:
    def __init__(self, time_penalty: float = 0.01, normalization_seconds: float = 60):
        self.time_penalty = _number(time_penalty, "time_penalty")
        self.normalization_seconds = _number(normalization_seconds, "normalization_seconds")
        bound = self.time_penalty * self.normalization_seconds
        if self.normalization_seconds == 0 or not isfinite(1 + bound):
            raise ValueError("normalization horizon must be positive with finite bounds")

    def calculate(
        self, batch: GenerationBatch, results: Sequence[TestResult], requested_count: int,
        *, elapsed_seconds: float,
    ) -> BatchReward:
        elapsed = _number(elapsed_seconds, "elapsed_seconds")
        count = next(arm.sample_count for arm in ARMS if arm.id == batch.arm_id)
        if type(requested_count) is not int or requested_count != count:
            raise ValueError("requested_count must match the batch arm")
        ids = {candidate.id for candidate in batch.candidates}
        result_ids = [result.candidate_id for result in results]
        if len(result_ids) != len(set(result_ids)) or set(result_ids) != ids:
            raise ValueError("require exactly one result for every generated candidate")
        if elapsed < max([batch.duration_seconds, *(result.duration_seconds for result in results)]):
            raise ValueError("elapsed time cannot exclude generation or testing time")
        if any(result.status == "infrastructure_error" for result in results):
            raise InfrastructureFailure("sandbox infrastructure failed; do not update learner")
        by_id = {result.candidate_id: result for result in results}
        fractions = tuple(
            result.passed / result.total if result.status == "completed" and result.total else 0.0
            for result in (by_id[c.id] for c in batch.candidates)
        ) + (0.0,) * (requested_count - len(batch.candidates))
        raw = max(fractions, default=0.0) - self.time_penalty * elapsed
        if not isfinite(raw):
            raise ValueError("raw reward overflow")
        lower = -self.time_penalty * self.normalization_seconds
        value = (min(1.0, max(lower, raw)) - lower) / (1.0 - lower)
        return BatchReward(batch_id=batch.id, arm_id=batch.arm_id, value=value,
                           raw_value=raw, candidate_rewards=fractions, elapsed_seconds=elapsed)
