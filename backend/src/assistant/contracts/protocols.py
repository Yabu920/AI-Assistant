"""Module boundaries only; concrete learner/testing/evaluation are deferred."""

from pathlib import Path
from typing import Mapping, Protocol, Sequence

from .models import (
    Arm, ArmStats, BatchReward, Candidate, EvaluationRecord, GenerationBatch,
    GenerationRequest, Task, TestResult,
)


class CodeGenerator(Protocol):
    async def generate(self, request: GenerationRequest) -> GenerationBatch: ...


class Bandit(Protocol):
    def select_arm(self) -> Arm: ...
    def update(self, arm_id: str, reward: float) -> None: ...
    def snapshot(self) -> Sequence[ArmStats]: ...


class SandboxRunner(Protocol):
    async def run(self, candidate: Candidate, test_suite_id: str) -> TestResult: ...


class RewardCalculator(Protocol):
    def calculate(
        self, batch: GenerationBatch, results: Sequence[TestResult],
        requested_count: int, *, elapsed_seconds: float,
    ) -> BatchReward: ...


class Evaluator(Protocol):
    def run(
        self, tasks: Sequence[Task], policy: Bandit, configuration: Mapping[str, object],
    ) -> Sequence[EvaluationRecord]: ...


class Plotter(Protocol):
    def render(self, records: Sequence[EvaluationRecord], output_directory: Path) -> Sequence[Path]: ...
