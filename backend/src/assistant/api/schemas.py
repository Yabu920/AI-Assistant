"""Public HTTP schemas. No provider credentials, test cases, or server paths."""

from typing import Annotated, Literal

from pydantic import Field

from assistant.contracts.models import Arm, ArmStats, BatchReward, Candidate, Contract, Fraction, Seconds, TestResult


class ErrorDetail(Contract):
    code: str
    message: str
    request_id: str


class ErrorResponse(Contract):
    error: ErrorDetail


class TaskOption(Contract):
    id: str
    instruction: str
    language: Literal["python"] = "python"
    split: Literal["demonstration", "development", "test"]
    updates_learner: bool


class TaskList(Contract):
    tasks: tuple[TaskOption, ...]


class GenerateInput(Contract):
    task_id: Annotated[str, Field(min_length=1, max_length=100)]
    seed: Annotated[int, Field(ge=0, le=2**31-1, strict=True)] = 42


class CandidateView(Contract):
    candidate: Candidate
    test_result: TestResult
    pass_fraction: Fraction


class GenerateResponse(Contract):
    request_id: str
    batch_id: str
    task_id: str
    arm: Arm
    mode: Literal["measured"] = "measured"
    provider: Literal["mock", "http"]
    model_name: str
    candidates: tuple[CandidateView, ...]
    selected_candidate_id: str | None
    reward: BatchReward
    generation_error: str | None
    learner_updated: bool
    replayed: bool = False


class ArmView(ArmStats):
    arm: Arm
    ucb_score: float | None


class HistoryPoint(Contract):
    batch_id: str
    arm_id: str
    reward: Fraction
    raw_reward: float
    elapsed_seconds: Seconds


class LearnerResponse(Contract):
    mode: Literal["measured"] = "measured"
    arms: tuple[ArmView, ...]
    total_pulls: int
    history: tuple[HistoryPoint, ...]


class HealthResponse(Contract):
    status: Literal["ok"] = "ok"
    sandbox_available: bool
    provider: Literal["mock", "http"]
    model_name: str
    generation_enabled: bool
    time_penalty: Seconds
    normalization_seconds: Seconds


class EvaluationSource(Contract):
    id: str
    label: str
    mode: Literal["simulated", "measured"]
    provider: str
    model_name: str
    seeds: tuple[int, ...]
    task_count: int


class SourceList(Contract):
    sources: tuple[EvaluationSource, ...]


class EvaluateInput(Contract):
    source_id: Annotated[str, Field(min_length=1, max_length=100)]
    train_rounds: Annotated[int, Field(ge=6, le=240, strict=True)] = 120


class MetricSummary(Contract):
    phase: str
    policy: str
    metric: str
    mean: float
    std: float
    n_seeds: int


class CurvePoint(Contract):
    policy: str
    round: int
    mean: float
    std: float


class FrequencyPoint(Contract):
    policy: str
    arm_id: str
    mean: Fraction
    std: float


class EvaluationResponse(Contract):
    id: str
    source: EvaluationSource
    train_rounds: int
    summary: tuple[MetricSummary, ...]
    curves: tuple[CurvePoint, ...]
    frequencies: tuple[FrequencyPoint, ...]
    notes: tuple[str, ...]
