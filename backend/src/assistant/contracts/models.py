"""Validated shared data contracts; independent of concrete modules."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

Seconds = Annotated[FiniteFloat, Field(ge=0)]
Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]
Identifier = Annotated[str, Field(min_length=1)]
PromptMode = Literal["zero_shot", "few_shot"]
SampleCount = Literal[1, 3, 5]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Arm(Contract):
    id: Identifier
    prompt_mode: PromptMode
    sample_count: SampleCount

    @model_validator(mode="after")
    def canonical_id(self) -> "Arm":
        if self.id != f"{self.prompt_mode}_{self.sample_count}":
            raise ValueError("arm ID must match mode and sample count")
        return self


ARMS = tuple(
    Arm(id=f"{mode}_{count}", prompt_mode=mode, sample_count=count)
    for mode in ("zero_shot", "few_shot")
    for count in (1, 3, 5)
)


class Example(Contract):
    instruction: Identifier
    reference_code: Identifier


class Task(Contract):
    id: Identifier
    instruction: Identifier
    language: Literal["python"] = "python"
    test_suite_id: Identifier


class GenerationRequest(Contract):
    task: Task
    arm: Arm
    examples: tuple[Example, ...] = ()
    seed: Annotated[int, Field(ge=0, strict=True)] = 0

    @model_validator(mode="after")
    def appropriate_examples(self) -> "GenerationRequest":
        if (self.arm.prompt_mode == "few_shot") != bool(self.examples):
            raise ValueError("few-shot requires examples; zero-shot forbids examples")
        return self


class Candidate(Contract):
    id: Identifier
    task_id: Identifier
    arm_id: Identifier
    source_code: Identifier


class GenerationBatch(Contract):
    id: Identifier
    task_id: Identifier
    arm_id: Identifier
    candidates: tuple[Candidate, ...]
    duration_seconds: Seconds
    error: str | None = None

    @model_validator(mode="after")
    def consistent_candidates(self) -> "GenerationBatch":
        arms = {arm.id: arm for arm in ARMS}
        if self.arm_id not in arms:
            raise ValueError("unknown arm")
        if len(self.candidates) > arms[self.arm_id].sample_count:
            raise ValueError("too many candidates")
        if len({c.id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate candidate IDs")
        if any(c.task_id != self.task_id or c.arm_id != self.arm_id for c in self.candidates):
            raise ValueError("candidate belongs to another task or arm")
        return self


class TestResult(Contract):
    candidate_id: Identifier
    status: Literal["completed", "timeout", "execution_error", "infrastructure_error"]
    passed: Annotated[int, Field(ge=0, strict=True)]
    failed: Annotated[int, Field(ge=0, strict=True)]
    errors: Annotated[int, Field(ge=0, strict=True)]
    total: Annotated[int, Field(ge=0, strict=True)]
    duration_seconds: Seconds

    @model_validator(mode="after")
    def consistent_counts(self) -> "TestResult":
        if self.passed + self.failed + self.errors != self.total:
            raise ValueError("test counts must sum to total")
        return self


class BatchReward(Contract):
    batch_id: Identifier
    arm_id: Identifier
    value: Fraction  # Bounded reward supplied to UCB.
    raw_value: FiniteFloat  # best pass fraction - time_penalty * elapsed_seconds
    candidate_rewards: tuple[Fraction, ...]
    elapsed_seconds: Seconds


class ArmStats(Contract):
    arm_id: Identifier
    pulls: Annotated[int, Field(ge=0, strict=True)] = 0
    mean_reward: Fraction = 0


class EvaluationRecord(Contract):
    run_id: Identifier
    task_id: Identifier
    policy: Identifier
    seed: int
    arm_id: Identifier
    batch: GenerationBatch
    test_results: tuple[TestResult, ...]
    reward: BatchReward
    model_name: Identifier
    configuration: dict[str, JsonValue]
