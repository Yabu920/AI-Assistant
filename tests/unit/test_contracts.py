import pytest
from pydantic import ValidationError

from assistant.contracts.models import (
    ARMS, Arm, ArmStats, BatchReward, Candidate, GenerationBatch, TestResult as Result,
)


def test_arm_order_and_validation():
    assert [a.id for a in ARMS] == [f"{mode}_{n}" for mode in ("zero_shot", "few_shot") for n in (1, 3, 5)]
    with pytest.raises(ValidationError):
        Arm(id="wrong", prompt_mode="zero_shot", sample_count=1)


@pytest.mark.parametrize("value", [-1, 1.1, float("nan"), float("inf")])
def test_rewards_bounded(value):
    with pytest.raises(ValidationError):
        ArmStats(arm_id="zero_shot_1", mean_reward=value)


def test_raw_reward_can_be_negative():
    reward = BatchReward(batch_id="b", arm_id="zero_shot_1", value=0.2, raw_value=-2,
                         elapsed_seconds=3, candidate_rewards=(0.5,))
    assert reward.raw_value == -2


def test_test_counts():
    with pytest.raises(ValidationError):
        Result(candidate_id="c", status="completed", passed=1, failed=1, errors=0,
               total=1, duration_seconds=1)


@pytest.mark.parametrize("case", ["duplicate", "count", "task", "duration"])
def test_batch_validation(case):
    candidate = Candidate(id="c", task_id="task", arm_id="zero_shot_1", source_code="x=1")
    payload = dict(id="b", task_id="task", arm_id="zero_shot_1", candidates=(candidate,), duration_seconds=1)
    if case in ("duplicate", "count"):
        payload["candidates"] = (candidate, candidate if case == "duplicate" else candidate.model_copy(update={"id": "d"}))
    if case == "task":
        payload["task_id"] = "other"
    if case == "duration":
        payload["duration_seconds"] = float("inf")
    with pytest.raises(ValidationError):
        GenerationBatch(**payload)
