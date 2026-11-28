import pytest

from assistant.contracts.models import Candidate, GenerationBatch, TestResult as Result
from assistant.testing import BestCandidateReward, InfrastructureFailure


def batch(count=2):
    return GenerationBatch(id="batch", task_id="task", arm_id="zero_shot_3",
                           candidates=tuple(Candidate(id=str(i), task_id="task", arm_id="zero_shot_3",
                                                      source_code="unused") for i in range(count)),
                           duration_seconds=1)


def result(identifier="0", status="completed", passed=1, failed=1, errors=0):
    return Result(candidate_id=identifier, status=status, passed=passed, failed=failed,
                  errors=errors, total=passed + failed + errors, duration_seconds=0.5)


def test_best_candidate_not_average_and_missing_slots():
    reward = BestCandidateReward(time_penalty=0.1, normalization_seconds=10).calculate(
        batch(), [result(), result("1", passed=2, failed=0)], 3, elapsed_seconds=2)
    assert reward.candidate_rewards == (0.5, 1, 0)
    assert reward.raw_value == pytest.approx(0.8)
    assert reward.value == pytest.approx(0.9)
    assert reward.batch_id == "batch"
    assert reward.elapsed_seconds == 2


@pytest.mark.parametrize("elapsed,raw,normalized", [(1, 0, 0.5), (2, -1, 0), (20, -19, 0)])
def test_fixed_normalization_and_clipping(elapsed, raw, normalized):
    reward = BestCandidateReward(1, 1).calculate(
        batch(1), [result(passed=1, failed=0)], 3, elapsed_seconds=elapsed)
    assert reward.raw_value == raw
    assert reward.value == normalized


def test_zero_penalty_and_test_errors():
    reward = BestCandidateReward(0).calculate(
        batch(1), [result(passed=1, failed=0, errors=3)], 3, elapsed_seconds=100)
    assert reward.value == reward.raw_value == 0.25


@pytest.mark.parametrize("status", ["timeout", "execution_error", "completed"])
def test_failed_or_empty_run_fraction_is_zero(status):
    reward = BestCandidateReward(0).calculate(
        batch(1), [result(status=status, passed=0, failed=0)], 3, elapsed_seconds=1)
    assert reward.candidate_rewards == (0, 0, 0)
    assert reward.value == 0


def test_all_generation_failures_still_cost_time():
    reward = BestCandidateReward(0.1, 10).calculate(batch(0), [], 3, elapsed_seconds=2)
    assert reward.raw_value == pytest.approx(-0.2)
    assert reward.value == pytest.approx(0.4)


def test_elapsed_must_include_individual_test_duration():
    slow = result().model_copy(update={"duration_seconds": 10})
    with pytest.raises(ValueError):
        BestCandidateReward().calculate(batch(1), [slow], 3, elapsed_seconds=2)


def test_infrastructure_failure_aborts_reward():
    with pytest.raises(InfrastructureFailure):
        BestCandidateReward().calculate(batch(1), [result(status="infrastructure_error")], 3, elapsed_seconds=2)


@pytest.mark.parametrize("results", [[], [result(), result()], [result("other")]])
def test_missing_duplicate_or_unrelated_result_rejected(results):
    with pytest.raises(ValueError):
        BestCandidateReward().calculate(batch(1), results, 3, elapsed_seconds=1)


@pytest.mark.parametrize("count", [1, 2, 5, True, "3"])
def test_requested_count_must_match_arm(count):
    with pytest.raises(ValueError):
        BestCandidateReward().calculate(batch(0), [], count, elapsed_seconds=1)


@pytest.mark.parametrize("elapsed", [-1, 0.5, float("nan"), float("inf"), True, "1"])
def test_invalid_elapsed(elapsed):
    with pytest.raises(ValueError):
        BestCandidateReward().calculate(batch(0), [], 3, elapsed_seconds=elapsed)


@pytest.mark.parametrize("kwargs", [dict(time_penalty=-1), dict(time_penalty=float("nan")),
                                     dict(time_penalty=True), dict(normalization_seconds=0),
                                     dict(normalization_seconds=float("inf")),
                                     dict(time_penalty=1e308, normalization_seconds=1e308)])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BestCandidateReward(**kwargs)
