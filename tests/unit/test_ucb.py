from math import inf, log, sqrt

import pytest
from pydantic import ValidationError

from assistant.contracts.models import ARMS
from assistant.contracts.protocols import Bandit
from assistant.learner import UCBLearner


def explore(learner, reward=0.5):
    for arm in ARMS:
        assert learner.select_arm() == arm
        learner.update(arm.id, reward)


def test_initial_exploration_is_stable_and_selection_is_read_only():
    learner: Bandit = UCBLearner()
    assert learner.snapshot() == UCBLearner().snapshot()
    assert learner.select_arm() == learner.select_arm() == ARMS[0]
    assert learner.scores() == {arm.id: inf for arm in ARMS}
    assert learner.total_pulls == 0
    explore(learner)
    assert learner.total_pulls == 6
    assert all(s.pulls == 1 and s.mean_reward == 0.5 for s in learner.snapshot())


@pytest.mark.parametrize("coefficient", [0, 0.25, sqrt(2), 4])
def test_ucb_scores_and_ties(coefficient):
    learner = UCBLearner(exploration_coefficient=coefficient)
    explore(learner)
    expected = 0.5 + coefficient * sqrt(log(6))
    assert learner.scores() == pytest.approx({arm.id: expected for arm in ARMS})
    assert learner.select_arm() == ARMS[0]
    learner.update(ARMS[0].id, 0.5)
    assert learner.scores()[ARMS[0].id] == pytest.approx(0.5 + coefficient * sqrt(log(7) / 2))
    assert learner.select_arm() == ARMS[0 if coefficient == 0 else 1]


def test_incremental_mean_and_independent_statistics():
    learner = UCBLearner()
    for reward in (0, 1, 0.25, 0.75):
        learner.update(ARMS[3].id, reward)
    snapshot = learner.snapshot()
    assert snapshot[3].pulls == 4
    assert snapshot[3].mean_reward == pytest.approx(0.5)
    assert all(s.pulls == 0 for i, s in enumerate(snapshot) if i != 3)
    assert learner.total_pulls == 4
    assert learner.select_arm() == ARMS[0]


def test_greedy_coefficient_still_explores_then_exploits():
    learner = UCBLearner(0)
    for index, arm in enumerate(ARMS):
        assert learner.select_arm() == arm
        learner.update(arm.id, index / 5)
    assert learner.select_arm() == ARMS[-1]


def test_converges_to_known_best_arm_with_deterministic_rewards():
    learner = UCBLearner()
    rewards = dict(zip((arm.id for arm in ARMS), (0.1, 0.2, 0.3, 0.4, 0.5, 0.95)))
    for _ in range(5000):
        arm = learner.select_arm()
        learner.update(arm.id, rewards[arm.id])
    stats = learner.snapshot()
    assert learner.total_pulls == 5000
    assert stats[-1].pulls > 0.9 * learner.total_pulls
    assert all(s.pulls > 1 for s in stats)  # Exploration continues beyond initialization.
    assert [s.mean_reward for s in stats] == pytest.approx(list(rewards.values()))


@pytest.mark.parametrize("reward", [-0.001, 1.001, float("nan"), float("inf"), -float("inf"),
                                   True, False, "0.5", None, complex(0.5), 10**1000])
def test_invalid_rewards_leave_state_unchanged(reward):
    learner = UCBLearner()
    explore(learner)
    before = learner.snapshot()
    with pytest.raises(ValueError):
        learner.update(ARMS[0].id, reward)
    assert learner.snapshot() == before
    assert learner.total_pulls == 6


@pytest.mark.parametrize("arm_id", ["unknown", "", None, [], 1])
def test_unknown_arm_rejected(arm_id):
    learner = UCBLearner()
    with pytest.raises(ValueError, match="unknown arm"):
        learner.update(arm_id, 0.5)
    assert learner.total_pulls == 0


@pytest.mark.parametrize("coefficient", [-1, float("nan"), float("inf"), -float("inf"),
                                        True, "1.0", None, 10**1000])
def test_invalid_exploration_coefficient(coefficient):
    with pytest.raises(ValueError):
        UCBLearner(coefficient)


def test_snapshot_and_scores_cannot_mutate_learner():
    learner = UCBLearner()
    snapshot = learner.snapshot()
    with pytest.raises(ValidationError):
        snapshot[0].pulls = 99
    snapshot.clear()
    scores = learner.scores()
    scores.clear()
    assert len(learner.snapshot()) == len(learner.scores()) == 6
    old_snapshot = learner.snapshot()
    learner.update(ARMS[0].id, 1)
    assert old_snapshot[0].pulls == 0


def test_reset_restores_initial_state_and_retains_configuration():
    learner = UCBLearner(0.4)
    explore(learner)
    learner.reset()
    assert learner.total_pulls == 0
    assert learner.exploration_coefficient == 0.4
    assert learner.snapshot() == UCBLearner().snapshot()
    explore(learner)


def test_instances_have_independent_state():
    learner = UCBLearner()
    other = UCBLearner()
    learner.update(ARMS[0].id, 1)
    assert other.total_pulls == 0
