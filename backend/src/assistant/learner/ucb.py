"""In-memory UCB learner over the six shared generation arms."""

from math import inf, isfinite, log, sqrt
from numbers import Real

from assistant.contracts.models import ARMS, Arm, ArmStats


def _finite_number(value: float, name: str) -> float:
    # Do not silently accept booleans or numeric strings at the learner boundary.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite real number") from None
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


class UCBLearner:
    """Implements Bandit with deterministic selection and normalized rewards.

    Selection is read-only. Call update once per completed batch before selecting
    again for sequential exploration. Batch deduplication belongs to the caller.
    Instances are intended for one sequential owner, without concurrent mutation.
    """

    def __init__(self, exploration_coefficient: float = sqrt(2)) -> None:
        coefficient = _finite_number(exploration_coefficient, "exploration_coefficient")
        if coefficient < 0:
            raise ValueError("exploration_coefficient must be nonnegative")
        self._exploration_coefficient = coefficient
        self._stats: dict[str, ArmStats] = {}
        self.reset()

    @property
    def exploration_coefficient(self) -> float:
        return self._exploration_coefficient

    @property
    def total_pulls(self) -> int:
        return sum(stats.pulls for stats in self._stats.values())

    def scores(self) -> dict[str, float]:
        """Return a detached score mapping in stable arm order; untried is +inf."""
        total = self.total_pulls
        return {
            arm_id: (
                stats.mean_reward + self.exploration_coefficient * sqrt(log(total) / stats.pulls)
                if stats.pulls else inf
            )
            for arm_id, stats in self._stats.items()
        }

    def select_arm(self) -> Arm:
        # Explicit exploration avoids log(0) and always takes precedence, even c=0.
        for arm in ARMS:
            if self._stats[arm.id].pulls == 0:
                return arm
        scores = self.scores()
        # max returns the first arm on equal scores, using canonical ARMS order.
        return max(ARMS, key=lambda arm: scores[arm.id])

    def update(self, arm_id: str, reward: float) -> None:
        """Record one normalized [0, 1] batch reward, rejecting invalid input atomically."""
        if not isinstance(arm_id, str) or arm_id not in self._stats:
            raise ValueError("unknown arm ID")
        value = _finite_number(reward, "reward")
        if not 0 <= value <= 1:
            raise ValueError("reward must be normalized to [0, 1]")
        previous = self._stats[arm_id]
        pulls = previous.pulls + 1
        self._stats[arm_id] = ArmStats(
            arm_id=arm_id, pulls=pulls,
            mean_reward=previous.mean_reward + (value - previous.mean_reward) / pulls,
        )

    def snapshot(self) -> list[ArmStats]:
        """Return frozen statistics in canonical order, detached from future updates."""
        return list(self._stats.values())

    def reset(self) -> None:
        """Clear all counts and means, retaining the configured coefficient."""
        self._stats = {arm.id: ArmStats(arm_id=arm.id) for arm in ARMS}
