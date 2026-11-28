"""Policy adapters. Hidden outcomes never enter selection or updates."""

import random

from assistant.contracts.models import ARMS
from assistant.learner import UCBLearner


class ReplayPolicy:
    def __init__(self, kind: str, *, seed=0, arm=None, exploration_coefficient=2**0.5):
        if kind not in {"ucb", "random", "fixed"} or (kind == "fixed" and arm not in ARMS):
            raise ValueError("invalid policy")
        self.kind, self.arm = kind, arm
        self.random = random.Random(seed)
        self.learner = UCBLearner(exploration_coefficient)
        self.frozen = False

    def select_arm(self):
        if self.kind == "random":
            return self.random.choice(ARMS)
        if self.kind == "fixed":
            return self.arm
        if self.frozen:
            stats = self.snapshot()
            return ARMS[max(range(len(stats)), key=lambda i: stats[i].mean_reward)]
        return self.learner.select_arm()

    def update(self, arm_id, reward):
        if self.frozen:
            raise RuntimeError("frozen policies cannot update")
        self.learner.update(arm_id, reward)

    def snapshot(self):
        return self.learner.snapshot()

    def freeze(self):
        self.frozen = True


def best_development_arm(rows, seed):
    means = {}
    for arm in ARMS:
        values = [row.visible.reward.value for row in rows
                  if row.split == "development" and row.visible.seed == seed and row.visible.arm_id == arm.id]
        if not values:
            raise ValueError("incomplete development table")
        means[arm.id] = sum(values) / len(values)
    return max(ARMS, key=lambda arm: means[arm.id])
