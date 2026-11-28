"""Development training followed by frozen held-out replay, without new executions."""

import random
from typing import Mapping, Sequence

from assistant.contracts.models import ARMS, EvaluationRecord, Task
from assistant.contracts.protocols import Bandit
from assistant.datasets import TaskDataset

from .baselines.policies import ReplayPolicy, best_development_arm
from .table import RewardTable, dataset_hash, stable_seed


class OfflineEvaluator:
    def __init__(self, table: RewardTable):
        self.table = table
        self.index = table.index()

    def run(self, tasks: Sequence[Task], policy: Bandit, configuration: Mapping[str, object]) -> list[EvaluationRecord]:
        seed, phase, label = configuration["seed"], configuration["phase"], configuration["policy"]
        if phase not in {"development", "test"} or seed not in self.table.metadata.seeds:
            raise ValueError("unknown phase or seed")
        if any(self.table.metadata.task_splits.get(t.id) != phase for t in tasks):
            raise ValueError("tasks do not belong to the requested split")
        records = []
        for round_number, task in enumerate(tasks, 1):
            arm = policy.select_arm()
            source = self.index[seed, task.id, arm.id].visible
            record = source.model_copy(update={
                "policy": str(label), "run_id": f"{label}-{seed}-{phase}",
                "configuration": {**source.configuration, "phase": phase, "round": round_number},
            })
            records.append(record)
            if phase == "development":
                policy.update(arm.id, record.reward.value)
        return records


def schedule(tasks, rounds, seed):
    rng = random.Random(seed)
    result = []
    while len(result) < rounds:
        epoch = list(tasks)
        rng.shuffle(epoch)
        result.extend(epoch)
    return result[:rounds]


def compare(table: RewardTable, dataset: TaskDataset, *, train_rounds=120, exploration_coefficient=2**0.5):
    if type(train_rounds) is not int or train_rounds < len(ARMS):
        raise ValueError("training requires at least six rounds")
    if dataset_hash(dataset) != table.metadata.dataset_sha256:
        raise ValueError("dataset differs from the collected table")
    evaluator = OfflineEvaluator(table)
    records, frozen = [], []
    development = [entry.task for entry in dataset.tasks_for("development")]
    held_out = [entry.task for entry in dataset.tasks_for("test")]
    for seed in table.metadata.seeds:
        policies = {
            "ucb": ReplayPolicy("ucb", exploration_coefficient=exploration_coefficient),
            "random": ReplayPolicy("random", seed=stable_seed(seed, "random")),
            "cheapest": ReplayPolicy("fixed", arm=ARMS[0]),
            "best_fixed_dev": ReplayPolicy("fixed", arm=best_development_arm(table.rows, seed)),
            **{f"fixed_{arm.id}": ReplayPolicy("fixed", arm=arm) for arm in ARMS},
        }
        train_tasks = schedule(development, train_rounds, stable_seed(seed, "development"))
        test_tasks = schedule(held_out, len(held_out), stable_seed(seed, "test"))
        for name, policy in policies.items():
            records.extend(evaluator.run(train_tasks, policy, {"seed": seed, "phase": "development", "policy": name}))
            policy.freeze()
            snapshot = policy.snapshot()
            frozen.append({"seed": seed, "policy": name, "stats": [s.model_dump() for s in snapshot],
                           "fixed_arm": policy.arm.id if policy.arm else None,
                           "frozen_choice": "uniform_random" if policy.kind == "random" else policy.select_arm().id,
                           "mode": table.metadata.mode})
            records.extend(evaluator.run(test_tasks, policy, {"seed": seed, "phase": "test", "policy": name}))
            if snapshot != policy.snapshot():
                raise RuntimeError("held-out evaluation changed learner statistics")
    return records, frozen
