"""Validated, paired reward tables and provenance for offline replay."""

import hashlib
import json
from math import isclose
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from assistant.contracts.models import (
    ARMS, Contract, EvaluationRecord, BatchReward, Seconds, TestResult,
)
from assistant.datasets import TaskDataset
from assistant.testing.reward import BestCandidateReward


def stable_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4], "big")


def dataset_hash(dataset: TaskDataset) -> str:
    payload = {"tasks": [t.model_dump(mode="json") for t in dataset.tasks],
               "suites": [s.model_dump(mode="json") for s in dataset.suites.values()]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class TableMetadata(Contract):
    schema_version: Literal[1] = 1
    mode: Literal["simulated", "measured"]
    seeds: tuple[Annotated[int, Field(strict=True, ge=0)], ...] = Field(min_length=5)
    task_splits: dict[str, Literal["development", "test"]]
    dataset_sha256: str
    time_penalty: Seconds = 0.01
    normalization_seconds: Seconds = 60
    configuration: dict[str, JsonValue]

    @model_validator(mode="after")
    def valid_design(self):
        if len(set(self.seeds)) != len(self.seeds) or any(s < 0 for s in self.seeds):
            raise ValueError("require at least five unique nonnegative seeds")
        if set(self.task_splits.values()) != {"development", "test"}:
            raise ValueError("require development and held-out tasks")
        BestCandidateReward(self.time_penalty, self.normalization_seconds)
        return self


class RewardRow(Contract):
    split: Literal["development", "test"]
    visible: EvaluationRecord
    hidden_results: tuple[TestResult, ...]
    hidden_reward: BatchReward
    collection_seconds: Seconds

    @property
    def key(self) -> tuple[int, str, str]:
        return self.visible.seed, self.visible.task_id, self.visible.arm_id

    @property
    def selected_hidden_fraction(self) -> float:
        # Select using visible scores only. The hidden-best candidate is an oracle.
        fractions = self.visible.reward.candidate_rewards[:len(self.visible.batch.candidates)]
        if not fractions:
            return 0.0
        index = max(range(len(fractions)), key=fractions.__getitem__)
        return self.hidden_reward.candidate_rewards[index]


class RewardTable(Contract):
    metadata: TableMetadata
    rows: tuple[RewardRow, ...]

    @model_validator(mode="after")
    def complete_and_consistent(self):
        expected = {(seed, task, arm.id) for seed in self.metadata.seeds
                    for task in self.metadata.task_splits for arm in ARMS}
        actual = [row.key for row in self.rows]
        if len(set(actual)) != len(actual) or set(actual) != expected:
            raise ValueError("reward table must contain exactly one row per seed/task/arm")
        calculator = BestCandidateReward(self.metadata.time_penalty, self.metadata.normalization_seconds)
        arms = {arm.id: arm for arm in ARMS}
        for row in self.rows:
            record = row.visible
            batch = record.batch
            if (row.split != self.metadata.task_splits[record.task_id]
                or record.task_id != batch.task_id or record.arm_id != batch.arm_id
                or record.configuration.get("mode") != self.metadata.mode):
                raise ValueError("inconsistent row identity or result mode")
            for reward, results in ((record.reward, record.test_results), (row.hidden_reward, row.hidden_results)):
                recomputed = calculator.calculate(batch, results, arms[batch.arm_id].sample_count,
                                                 elapsed_seconds=reward.elapsed_seconds)
                if (reward.batch_id != batch.id or reward.arm_id != batch.arm_id
                    or reward.candidate_rewards != recomputed.candidate_rewards
                    or not isclose(reward.value, recomputed.value, abs_tol=1e-12)
                    or not isclose(reward.raw_value, recomputed.raw_value, abs_tol=1e-12)):
                    raise ValueError("reward does not match recorded outcomes/configuration")
        return self

    def index(self) -> dict[tuple[int, str, str], RewardRow]:
        return {row.key: row for row in self.rows}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def save_table(table: RewardTable, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    write_json(temporary, table.model_dump(mode="json"))
    temporary.replace(path)


def load_table(path: Path) -> RewardTable:
    return RewardTable.model_validate_json(path.read_text(encoding="utf-8"))
