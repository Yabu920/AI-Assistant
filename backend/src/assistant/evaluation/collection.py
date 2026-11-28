"""Measured collection orchestrates existing modules; simulation is explicit and separate."""

import hashlib
import random
from time import perf_counter
from typing import Callable

import numpy as np

from assistant.contracts.models import ARMS, Candidate, EvaluationRecord, GenerationBatch, GenerationRequest, TestResult
from assistant.contracts.protocols import CodeGenerator, RewardCalculator, SandboxRunner
from assistant.datasets import TaskDataset
from assistant.generation.prompts import SYSTEM_PROMPT, build_prompt
from assistant.testing import BestCandidateReward

from .table import RewardRow, RewardTable, TableMetadata, dataset_hash, stable_seed


def metadata(dataset, seeds, mode, configuration, time_penalty=0.01, normalization_seconds=60):
    prompts = [SYSTEM_PROMPT]
    for entry in dataset.tasks:
        for arm in ARMS:
            prompts.append(build_prompt(GenerationRequest(task=entry.task, arm=arm,
                           examples=dataset.demonstrations() if arm.prompt_mode == "few_shot" else ())))
    return TableMetadata(mode=mode, seeds=tuple(seeds), dataset_sha256=dataset_hash(dataset),
                         task_splits={e.task.id: e.split for e in dataset.tasks if e.split != "demonstration"},
                         configuration={**configuration, "prompt_sha256": hashlib.sha256("\n".join(prompts).encode()).hexdigest()},
                         time_penalty=time_penalty, normalization_seconds=normalization_seconds)


async def collect_table(
    dataset: TaskDataset, meta: TableMetadata, generator: CodeGenerator, sandbox: SandboxRunner,
    calculator: RewardCalculator, *, on_row: Callable[[RewardRow], None] | None = None,
    clock: Callable[[], float] = perf_counter,
) -> RewardTable:
    if meta.mode != "measured" or meta.dataset_sha256 != dataset_hash(dataset):
        raise ValueError("measured collection requires matching measured metadata")
    entries = {e.task.id: e for e in dataset.tasks if e.split != "demonstration"}
    cells = [(seed, entry, arm) for seed in meta.seeds for entry in entries.values() for arm in ARMS]
    random.Random(0).shuffle(cells)  # Fixed randomized order limits systematic arm-position drift.
    rows = []
    for seed, entry, arm in cells:
        started = clock()
        batch = await generator.generate(GenerationRequest(
            task=entry.task, arm=arm, seed=stable_seed(seed, entry.task.id, arm.id),
            examples=dataset.demonstrations() if arm.prompt_mode == "few_shot" else (),
        ))
        visible = tuple([await sandbox.run(candidate, entry.task.test_suite_id) for candidate in batch.candidates])
        visible_reward = calculator.calculate(batch, visible, arm.sample_count, elapsed_seconds=clock() - started)
        hidden_started = clock()
        hidden = tuple([await sandbox.run(candidate, f"{entry.task.id}.hidden") for candidate in batch.candidates])
        # Hidden audit reuses generation; its latency is not allowed to affect training rewards.
        hidden_reward = calculator.calculate(batch, hidden, arm.sample_count,
                                             elapsed_seconds=batch.duration_seconds + clock() - hidden_started)
        record = EvaluationRecord(run_id="collection", task_id=entry.task.id, policy="all_arms", seed=seed,
                                  arm_id=arm.id, batch=batch, test_results=visible, reward=visible_reward,
                                  model_name=str(meta.configuration["model_name"]),
                                  configuration={"mode": "measured"})
        row = RewardRow(split=entry.split, visible=record, hidden_results=hidden,
                        hidden_reward=hidden_reward, collection_seconds=clock() - started)
        rows.append(row)
        if on_row is not None:
            on_row(row)
    return RewardTable(metadata=meta, rows=tuple(rows))


def simulate_table(dataset: TaskDataset, seeds=range(5), *, time_penalty=0.01, normalization_seconds=60) -> RewardTable:
    """Synthetic outcomes/timings for pipeline checks; no model calls or code execution."""
    meta = metadata(dataset, seeds, "simulated", {
        "model_name": "synthetic_fixture", "provider": "none", "simulator_version": 1,
        "description": "Synthetic binomial test counts and invented latencies; NOT model performance",
    }, time_penalty, normalization_seconds)
    calculator = BestCandidateReward(time_penalty, normalization_seconds)
    rows = []
    for seed in meta.seeds:
        for entry in dataset.tasks:
            if entry.split == "demonstration":
                continue
            for arm in ARMS:
                rng = np.random.default_rng(stable_seed(seed, entry.task.id, arm.id))
                batch_id = f"SIMULATED-{seed}-{entry.task.id}-{arm.id}"
                batch = GenerationBatch(id=batch_id, task_id=entry.task.id, arm_id=arm.id,
                    candidates=tuple(Candidate(id=f"{batch_id}:{i}", task_id=entry.task.id, arm_id=arm.id,
                                               source_code="# SIMULATED; no code generated or executed")
                                     for i in range(arm.sample_count)), duration_seconds=0.2 * arm.sample_count)
                outcomes = []
                for visibility in ("visible", "hidden"):
                    total = len(dataset.suites[f"{entry.task.id}.{visibility}"].cases)
                    probability = 0.55 + 0.15 * (arm.prompt_mode == "few_shot") - 0.15 * (visibility == "hidden")
                    results = []
                    for candidate in batch.candidates:
                        passed = int(rng.binomial(total, probability))
                        results.append(TestResult(candidate_id=candidate.id, status="completed", passed=passed,
                                                  failed=total-passed, errors=0, total=total, duration_seconds=0.05))
                    elapsed = batch.duration_seconds + 0.05 * arm.sample_count + float(rng.uniform(0, 0.1))
                    outcomes.append((tuple(results), calculator.calculate(batch, results, arm.sample_count,
                                                                         elapsed_seconds=elapsed)))
                visible, hidden = outcomes
                record = EvaluationRecord(run_id="SIMULATED-collection", task_id=entry.task.id, policy="all_arms",
                    seed=seed, arm_id=arm.id, batch=batch, test_results=visible[0], reward=visible[1],
                    model_name="synthetic_fixture", configuration={"mode": "simulated"})
                rows.append(RewardRow(split=entry.split, visible=record, hidden_results=hidden[0], hidden_reward=hidden[1],
                                      collection_seconds=visible[1].elapsed_seconds + hidden[1].elapsed_seconds - batch.duration_seconds))
    return RewardTable(metadata=meta, rows=tuple(rows))
