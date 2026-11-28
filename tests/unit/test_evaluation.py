import asyncio
import json

import numpy as np
import pytest

from assistant.contracts.models import ARMS, Candidate, GenerationBatch, TestResult as Result
from assistant.datasets import load_dataset
from assistant.evaluation.__main__ import main
from assistant.evaluation.baselines.policies import ReplayPolicy, best_development_arm
from assistant.evaluation.collection import collect_table, metadata, simulate_table
from assistant.evaluation.reporting import summarize
from assistant.evaluation.runner import OfflineEvaluator, compare, schedule
from assistant.evaluation.table import RewardTable, load_table, save_table, stable_seed
from assistant.testing import BestCandidateReward, InfrastructureFailure


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


@pytest.fixture(scope="module")
def table(dataset):
    return simulate_table(dataset)


def test_dataset_size_splits_and_reference_isolation(dataset):
    assert len(dataset.tasks) >= 30
    assert len({t.task.instruction for t in dataset.tasks}) == len(dataset.tasks)
    assert [len(dataset.tasks_for(s)) for s in ("demonstration", "development", "test")] == [6, 12, 12]
    assert all(t.reference_code is None for t in dataset.tasks if t.split != "demonstration")
    assert len(dataset.suites) == 2 * len(dataset.tasks)
    for suite in dataset.suites.values():
        if suite.task_id in {"median", "celsius"}:
            assert all(type(c.expected) is float for c in suite.cases)


def test_simulation_is_reproducible_labeled_and_rectangular(dataset, table):
    assert table == simulate_table(dataset)
    assert table.metadata.mode == "simulated"
    assert len(table.rows) == 5 * 24 * 6
    assert all(r.visible.configuration["mode"] == "simulated" for r in table.rows)
    assert all(r.visible.model_name == "synthetic_fixture" for r in table.rows)


def test_table_roundtrip_and_rejections(table, tmp_path):
    path = tmp_path / "table.json"
    save_table(table, path)
    assert load_table(path) == table
    for rows in (table.rows[:-1], table.rows + (table.rows[0],)):
        with pytest.raises(ValueError):
            RewardTable(metadata=table.metadata, rows=rows)
    row = table.rows[0]
    bad = row.model_copy(update={"visible": row.visible.model_copy(update={
        "reward": row.visible.reward.model_copy(update={"value": 0.123456789})})})
    with pytest.raises(ValueError, match="reward does not match"):
        RewardTable(metadata=table.metadata, rows=(bad, *table.rows[1:]))


@pytest.mark.parametrize("seeds", [(0, 1), (0, 1, 2, 3, 3), (-1, 0, 1, 2, 3), (True, 2, 3, 4, 5)])
def test_minimum_five_unique_valid_seeds(dataset, seeds):
    with pytest.raises(ValueError):
        simulate_table(dataset, seeds)


def test_frozen_evaluation_reproducible_and_counts_budgets(table, dataset):
    records, frozen = compare(table, dataset, train_rounds=24)
    assert (records, frozen) == compare(table, dataset, train_rounds=24)
    assert len(frozen) == 5 * 10
    assert len(records) == 5 * 10 * (24 + 12)
    for item in frozen:
        assert sum(s["pulls"] for s in item["stats"]) == 24
    for seed in table.metadata.seeds:
        expected = [t.id for t in schedule([e.task for e in dataset.tasks_for("development")], 24,
                                           stable_seed(seed, "development"))]
        assert [r.task_id for r in records if r.seed == seed and r.policy == "ucb" and r.configuration["phase"] == "development"] == expected
    assert all(r.arm_id == ARMS[0].id for r in records if r.policy == "cheapest")


def test_hidden_results_never_affect_training_or_selection(table, dataset):
    calculator = BestCandidateReward(table.metadata.time_penalty, table.metadata.normalization_seconds)
    changed = []
    for row in table.rows:
        hidden = tuple(r.model_copy(update={"passed": 0, "failed": r.total, "errors": 0}) for r in row.hidden_results)
        reward = calculator.calculate(row.visible.batch, hidden,
            len(row.hidden_reward.candidate_rewards), elapsed_seconds=row.hidden_reward.elapsed_seconds)
        changed.append(row.model_copy(update={"hidden_results": hidden, "hidden_reward": reward}))
    altered = RewardTable(metadata=table.metadata, rows=tuple(changed))
    assert compare(table, dataset, train_rounds=12) == compare(altered, dataset, train_rounds=12)


def test_best_fixed_uses_development_only(table):
    source = best_development_arm(table.rows, 0)
    only_dev = [r for r in table.rows if r.split == "development"]
    assert best_development_arm(only_dev, 0) == source


def test_held_out_outcomes_cannot_change_policy_choices(table, dataset):
    calculator = BestCandidateReward(table.metadata.time_penalty, table.metadata.normalization_seconds)
    changed = []
    for row in table.rows:
        if row.split != "test":
            changed.append(row)
            continue
        results = tuple(r.model_copy(update={"passed": 0, "failed": r.total, "errors": 0}) for r in row.visible.test_results)
        reward = calculator.calculate(row.visible.batch, results, len(row.visible.reward.candidate_rewards),
                                      elapsed_seconds=row.visible.reward.elapsed_seconds)
        changed.append(row.model_copy(update={"visible": row.visible.model_copy(update={"test_results": results, "reward": reward})}))
    altered = RewardTable(metadata=table.metadata, rows=tuple(changed))
    before, frozen_before = compare(table, dataset, train_rounds=12)
    after, frozen_after = compare(altered, dataset, train_rounds=12)
    assert [(r.policy, r.seed, r.arm_id) for r in before] == [(r.policy, r.seed, r.arm_id) for r in after]
    assert frozen_before == frozen_after


def test_frozen_policy_and_held_out_evaluator_do_not_update(table, dataset):
    policy = ReplayPolicy("ucb")
    for arm in ARMS:
        policy.update(arm.id, 0.5)
    policy.freeze()
    assert policy.select_arm() == ARMS[0]  # Stable ties for frozen greedy selection.
    before = policy.snapshot()
    with pytest.raises(RuntimeError):
        policy.update(ARMS[0].id, 1)
    OfflineEvaluator(table).run([e.task for e in dataset.tasks_for("test")], policy,
                               {"seed": 0, "phase": "test", "policy": "ucb"})
    assert policy.snapshot() == before
    with pytest.raises(ValueError):
        OfflineEvaluator(table).run([dataset.tasks_for("test")[0].task], policy,
                                   {"seed": 0, "phase": "development", "policy": "ucb"})


def test_summary_uses_sample_sd_of_seed_means():
    from assistant.evaluation.reporting import scalar_row
    source = simulate_table(load_dataset()).rows[0]
    rows = []
    for seed in range(5):
        for _ in range(3):
            rows.append({**scalar_row(source, mode="simulated"), "seed": seed, "reward": seed / 4})
    seed_rows, summary = summarize(rows)
    item = next(r for r in summary if r["metric"] == "reward")
    assert len(seed_rows) == item["n_seeds"] == 5
    assert item["mean"] == 0.5
    assert item["std"] == pytest.approx(np.std([0, 0.25, 0.5, 0.75, 1], ddof=1))


def test_visible_best_hidden_audit_is_not_hidden_oracle(table):
    row = table.rows[0]
    visible = row.visible.reward.model_copy(update={"candidate_rewards": (1.0, 0.0, 0.0)})
    hidden = row.hidden_reward.model_copy(update={"candidate_rewards": (0.0, 1.0, 1.0)})
    # Property only needs two candidates to demonstrate the differing selections.
    candidates = tuple(Candidate(id=str(i), task_id="task", arm_id="zero_shot_3", source_code="unused") for i in range(3))
    batch = GenerationBatch(id="b", task_id="task", arm_id="zero_shot_3", candidates=candidates, duration_seconds=0)
    changed = row.model_copy(update={"visible": row.visible.model_copy(update={"batch": batch, "reward": visible}),
                                     "hidden_reward": hidden})
    assert changed.selected_hidden_fraction == 0
    assert max(changed.hidden_reward.candidate_rewards) == 1


def test_measured_collection_orchestration_and_abort(dataset):
    meta = metadata(dataset, range(5), "measured", {"model_name": "unit-test-fake-not-published"})
    calls = []

    class Generator:
        async def generate(self, request):
            calls.append(request)
            arm = request.arm
            return GenerationBatch(id=f"{request.seed}-{arm.id}", task_id=request.task.id, arm_id=arm.id,
                candidates=(Candidate(id=f"{request.seed}-candidate", task_id=request.task.id, arm_id=arm.id,
                                      source_code="unused unit-test fixture"),), duration_seconds=0)

    class Sandbox:
        fail = False
        async def run(self, candidate, test_suite_id):
            return Result(candidate_id=candidate.id, status="infrastructure_error" if self.fail else "completed",
                          passed=1, failed=0, errors=0, total=1, duration_seconds=0)

    ticks = iter(i * 0.1 for i in range(10000))
    sandbox = Sandbox()
    collected = asyncio.run(collect_table(dataset, meta, Generator(), sandbox, BestCandidateReward(), clock=lambda: next(ticks)))
    assert len(collected.rows) == 720
    assert all(len(r.examples) == (6 if r.arm.prompt_mode == "few_shot" else 0) for r in calls)
    sandbox.fail = True
    with pytest.raises(InfrastructureFailure):
        asyncio.run(collect_table(dataset, meta, Generator(), sandbox, BestCandidateReward()))


def test_cli_simulation_reporting_and_no_overwrite(tmp_path):
    table_dir, report_dir = tmp_path / "simulation", tmp_path / "report"
    assert main(["simulate", "--out", str(table_dir)]) == 0
    assert main(["simulate", "--out", str(table_dir)]) == 2
    assert main(["evaluate", "--table", str(table_dir / "table.json"), "--out", str(report_dir), "--train-rounds", "6"]) == 0
    assert json.loads((report_dir / "manifest.json").read_text())["mode"] == "simulated"
    assert len(list((report_dir / "plots").glob("*.png"))) == 3
    assert (report_dir / "summary.csv").is_file() and (report_dir / "hidden_audit.json").is_file()
    assert "simulated" in (report_dir / "logs.csv").read_text()
    assert "cumulative_reward" in (report_dir / "logs.csv").read_text()
    assert "total_requested_candidates" in (report_dir / "summary.csv").read_text()
    assert (report_dir / "arm_frequencies.csv").is_file()


def test_cli_collection_cannot_bypass_docker_or_implicitly_call_http(tmp_path, monkeypatch):
    from assistant.evaluation import __main__ as cli
    monkeypatch.setattr(cli.DockerSandboxRunner, "available", lambda self: False)
    monkeypatch.setattr(cli, "create_provider", lambda *a: pytest.fail("provider must not be called"))
    for name, options in (("docker_missing", []), ("http_denied", ["--provider", "http"])):
        out = tmp_path / name
        assert main(["collect", "--out", str(out), *options]) == 1
        assert not (out / "table.json").exists()
        assert (out / "failure.json").is_file()
