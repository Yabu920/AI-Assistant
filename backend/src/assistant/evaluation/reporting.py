"""CSV/JSON logs, seed-level uncertainty, and visible-to-hidden audit gaps."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from assistant.contracts.models import ARMS

from .table import write_json


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("cannot write empty report")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scalar_row(row, *, policy=None, phase=None, round_number=0, mode):
    record = row.visible
    visible_fraction = max(record.reward.candidate_rewards, default=0)
    selected_hidden = row.selected_hidden_fraction
    return dict(
        mode=mode, seed=record.seed, phase=phase or row.split, policy=policy or record.policy,
        round=round_number, task_id=record.task_id, arm_id=record.arm_id,
        reward=record.reward.value, raw_reward=record.reward.raw_value,
        latency_seconds=record.reward.elapsed_seconds,
        requested_candidates=next(a.sample_count for a in ARMS if a.id == record.arm_id),
        generated_candidates=len(record.batch.candidates), visible_fraction=visible_fraction,
        hidden_selected_fraction=selected_hidden,
        hidden_oracle_best_fraction=max(row.hidden_reward.candidate_rewards, default=0),
        visible_hidden_gap=visible_fraction-selected_hidden,
        proxy_full_hidden_failure=int(visible_fraction == 1 and selected_hidden < 1),
        visible_full_pass=int(visible_fraction == 1),
        hidden_audit_elapsed_seconds=row.hidden_reward.elapsed_seconds,
    )


def table_csv(table, output: Path) -> None:
    write_csv(output, [scalar_row(row, mode=table.metadata.mode) for row in table.rows])


def summarize(rows):
    """Aggregate task means per seed first, then sample SD across independent seeds."""
    if not rows or len({row["mode"] for row in rows}) != 1:
        raise ValueError("summary requires one explicitly labeled result mode")
    metrics = ("reward", "raw_reward", "latency_seconds", "visible_fraction", "hidden_selected_fraction",
               "visible_hidden_gap", "proxy_full_hidden_failure", "visible_full_pass", "requested_candidates")
    total_metrics = {"total_reward": "reward", "total_raw_reward": "raw_reward",
                     "total_latency_seconds": "latency_seconds", "total_requested_candidates": "requested_candidates",
                     "total_generated_candidates": "generated_candidates"}
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"], row["policy"], row["seed"]].append(row)
    seed_rows = []
    for (phase, policy, seed), group in groups.items():
        seed_rows.append(dict(mode=group[0]["mode"], phase=phase, policy=policy, seed=seed,
                              rounds=len(group), **{key: float(np.mean([r[key] for r in group])) for key in metrics},
                              **{key: sum(r[source] for r in group) for key, source in total_metrics.items()}))
    summary = []
    for phase, policy in sorted({(r["phase"], r["policy"]) for r in rows}):
        seeds = [r for r in seed_rows if r["phase"] == phase and r["policy"] == policy]
        for key in (*metrics, *total_metrics):
            values = [r[key] for r in seeds]
            summary.append(dict(mode=seeds[0]["mode"], phase=phase, policy=policy, metric=key,
                                mean=float(np.mean(values)), std=float(np.std(values, ddof=1)), n_seeds=len(values)))
    return seed_rows, summary


def save_report(table, records, frozen, output: Path):
    index = table.index()
    rows = [scalar_row(index[r.seed, r.task_id, r.arm_id], policy=r.policy,
                      phase=r.configuration["phase"], round_number=r.configuration["round"],
                      mode=table.metadata.mode) for r in records]
    cumulative = defaultdict(lambda: dict(reward=0, raw_reward=0, latency_seconds=0,
                                          requested_candidates=0, generated_candidates=0))
    for row in rows:
        totals = cumulative[row["seed"], row["phase"], row["policy"]]
        for key in totals:
            totals[key] += row[key]
            row[f"cumulative_{key}"] = totals[key]
    write_csv(output / "logs.csv", rows)
    write_json(output / "logs.json", {"mode": table.metadata.mode, "records": [r.model_dump(mode="json") for r in records]})
    seed_rows, summary = summarize(rows)
    write_csv(output / "per_seed.csv", seed_rows)
    write_csv(output / "summary.csv", summary)
    write_json(output / "summary.json", {"mode": table.metadata.mode, "standard_deviation": "sample SD of seed-level means (ddof=1)",
                                         "metrics": summary})
    frequencies = []
    for phase, policy in sorted({(r["phase"], r["policy"]) for r in rows}):
        for arm in ARMS:
            fractions = []
            for seed in table.metadata.seeds:
                group = [r for r in rows if (r["phase"], r["policy"], r["seed"]) == (phase, policy, seed)]
                fractions.append(sum(r["arm_id"] == arm.id for r in group) / len(group))
            frequencies.append(dict(mode=table.metadata.mode, phase=phase, policy=policy, arm_id=arm.id,
                                    mean=float(np.mean(fractions)), std=float(np.std(fractions, ddof=1)),
                                    n_seeds=len(fractions)))
    write_csv(output / "arm_frequencies.csv", frequencies)
    write_json(output / "frozen_policies.json", {"mode": table.metadata.mode, "policies": frozen})
    audit = [r for r in summary if r["phase"] == "test" and r["metric"] in {
        "visible_fraction", "hidden_selected_fraction", "visible_hidden_gap", "proxy_full_hidden_failure"}]
    write_json(output / "hidden_audit.json", {
        "mode": table.metadata.mode, "metrics": audit,
        "interpretation": "Visible-best candidate evaluated on hidden tests. Positive gaps/visible-full hidden failures are proxy-overfitting signals, not proof of intentional reward hacking.",
        "selection": "Neither hidden rewards nor held-out rewards are used to train or choose policies.",
    })
    lines = [f"{table.metadata.mode.upper()} — hidden-test reward-proxy audit",
             "Visible-best candidates are chosen without hidden outcomes.",
             "Held-out means +/- sample SD across seeds; no held-out updates.",
             "Gap = visible best pass fraction minus the same candidate's hidden fraction.",
             "Failure event = visible full pass and hidden fraction below one (unconditional task rate).",
             "Positive gaps can indicate proxy overfitting or weak visible tests, not proof of deliberate hacking.", ""]
    for policy in sorted({r["policy"] for r in audit}):
        values = {r["metric"]: r for r in audit if r["policy"] == policy}
        gap, failure = values["visible_hidden_gap"], values["proxy_full_hidden_failure"]
        lines.append(f"{policy}: gap {gap['mean']:.4f} +/- {gap['std']:.4f}; failure-event rate {failure['mean']:.4f} +/- {failure['std']:.4f}")
    (output / "hidden_analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows
