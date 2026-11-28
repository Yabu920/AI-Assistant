"""Standalone Matplotlib artifacts; every chart labels its result provenance."""

from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from assistant.contracts.models import ARMS


class EvaluationPlotter:
    def render(self, records, output_directory: Path) -> list[Path]:
        modes = {record.configuration["mode"] for record in records}
        if len(modes) != 1:
            raise ValueError("do not mix simulated and measured results")
        mode = next(iter(modes)).upper()
        prefix = f"{mode} — offline table replay"
        policies = sorted({r.policy for r in records})
        groups = defaultdict(list)
        for record in records:
            groups[record.configuration["phase"], record.policy, record.seed].append(record)
        output_directory.mkdir(parents=True, exist_ok=True)
        paths = []
        figure, axis = plt.subplots(figsize=(11, 6))
        for policy in policies:
            runs = [run for (phase, name, seed), run in groups.items() if phase == "development" and name == policy]
            values = np.array([np.cumsum([r.reward.value for r in run]) / np.arange(1, len(run)+1) for run in runs])
            x = np.arange(1, values.shape[1]+1)
            line, = axis.plot(x, values.mean(axis=0), label=policy)
            axis.fill_between(x, values.mean(axis=0)-values.std(axis=0, ddof=1),
                              values.mean(axis=0)+values.std(axis=0, ddof=1), color=line.get_color(), alpha=0.12)
        axis.set(title=prefix + "\nDevelopment learning curves: mean ± seed SD",
                 xlabel="Training round (cached outcomes reused)", ylabel="Running mean normalized reward")
        axis.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
        figure.tight_layout()
        paths.append(output_directory / "learning_curves.png")
        figure.savefig(paths[-1], dpi=150)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(11, 6))
        means, deviations = [], []
        for policy in policies:
            values = [np.mean([r.reward.elapsed_seconds for r in run]) for (phase, name, seed), run in groups.items()
                      if phase == "test" and name == policy]
            means.append(np.mean(values))
            deviations.append(np.std(values, ddof=1))
        axis.bar(policies, means, yerr=deviations, capsize=3)
        axis.set(title=prefix + "\nFrozen held-out latency: mean ± seed SD",
                 ylabel="Synthetic seconds" if mode == "SIMULATED" else "Measured generation + visible testing seconds")
        axis.tick_params(axis="x", rotation=65)
        figure.tight_layout()
        paths.append(output_directory / "latency.png")
        figure.savefig(paths[-1], dpi=150)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(11, 6))
        bottom = np.zeros(len(policies))
        for arm in ARMS:
            heights = [np.mean([sum(r.arm_id == arm.id for r in run) / len(run)
                               for (phase, name, seed), run in groups.items() if phase == "test" and name == policy])
                       for policy in policies]
            axis.bar(policies, heights, bottom=bottom, label=arm.id)
            bottom += heights
        axis.set(title=prefix + "\nFrozen held-out arm frequencies, averaged across seeds", ylabel="Fraction of selections")
        axis.tick_params(axis="x", rotation=65)
        axis.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
        figure.tight_layout()
        paths.append(output_directory / "arm_frequencies.png")
        figure.savefig(paths[-1], dpi=150)
        plt.close(figure)
        return paths
