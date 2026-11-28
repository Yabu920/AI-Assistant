# Reproducible offline evaluation

## Dataset and collection

Dataset version 2 has 30 distinct authored Python tasks: 6 demonstrations, 12
development tasks, and 12 held-out tasks, each with separate visible and hidden
JSON cases. Only demonstration references enter prompts. Hidden fixtures are
withheld from generation and candidate workers, not secret from repository readers.

Collection visits every seed/task/arm cell for development and held-out tasks.
At least five unique nonnegative integer seeds are required; defaults are 0–4.
Cell order is deterministically shuffled with seed 0. Generation seeds are
SHA-256-derived from experiment seed, task ID, and arm ID, then incremented per
candidate by the existing service. Dataset contents and rendered prompts are hashed.

The collector orchestrates the existing generation, Docker sandbox, and reward
modules. Visible reward times generation plus visible testing/cleanup. A hidden
audit reuses the same candidates in fresh containers; its reward times generation
duration plus hidden testing. Hidden latency never affects training reward.
Total collection duration includes both suites. Missing generation slots score
zero fractions; infrastructure errors abort, without publishing a complete table.

Default collection plans 720 cells, up to 2,160 candidate generations and 4,320
containers. These are budget counts, not completed measurements. All artifacts
belong under ignored `artifacts/`; output directories must be new.

## Simulated pipeline check

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = 'backend/src'
python -m assistant.evaluation simulate --out artifacts/simulated-table --seeds 0 1 2 3 4
python -m assistant.evaluation evaluate --table artifacts/simulated-table/table.json --out artifacts/simulated-report --train-rounds 120 --exploration 1.4142135623730951
```

Simulation uses deterministic NumPy binomial counts and invented latencies. It
makes no model calls, uses no Docker, and executes no candidate code. It checks
the reporting pipeline only: **not measured model quality, measured latency, or
evidence of policy superiority**. Every artifact/plot is labeled SIMULATED.
Simulation is a separate command and never a fallback for failed measurements.

On Linux/macOS use `export PYTHONPATH=backend/src`. The optional global
`--dataset PATH` flag belongs before the subcommand. Repeated commands require
new output directory names; existing results are not overwritten.

## Measured Docker collection

Build the trusted local image, then exercise the pipeline with placeholder code:

```powershell
docker build -t assistant-sandbox:1 sandbox
python -m assistant.evaluation collect --provider mock --out artifacts/measured-mock-table --seeds 0 1 2 3 4 --image assistant-sandbox:1 --time-penalty 0.01 --normalization-seconds 60
python -m assistant.evaluation evaluate --table artifacts/measured-mock-table/table.json --out artifacts/measured-mock-report --train-rounds 120
```

This is measured Docker testing of a mock provider, **not LLM performance**. Model
identity is explicitly `mock-placeholder-not-an-LLM`. A Linux daemon, supported
isolation/resource controls, and the trusted local image are mandatory, even for
empty generation batches. Preflight runs before provider creation/model calls.
Unavailable Docker produces `InfrastructureFailure` and `failure.json`, without
a completed table. Execution never falls back to the host; runtime image pulls
are disabled. See [sandbox setup and boundaries](sandbox.md).

For actual model measurements, configure `MODEL_NAME`, `MODEL_API_KEY`,
`LLM_BASE_URL`, `LLM_TIMEOUT_SECONDS`, `LLM_TEMPERATURE`, and `LLM_MAX_TOKENS`
in the process environment, then explicitly enable potentially paid HTTP calls:

```powershell
python -m assistant.evaluation collect --provider http --allow-http --out artifacts/measured-llm-table --seeds 0 1 2 3 4
python -m assistant.evaluation evaluate --table artifacts/measured-llm-table/table.json --out artifacts/measured-llm-report --train-rounds 120
```

No real keys belong in committed files; `.env` is not loaded automatically.
Metadata excludes API keys and validates HTTP URLs before logging them. The resolved
image ID, public provider settings, prompt/dataset hashes, package versions, source
revision, and dirty-source flag are recorded. Commit clean source before collecting
publishable measurements. Seed support, alias drift, load, and container startup
variation can prevent exact repeat measurements; saved tables replay exactly.

## Training, baselines, and freezing

For each seed, policies see the same shuffled development schedule for the same
round budget (default 120), repeating tasks in shuffled epochs. Cells are cached
and reused: learning curves describe offline replay, not fresh online observations.
This is an equal-round comparison, not equal-token or equal-monetary cost.
Requested/generated sample counts and replayed generation/testing latency are logged.
Logs also retain cumulative rewards, latency, and sample counts; seed summaries
include total reward and total resource proxies alongside per-round means.

Policies are UCB, uniform seeded random, cheapest, best-fixed-dev, and all six fixed
arms. Cheapest means `zero_shot_1`: minimum samples and no demonstrations, with no
claim about actual token prices. Best-fixed-dev maximizes mean visible normalized
development reward with canonical ties. It sees the full development table, an
information advantage over UCB's sampled observations; it is not a held-out oracle.

After training, UCB freezes to its largest learned empirical mean (canonical ties),
without the exploration bonus. Fixed policies keep their arm. Random retains its
uniform distribution and seeded stream. Each then visits all held-out tasks once,
with no updates. Frozen statistics are saved and verified unchanged. Neither
held-out rewards nor hidden outcomes influence training, baseline choice, or arm
selection. Choose training rounds/exploration before inspecting held-out reports.
These small tasks do not establish broad model performance.

## Files and hidden-test analysis

Collection writes measured `metadata.json`, append-only `partial_rows.jsonl`, atomic
`table.json`, `reward_table.csv`, and a complete `manifest.json`. Failed/interrupted
runs may contain partial rows; they cannot be loaded as complete tables. Resumption
is not implemented. Simulation writes a complete table/CSV directly.

Evaluation saves typed `logs.json`, scalar `logs.csv`, `per_seed.csv`,
`summary.csv/json`, `arm_frequencies.csv`, `frozen_policies.json`, `hidden_audit.json`, `hidden_analysis.txt`,
and PNG learning-curve, held-out latency, and arm-frequency plots. Its manifest
records result mode, source-table hash, options, and runtime provenance. Table
integrity checks require a complete seed/task/arm rectangle and recompute rewards.
Plots/logs preserve simulated versus measured labels; measured-mock model identity
remains in records/manifests. Replay latency means table timing, not CLI runtime.

Metrics are first averaged within seed, then summarized as mean ± sample SD across
seeds (`ddof=1`), not across individual tasks and not a confidence interval. Both
raw assignment reward and normalized UCB reward are retained. No true-regret metric
is claimed without a defined oracle.

The audit chooses the best visible-pass candidate, breaking ties by candidate order,
and scores that same candidate on hidden cases. It reports visible-minus-hidden
fraction gaps and unconditional rates of visible-full-pass/hidden-failure events.
Hidden-best fractions are explicitly diagnostic oracles and never substitute for
visible-selected candidates. Positive gaps can indicate weak visible tests, proxy
overfitting, or reward exploitation; they do not prove deliberate hacking.
Synthetic gaps reflect invented outcomes. Measured findings need stronger independent
tests before scientific conclusions are warranted.

## Verification

```powershell
$env:RUN_DOCKER_TESTS = '1'
python -m pytest -q
Remove-Item Env:RUN_DOCKER_TESTS
```

Tests cover table completeness/reproducibility, reward consistency, split isolation,
held-out freezing, hidden-data exclusion, baselines, seed statistics, CLI safety
gates, and CSV/JSON/PNG output. Container tests skip explicitly when Docker/image
is unavailable; skips do not verify live isolation. Tests make no paid model calls
and never execute generated source on the host.
