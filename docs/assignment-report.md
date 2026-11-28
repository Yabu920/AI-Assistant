# Adaptive AI Code Generation Assistant: assignment report

## Objective and implemented system

The system selects a prompting/sampling strategy using an Upper Confidence Bound
multi-armed bandit, generates Python candidates, and scores their trusted unit-test
outcomes and elapsed time. FastAPI orchestrates independent modules; React exposes
a coding workspace and a separate learning/evaluation dashboard.

```mermaid
flowchart LR
    UI[React dashboard] --> API[FastAPI orchestration]
    API --> UCB[UCB strategy selection]
    UCB --> GEN[Prompt templates and provider]
    GEN --> BOX[Docker-only testing]
    BOX --> R[Best-candidate reward]
    R --> DB[Atomic SQLite batch ledger]
    DB --> UCB
    DATA[Disjoint task fixtures] --> API
    TABLE[Offline reward tables] --> EVAL[Development training and frozen evaluation]
    EVAL --> UI
```

| Requirement | Implementation and evidence |
| --- | --- |
| Typed shared interfaces | `contracts/models.py`, `contracts/protocols.py`, additive dataset contracts; OpenAPI-derived TypeScript types |
| Six strategies | Zero-shot/few-shot crossed with 1, 3, 5 candidates; generation unit tests cover all six |
| Configurable generation | Async provider boundary, deterministic mock, explicitly enabled HTTP provider, prompts/extraction/timing/sanitized errors |
| UCB learning | Canonical initial exploration, configurable coefficient, deterministic ties, incremental means, reset and snapshots; convergence/invalid-input tests |
| Automated unit testing | Trusted Pytest supervisor, separate unprivileged candidate processes inside Docker; mocked harness tests and opt-in container tests |
| Reward | Best pass fraction minus elapsed penalty; fixed clipped normalization, raw/normalized values retained |
| Dataset | 30 authored tasks: 6 demonstration, 12 development, 12 held-out; separate visible/hidden suites for each |
| Evaluation | Complete paired tables, at least five seeds, UCB/random/cheapest/development-best and all six fixed arms, frozen held-out evaluation |
| Analysis/reporting | CSV/JSON records, seed-level mean/sample SD, cumulative rewards/cost proxies, learning/latency/frequency PNGs, hidden-test gap analysis |
| Integration | Versioned FastAPI routes, responsive React/TypeScript/Tailwind workspace and learning views, loading/error/empty states |
| Persistence/idempotency | SQLite unique request/batch keys, atomic response/update transaction, restart recovery, no live updates from offline simulation or held-out tasks |

Paths in this table are under `backend/src/assistant/` unless otherwise stated.
See [interfaces](interfaces.md), [API setup](api.md), [sandbox](sandbox.md), and
[reproducible experiments](evaluation.md) for concrete commands and constraints.

## Algorithms and rewards

The arm order is zero-shot 1/3/5 followed by few-shot 1/3/5. Each untried arm is
selected before scoring tried arms with:

```text
UCB(a) = mean_reward(a) + c * sqrt(log(total_pulls) / pulls(a))
new_mean = old_mean + (reward - old_mean) / new_pulls
```

Default `c=sqrt(2)`; ties use canonical arm order. Selection is read-only; only a
completed eligible batch records one normalized reward. Code/test failures have
zero candidate fraction. Infrastructure failures abort without updating UCB.

```text
fraction(i) = passed(i) / total(i) for completed nonempty test runs, otherwise 0
raw_reward = max(fraction(i), default=0) - lambda * elapsed_seconds
L = -lambda * T
ucb_reward = (clip(raw_reward, L, 1) - L) / (1 - L)
```

Elapsed time includes generation, all relevant testing and orchestration overhead.
Defaults are lambda=0.01/second and T=60 seconds. These bounds are fixed before
comparison; normalization can clip very slow runs and maps zero raw reward above
zero when lambda is positive. Raw values remain available for interpretation.

## Leakage controls and baseline fairness

Only demonstration references enter prompts. Development and held-out tasks have
no reference solutions in their manifest entries. Expected hidden outputs stay in
the trusted supervisor, outside candidate processes. Hidden fixtures are public
repository fixtures; "hidden" describes exclusion from generation and selection,
not secrecy from repository readers or prior model training.

Each offline seed has a complete task/arm table. Policies share the development
task schedule and round budget. UCB freezes to its largest learned empirical mean;
fixed policies keep their arm; random keeps its seeded uniform distribution.
Held-out tasks are visited once with no updates. Hidden outcomes audit the exact
candidate selected on visible tests and never train or choose a policy.

Cheapest means zero-shot/one sample, not a verified monetary minimum. Best-fixed-dev
sees the full development table, an information advantage over UCB's sampled rows.
Comparisons use equal rounds, not equal candidates/tokens/currency. Candidate counts
and latency are reported. Repeated training rounds reuse cached outcomes and can
overfit that finite table; they are not fresh online trials. Mean and sample SD
are aggregated from seed-level means (five or more seeds), not task-level uncertainty
or a confidence interval. No true-regret claim is made without an oracle.

## Security and operational boundaries

Generated Python runs only in Docker, without networking, host mounts, credentials
or a Docker socket, under filesystem, memory, CPU, PID, output and wall-time limits.
The trusted supervisor owns expectations and pass counts; candidates return bounded
JSON values, with recursively strict type/value comparisons. Candidate stdout
cannot supply trusted test reports. Runtime images must be operator-trusted.

The API is a local, single-operator, single-worker application. Secrets remain in
server environment configuration; API errors and OpenAPI projections exclude them.
SQLite completion and a unique batch update commit together, while cached retries
and restarts reconstruct counts without applying a batch twice. Interrupted IDs
are not automatically rerun. Preserve the ledger for an experiment's lifetime.

Docker shares a kernel and is not a proof of protection against runtime/kernel
vulnerabilities. Public deployment requires authentication, authorization and
deployment hardening not implemented here. Use an image digest and a fresh state
database when changing the execution environment or code/prompt experiment; tag
names alone do not prove image immutability. Fingerprints/recorded hashes identify
inputs, not signed authenticity of externally supplied reward tables.

## Results and limitations

Implementation, tests and synthetic pipeline validation are separate deliverables
from empirical model findings. **Simulation uses invented outcomes and latency and
cannot demonstrate model quality or UCB superiority.** Mock-provider Docker timing
would be measured execution of placeholders, not real LLM performance. No paid
model calls or generated-code host execution are part of the audit.

The [final audit](final-audit.md) records actual pass/fail/skip/pending checks and
the generated artifact provenance. Container security and measured LLM comparisons
remain pending when Docker or a real configured provider is unavailable. Visual
rendering requires a browser; builds/HTTP checks alone do not establish visual QA.
The small authored dataset and limited visible/hidden cases are not a comprehensive
benchmark or proof against reward exploitation.

## Dependency maintenance

The final audit checks both npm's locked dependencies and an explicitly pinned
Python application environment. Published advisory findings in the original
Python environment led to updated security floors and `requirements.lock.txt`;
the Docker harness also uses the patched Pytest release. Existing system packages
were left unchanged. Framework upgrades were checked through the backend suite,
OpenAPI snapshot, frontend compilation and HTTP transport smoke test.

Vendor references include [Starlette's release notes](https://starlette.dev/release-notes/)
and [Pillow's security release notes](https://github.com/python-pillow/Pillow/blob/main/docs/releasenotes/13.0.0.rst).
Actual package compatibility was verified against official PyPI metadata and
`pip check`. Advisory results are a point-in-time check, not a proof of absence of
vulnerabilities. The lock pins versions rather than all platform-specific wheel
hashes; native libraries, the Docker base image and the execution host still need
their own deployment security maintenance.
