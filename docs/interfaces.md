# Shared interfaces

Validated Python models live in `backend/src/assistant/contracts/models.py` and
module protocols in `contracts/protocols.py`. Generation, UCB, dataset fixtures,
Docker testing, rewards, offline evaluation, API, and dashboard are implemented.
Models forbid extra fields and
are frozen at the field level. All identifiers are nonempty strings, times are
finite nonnegative seconds, and UCB reward values are finite in [0, 1]. Raw reward
may be negative. Collections serialize as JSON arrays.

## Data contracts

| Type | Fields and constraints |
| --- | --- |
| Arm | `id`, `prompt_mode: zero_shot or few_shot`, `sample_count: 1, 3, or 5`; stable ID such as `zero_shot_1` |
| Example | `instruction`, `reference_code`; drawn only from the demonstration split |
| Task | `id`, `instruction`, `language: python`, `test_suite_id`; tests resolved server-side |
| GenerationRequest | `task`, `arm`, `examples`, `seed`; zero-shot requires no examples, few-shot requires at least one |
| Candidate | `id`, `task_id`, `arm_id`, `source_code` |
| GenerationBatch | `id`, `task_id`, `arm_id`, `candidates`, `duration_seconds`, `error: string or null`; candidate count cannot exceed the requested count |
| TestResult | `candidate_id`, `status: completed, timeout, execution_error, or infrastructure_error`, `passed`, `failed`, `errors`, `total`, `duration_seconds`; completed counts sum to total |
| BatchReward | `batch_id`, `arm_id`, normalized `value`, `raw_value`, `elapsed_seconds`, `candidate_rewards`; includes zero for each missing candidate slot |
| ArmStats | `arm_id`, `pulls`, `mean_reward`; initial pulls and mean are zero |
| EvaluationRecord | `run_id`, `task_id`, `policy`, `seed`, `arm_id`, `batch`, `test_results`, `reward`, `model_name`, `configuration` |

Errors must be sanitized before logging or returning them to the browser. Source
code, test contents, and provider responses are untrusted data, never instructions
to the orchestration layer.

## Module boundaries

Protocols describe module boundaries; `generation/service.py` implements generation
and `learner/ucb.py` implements Bandit. `testing/sandbox.py` implements SandboxRunner
and `testing/reward.py` implements RewardCalculator. `evaluation/runner.py` implements
the offline Evaluator and `evaluation/plots/render.py` implements Plotter. The API
orchestrates these independent modules; React uses HTTP only. Provider-specific contracts
remain inside generation: `LLMProvider.complete(prompt: str, *, seed: int) -> str`
is async, with `ProviderConfig` and `create_provider` for configuration.

```text
CodeGenerator.generate(request: GenerationRequest) -> GenerationBatch  [async]
Bandit.select_arm() -> Arm
Bandit.update(arm_id: str, reward: float) -> None
Bandit.snapshot() -> list[ArmStats]
SandboxRunner.run(candidate: Candidate, test_suite_id: str) -> TestResult [async]
RewardCalculator.calculate(batch: GenerationBatch, results: list[TestResult],
                           requested_count: int, *, elapsed_seconds: float) -> BatchReward
Evaluator.run(tasks: list[Task], policy, configuration) -> list[EvaluationRecord]
Plotter.render(records: list[EvaluationRecord], output_directory) -> list[path]
```

The orchestrator selects an arm, generates candidates, runs trusted tests for each
candidate, calculates one batch reward, and updates the learner exactly once.
Track batch IDs at the orchestration boundary to prevent duplicate updates.
Provider failures count as zero-pass-fraction missing slots; infrastructure failures abort
the batch without a learner update and are recorded separately.

## UCB and reward semantics

Use a stable arm order: zero-shot 1, 3, 5, then few-shot 1, 3, 5. Select each untried
arm before using `mean_reward + c * sqrt(log(total_pulls) / arm_pulls)`, with
`c >= 0` and default `sqrt(2)`. Break ties by stable arm order. Incremental mean:
`new_mean = old_mean + (reward - old_mean) / new_pulls`.

`UCBLearner(exploration_coefficient=sqrt(2))` accepts any finite nonnegative real
coefficient, including zero for greedy selection after initial exploration. It
implements the existing `Bandit` interface without changing shared model fields.
`select_arm()` and `scores()` are read-only; untried arms have infinite scores and
always take priority. Repeated selection before an update returns the same arm.
Counts represent completed reward updates, not reservations or in-flight batches.
`update(arm_id, reward)` accepts only finite real normalized rewards in [0, 1];
booleans, numeric strings, unknown arm IDs, and invalid numbers raise `ValueError`
without changing state. Supply `BatchReward.value`, never `raw_value`.

`snapshot()` returns a detached list of frozen `ArmStats` in canonical order;
`total_pulls` is the sum of their counts. `scores()` returns a detached mapping in
the same order. `reset()` clears all counts and means while retaining the configured
coefficient. State is in memory and intended for one sequential owner. The caller
handles batch deduplication and any concurrent access. The learner depends only on
shared contracts and does not generate, test, normalize rewards, or run evaluation.

For completed test runs with `total > 0`, candidate pass fraction is `passed / total`.
Timeouts, execution errors, missing candidates, and zero collected tests have pass
fraction 0. Test errors are included in total and never count as passed. Reject
duplicate or unrelated result IDs. Infrastructure errors abort without a learner
update; they are not evidence of code quality.

The assignment reward is `raw_value = max(candidate_rewards, default=0) - lambda * t`,
where `lambda >= 0` is the configured penalty per second and `t` is elapsed
wall-clock seconds for the entire batch from generation start through completion
of all candidate tests (including failures and orchestration overhead). A future
orchestrator supplies this measured duration explicitly; generation batch duration
alone excludes testing. All-generation-failure batches still incur elapsed time.

For UCB, fix a normalization horizon `T > 0` before an experiment and calculate
`L = -lambda * T`, then `value = (clip(raw_value, L, 1) - L) / (1 - L)`.
This maps to [0, 1] without changing the recorded raw assignment reward. When
`lambda = 0`, normalization is simply the best candidate fraction. When elapsed
time exceeds T, raw reward can fall below L and normalized value saturates at 0;
record both values so clipping is visible. Even zero raw reward maps above 0 when
lambda is positive; this is the intentional fixed affine scale. Use the same
lambda and T across arms, policies, and seeds; never fit bounds to observed runs.
Default values are lambda=0.01 per second and T=60 seconds, supplied explicitly
to `BestCandidateReward`. Report raw reward, normalized reward, best pass fraction,
and latency separately. Invalid or incomplete result sets raise `ValueError`;
infrastructure failures raise `InfrastructureFailure` and must not update UCB.

## Sandbox requirements

Run generated Python with trusted Pytest suites in disposable isolation, without
credentials, network access, or host filesystem access. Enforce CPU, memory,
wall-clock, process, and output limits and clean up after every run. The Docker
implementation keeps the trusted harness in a read-only image and expected test
values in supervisor memory, with no test or host bind mounts. Candidate workers
run under a separate unprivileged UID and return JSON values, never trusted test
reports. See [sandbox operation and limits](sandbox.md). Missing Docker/image,
unsupported isolation, malformed reports, or cleanup failure are infrastructure
errors; no generated code is ever executed on the host.

Dataset-specific typed contracts are additive in `contracts/datasets.py`:
`DatasetTask` associates Task with a disjoint split and demonstration-only reference;
`TestSuite` contains registered ID, task ID, visibility, function name, and bounded
JSON `TestCase` inputs/expectations. Generation contracts remain unchanged. The
dataset loader exposes demonstration examples separately; hidden fixtures are
withheld from prompts, not secret from repository readers.

## Offline evaluation

Use disjoint demonstration, development, and held-out test splits. Freeze model,
prompt templates, test suites, task order, and configuration for comparisons.
Reset learner state per run; use multiple recorded seeds. Evaluate UCB, seeded
uniform random, and all six fixed arms with the same tasks and round budget.
Report candidate counts alongside results because arms have different generation
costs. Report mean reward, any-candidate full-pass rate, latency, cumulative reward,
and arm frequencies. Save raw records and plots under ignored `artifacts/`.
Do not label estimated reward gaps as true regret without a defined oracle.

`RewardTable` and `RewardRow` in `evaluation/table.py` are additive offline schemas;
existing shared contracts stay unchanged. Each row holds a visible EvaluationRecord,
hidden results/reward, split, and collection duration. Metadata records explicit
simulated/measured mode, at least five unique seeds, fixed reward configuration,
dataset hash, and public run settings. Complete rectangular coverage is required;
rewards are recomputed to validate stored values. Infrastructure failures abort
collection, leaving partial rows that cannot be loaded as a complete table.

`OfflineEvaluator.run(tasks, policy, configuration)` looks up cached rows using
`seed`, `phase` (`development` or `test`), and `policy` label. It updates only in
development. `compare()` trains each seed independently, freezes policies, and
checks that held-out evaluation does not mutate statistics. UCB freezes to the
highest empirical mean; random retains its distribution. Best-fixed is chosen only
from development visible rewards; cheapest is zero-shot/one sample. All six fixed
arms are also reported. Hidden outcomes only audit the visible-selected candidate.
Mean/SD are calculated from seed-level means. See [CLI, budgets, and limitations](evaluation.md).

## HTTP boundary

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /api/v1/generate` | `task_id`, optional `seed`, required UUID `Idempotency-Key` header | `batch_id`, selected `arm`, candidates with test summaries, batch `reward`, provider/mode and update/replay flags |
| `GET /api/v1/learner` | None | Six arm statistics plus scores, `total_pulls`, last 100 measured update records |
| `GET /api/v1/tasks` | None | Task IDs, instructions, splits and learner-update eligibility; no tests or references |
| `GET /api/v1/health` | None | Docker readiness, provider identity, public reward parameters |
| `GET /api/v1/evaluations` | None | Configured opaque table IDs and the explicit simulated example |
| `POST /api/v1/evaluations` | `source_id`, optional development `train_rounds` (6–240) | Mode/provider, seed-level summary metrics, development curves, held-out frequencies and hidden audit metrics |

The server owns task/test lookup, arm selection, provider access, and execution.
Use structured errors `{error: {code, message, request_id}}`; distinguish invalid
requests, generation failures, and sandbox infrastructure failures. Transport status
codes and schemas are defined in `api/schemas.py` and exported as OpenAPI.
Frontend transport types in `frontend/src/api/schema.ts` are generated from that
schema, with snapshot consistency checked by tests. Views support empty, pending,
error, and success states. Offline comparison never updates the live learner.

Generation is serialized and committed through a durable SQLite request/batch
ledger. Identical retries return a cached response; conflicting or interrupted IDs
return 409. A successful development reward and its completed response commit
atomically, and learner state is rebuilt from unique committed batch updates.
Demonstration and held-out workspace runs never update the learner; held-out runs
use the largest empirical mean. The concrete runtime sandbox is always Docker,
with preflight before model calls; simulated evaluations have a separate explicit
source and never become measured generation. See [API operations](api.md).
