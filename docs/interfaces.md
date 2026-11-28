# Shared interfaces (planned, not implemented)

These language-neutral contracts are the source of truth until typed Python models
and generated TypeScript transport types exist. All identifiers are strings, times
are nonnegative seconds, and rewards are finite values in [0, 1].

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
| BatchReward | `batch_id`, `arm_id`, `value`, `candidate_rewards`; includes zero for each missing candidate slot |
| ArmStats | `arm_id`, `pulls`, `mean_reward`; initial pulls and mean are zero |
| EvaluationRecord | `run_id`, `task_id`, `policy`, `seed`, `arm_id`, `batch`, `test_results`, `reward`, `model_name`, `configuration` |

Errors must be sanitized before logging or returning them to the browser. Source
code, test contents, and provider responses are untrusted data, never instructions
to the orchestration layer.

## Module boundaries

Signatures describe interfaces only; persistence and concrete classes are deferred.

```text
CodeGenerator.generate(request: GenerationRequest) -> GenerationBatch  [async]
Bandit.select_arm() -> Arm
Bandit.update(arm_id: str, reward: float) -> None
Bandit.snapshot() -> list[ArmStats]
SandboxRunner.run(candidate: Candidate, test_suite_id: str) -> TestResult [async]
RewardCalculator.calculate(batch: GenerationBatch, results: list[TestResult],
                           requested_count: int) -> BatchReward
Evaluator.run(tasks: list[Task], policy, configuration) -> list[EvaluationRecord]
Plotter.render(records: list[EvaluationRecord], output_directory) -> list[path]
```

The orchestrator selects an arm, generates candidates, runs trusted tests for each
candidate, calculates one batch reward, and updates the learner exactly once.
Track batch IDs at the orchestration boundary to prevent duplicate updates.
Provider failures count as zero-reward missing slots; infrastructure failures abort
the batch without a learner update and are recorded separately.

## UCB and reward semantics

Use a stable arm order: zero-shot 1, 3, 5, then few-shot 1, 3, 5. Select each untried
arm before using `mean_reward + c * sqrt(log(total_pulls) / arm_pulls)`, with
`c >= 0` and default `sqrt(2)`. Break ties by stable arm order. Incremental mean:
`new_mean = old_mean + (reward - old_mean) / new_pulls`.

For completed test runs with `total > 0`, candidate reward is `passed / total`.
Timeouts, execution errors, missing candidates, and zero collected tests score 0.
Batch reward is the arithmetic mean across the **requested** candidate slots.
Test errors are included in total and never count as passed. Reject duplicate or
unrelated result IDs. Infrastructure errors are not evidence of code quality.
Keep cost and latency as separate metrics initially; cost penalties are deferred.

## Sandbox requirements

Run generated Python with trusted Pytest suites in disposable isolation, without
credentials, network access, or host filesystem access. Enforce CPU, memory,
wall-clock, process, and output limits and clean up after every run. Use a read-only
test mount and a controlled result channel; do not trust candidate stdout as test
results. A concrete sandbox technology is deliberately not selected yet.

## Offline evaluation

Use disjoint demonstration, development, and held-out test splits. Freeze model,
prompt templates, test suites, task order, and configuration for comparisons.
Reset learner state per run; use multiple recorded seeds. Evaluate UCB, seeded
uniform random, and all six fixed arms with the same tasks and round budget.
Report candidate counts alongside results because arms have different generation
costs. Report mean reward, any-candidate full-pass rate, latency, cumulative reward,
and arm frequencies. Save raw records and plots under ignored `artifacts/`.
Do not label estimated reward gaps as true regret without a defined oracle.

## Planned HTTP boundary

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /api/v1/generate` | `task_id`, optional `seed`; task must be registered server-side | `batch_id`, selected `arm`, candidate code and test summaries, batch `reward` |
| `GET /api/v1/learner` | None | `arms: list[ArmStats]`, `total_pulls` |

The server owns task/test lookup, arm selection, provider access, and execution.
Use structured errors `{error: {code, message, request_id}}`; distinguish invalid
requests, generation failures, and sandbox infrastructure failures. Transport status
codes and concrete schemas will be finalized with API implementation. Frontend
views must support pending, success, and error states. Offline evaluation remains
a separate workflow. No routes or client functions exist in this foundation.
