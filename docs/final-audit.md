# Final assignment audit

The application was audited against `AGENTS.md` and the requirements in this
repository's assignment report. `main` was fast-forwarded to `feat/ui-integration`
before repairs. Feature branches and existing commit history were preserved.

The audited code/dependency revision is
`40afdaadc07f41b980b46fc19048c16cb6ca2ac7`. Evaluation artifacts were generated from
that clean revision. This report is a documentation-only follow-up; it does not
change the tested implementation.

## Observed checks

| Check | Result | Evidence / qualification |
| --- | --- | --- |
| Backend and API suite | **184 passed, 0 failed, 10 skipped** | Python 3.11, locked environment; `artifacts/final-audit/backend-junit.xml` |
| Docker integration tests | **10 skipped** | Opt-in enabled; Linux Docker daemon/image preflight unavailable |
| Docker availability | **Failed / unavailable** | Daemon connection failed even outside filesystem sandbox restrictions; no container execution attempted |
| Frontend validation | **Passed** | TypeScript checking and Vite production build; dashboard chart bundle loads separately |
| HTTP smoke | **Passed** | Production HTML/assets, live OpenAPI snapshot, task list, cached failure/conflicting ID, explicit simulated replay and unchanged live learner |
| SQLite / duplicate updates | **Passed** | Concurrent/restarted retries, unique batch IDs, conflicting/pending requests, rollback on serialization failure and duplicate-batch transaction |
| Python advisory scan | **Passed for the patched lock** | 34 pinned application packages, zero reported advisories; `python-audit-clean.json` |
| npm advisory scan | **Passed** | Locked frontend dependencies, zero reported advisories; `npm-audit.json` |
| Module independence / compilation | **Passed** | Contracts independent of features; generation/learner/testing import shared contracts rather than each other; compile check passed |
| Whitespace / staged secret-artifact checks | **Passed** | No environment secrets, dependency directories, runtime databases or generated candidate artifacts committed |
| Evaluation reproducibility | **Passed, simulated only** | Two runs: 16 byte-identical files, 720 table rows and 6,600 replay records |
| Measured collection fail-safe | **Passed** | CLI refused unavailable Docker with `InfrastructureFailure`; no completed measured table, model calls or candidate execution |
| Live container isolation / real LLM findings | **Pending** | Requires a running Linux Docker daemon, rebuilt trusted image and explicitly configured provider |
| Interactive desktop/mobile browser QA | **Pending** | No browser connected; build and transport checks do not prove rendering or interaction behavior |

The suite emitted one nonblocking Starlette warning about legacy `httpx` support
in TestClient. The tested client remains supported, but eventual migration to
`httpx2` is maintenance work. Matplotlib could not persist its font cache in the
protected user directory; all plots were still produced and byte-identical across
the two runs. A writable `MPLCONFIGDIR` avoids that environment warning.

## Confirmed findings and repairs

- Nested JSON output previously relied on Python equality, allowing `[true]` to
  match `[1]` and Boolean dictionary values to match integer counts. The trusted
  harness now checks types recursively. Positive and negative nested fixtures
  verify correctness without executing candidate source on the host.
- Deeply nested candidate JSON previously raised an unclassified `RecursionError`,
  treating bad output as infrastructure failure. It is now a candidate execution
  error, with zero candidate fraction, rather than an opportunity to avoid a bad
  learner observation.
- HTTP generation could appear enabled despite missing server-side model/key
  configuration. Readiness now checks those fields and returns a safe 503 before
  generation when configuration is incomplete.
- Unexpected read failures returned plain-text 500 bodies instead of the documented
  JSON envelope. A sanitized fallback error handler restores the API contract
  without returning private exception text.
- Cached workspace responses could retain a misleading "Learner updated" badge.
  They now display "Run restored" while preserving the original recorded outcome.
- The original installed Python dependency graph had 97 advisory records across
  eight packages, including duplicate records. Compatible patched packages were
  verified in a separate environment, security floors updated, and the complete
  validated set pinned in `requirements.lock.txt`. The trusted image's Pytest pin
  was updated too. Existing system packages were not altered.

Five new regression cases reproduced the incorrect behaviors before their fixes;
the final suite passes. SQLite already supplied the needed atomicity; added tests
confirmed rollback and uniqueness rather than changing its design. No redesign of
UCB, the reward formula, dataset splits, baseline policies or public wire fields
was required. OpenAPI/TypeScript snapshots remained compatible after regeneration.

## UCB, reward and leakage review

The six arms, initial exploration, score equation, incremental means, deterministic
ties and reset behavior match the documented contract. Rewards use the best
candidate fraction, not an average, minus lambda times elapsed seconds, with fixed
bounded UCB normalization. Invalid rewards and infrastructure failures do not
silently become learner observations.

The dataset has 30 distinct instructions and separate 6/12/12 task splits. Only
demonstrations supply prompt references. Server-side task selection never exposes
test cases or references, and candidates receive inputs without hidden expectations.
Offline policies train only on development visible rewards and remain frozen on
held-out tasks. Unit tests perturb hidden and held-out outcomes without changing
policy choices. Online held-out/demo runs and all offline replays leave the live
learner unchanged.

Baseline fairness is bounded: equal rounds are not equal candidates, tokens or
currency. Cheapest denotes zero-shot/one sample. Development-best fixed uses the
whole development table, an information advantage over sampled UCB observations.
Repeated training reuses cached cells. These limitations are disclosed rather than
presenting the best-fixed baseline as a held-out oracle or claiming true regret.

## SIMULATED artifact evidence — not model performance

Actual local outputs are under `artifacts/final-audit/` and remain ignored because
full records contain candidate source artifacts. The repository commits this
report, the assignment write-up, source, tests and dependency locks. Regenerate
the output files with the commands below.

The two output pairs `simulated-table-a/b` and `simulated-report-a/b` are identical
within the pinned environment. `reproducibility.json` records all 16 SHA-256 hashes.
Both manifests record a clean source state at the audited revision above.

| Artifact | SHA-256 |
| --- | --- |
| `simulated-table-a/table.json` | `2281531c957c7007d7a598a42a1f39f41319a0e8ddd59584fbb4fa6800fbdae7` |
| `simulated-report-a/summary.csv` | `e89d5131ea00adc49ac0437d5b91a762344fa14ed72e5759a8c66bb3156c96ab` |
| `simulated-report-a/hidden_audit.json` | `6636cb59baaca225e27a84e2bf054622938469ab609c6660ee4ce886b5a21de3` |
| `simulated-report-a/plots/learning_curves.png` | `5b6fc1c30aeb2fd883b0a1412603b01fed25bba707538aec760a57b73b81d158` |

Illustrative held-out aggregates below are **synthetic**, calculated from seeds
0–4, 120 development rounds and 12 held-out tasks per policy/seed. They validate
the reporting pipeline, not empirical superiority. The simulator explicitly
assumes different correctness probabilities and invented latencies for strategies.

| Policy | SIMULATED normalized reward, mean ± sample SD | SIMULATED raw reward, mean | Invented latency, mean seconds |
| --- | --- | --- | --- |
| UCB | 0.9723 ± 0.0297 | 0.9557 | 1.0979 |
| Uniform random | 0.9013 ± 0.0296 | 0.8421 | 0.7885 |
| Cheapest | 0.7325 ± 0.0622 | 0.5720 | 0.3019 |
| Development-best fixed | 0.9723 ± 0.0297 | 0.9557 | 1.0979 |

All six individual fixed controls, candidate counts, latency, cumulative rewards,
arm frequencies and hidden-test audits are included in the complete CSV/JSON/PNG
outputs. Hidden gaps are proxy-overfitting signals for the visible-selected
candidate, not evidence of deliberate reward hacking. Here those gaps are also
synthetic, not measured model behavior.

## Reproduce

Install `requirements.lock.txt` in a fresh Python 3.11+ virtual environment and run
`npm ci` in `frontend` first. Windows command-launcher troubleshooting and full
startup instructions are in [API setup](api.md).

```powershell
$env:RUN_DOCKER_TESTS = '1'
python -m pytest -q --junitxml=artifacts/backend-junit.xml
Remove-Item Env:RUN_DOCKER_TESTS
cd frontend
npm run generate:api
npm run build
cd ..
python scripts/http_smoke.py --out artifacts/reproduce/http
$env:PYTHONPATH = 'backend/src'
python -m assistant.evaluation simulate --out artifacts/reproduce/table-a --seeds 0 1 2 3 4 --time-penalty 0.01 --normalization-seconds 60
python -m assistant.evaluation evaluate --table artifacts/reproduce/table-a/table.json --out artifacts/reproduce/report-a --train-rounds 120 --exploration 1.4142135623730951
python -m assistant.evaluation simulate --out artifacts/reproduce/table-b --seeds 0 1 2 3 4 --time-penalty 0.01 --normalization-seconds 60
python -m assistant.evaluation evaluate --table artifacts/reproduce/table-b/table.json --out artifacts/reproduce/report-b --train-rounds 120 --exploration 1.4142135623730951
```

Use new output directory names for later runs. If the user font-cache directory is
not writable, set `MPLCONFIGDIR` to a writable ignored workspace directory before
plotting. Compare matching table/report files using SHA-256 (`Get-FileHash` on
Windows or `sha256sum` on Linux). Exact image/text hashes are environment-specific;
manifests retain Python/package versions and source/table hashes. The repeatability
claim here is for the same pinned Windows/Python environment, not every platform.

The audit used `npm audit --json` and an isolated `pip-audit` installation against
all entries in `requirements.lock.txt`, with `--no-deps --disable-pip` because the
complete transitive graph was already pinned. Scan outputs are point-in-time
evidence; zero reported advisories does not establish absence of vulnerabilities.
The original environment's findings remain in `python-audit.json`; the patched
results are in `python-audit-clean.json`.

## Pending empirical and deployment work

Rebuild the trusted Docker image from the audited Dockerfile before running the
container suite. Use a fresh experiment database when changing the runtime image
or code/prompt experiment, then perform real provider collection across the five
seeds. The measured attempt during this audit published only a failure record,
not measurements. No generated source ran on the host and no paid API calls were made.

Live isolation, image/OS security scanning, actual LLM quality/cost conclusions and
desktop/mobile browser behavior remain unverified here. Docker shares a kernel;
the application is local, single-worker and unauthenticated. The dependency lock
pins versions, not all platform wheel hashes. These deployment and methodological
limits are explicit, not silently treated as passed assignment evidence.
