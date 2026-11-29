# Adaptive AI Code Generation Assistant

An adaptive code generation research project using UCB reinforcement learning
(a multi-armed bandit) and automated unit testing.

**Status:** typed contracts, code generation, the UCB learner, toy dataset, Docker
sandbox, and reward calculation are implemented,
with six strategies, prompt templates, source extraction, and configurable mock/HTTP
providers. Offline table collection, frozen policy comparisons, plots, a versioned
FastAPI API, and a responsive React dashboard are implemented.

## Stack

Python 3.11+, FastAPI, NumPy, Pytest, and Matplotlib; React, TypeScript, and
Tailwind CSS, Vite, and Recharts for the frontend.

## Layout

```text
backend/src/assistant/
  contracts/       Shared data models and protocol definitions
  datasets/        Task split and trusted JSON test-suite loading
  generation/      Model adapter, prompt strategies, candidate sampling
  learner/         UCB selection and incremental reward statistics
  testing/         Isolated test execution and reward calculation
  evaluation/      Offline runs, baselines, metrics, and plots
    baselines/
    plots/
  api/             FastAPI schemas, routes, and orchestration
frontend/src/
  api/             Typed API client and transport models
  components/      Reusable React components
  features/        Generation and evaluation views
  styles/          Tailwind entry styles
tests/
  unit/
  integration/
data/              Dataset format notes; local datasets stay untracked
sandbox/           Trusted container harness and Dockerfile
artifacts/         Ignored generated results, logs, and plots
docs/interfaces.md Shared module and API contract
```

## Local preparation

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock.txt
Copy-Item .env.example .env
```

On macOS/Linux, activate with `source .venv/bin/activate` and copy with
`cp .env.example .env`. Provider configuration reads environment variables;
`.env` files are not loaded automatically.
Keep real keys in your local environment or ignored `.env` files.

Run `python -m pytest` for unit/API tests; all provider calls use mocks.

## API and dashboard setup

From the root with the Python environment active:

```powershell
docker build -t assistant-sandbox:1 sandbox
$env:PYTHONPATH = 'backend/src'
python -m uvicorn assistant.api.main:app --host 127.0.0.1 --port 8000 --workers 1 --env-file .env
```

In a second terminal, using Node 20.19+:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env.local
npm run dev
```

Visit `http://127.0.0.1:5173`; API docs are at `http://127.0.0.1:8000/docs`.
The code workspace shows task selection, UCB strategy, code, tests and rewards.
The learning dashboard separates online measured statistics from offline frozen
policy comparisons and hidden-test analysis. Simulated reports are always labeled.
Generation stops safely when Docker is unavailable; the dashboard and explicit
simulation remain usable. Default generation uses a mock provider, not a real LLM.

Server credentials stay in `.env` or the process environment. Real HTTP calls
require both `LLM_PROVIDER=http` and `API_ALLOW_HTTP=true`, plus a model/key.
The frontend's `.env.local` contains only the public API URL. Persistent SQLite
request/batch records prevent duplicate learner updates, including across retries
and restarts. Only development tasks update the live learner.

Use `npm run generate:api` after wire-schema changes and `npm run build` to type-check
and build the frontend. See [API setup, endpoints, state, and safety](docs/api.md)
for environment configuration, recorded result sources, and verification commands.

## Project requirements

- Support exactly six arms: zero-shot and few-shot, each with 1, 3, or 5 candidates.
  Candidate count is independent of the number of few-shot demonstrations.
- Use UCB to select an arm and update it once per completed generation batch.
- Evaluate generated Python against trusted unit tests inside a resource-limited,
  isolated sandbox; never execute generated code in the API or learner process.
- Design reward as the best candidate test-pass fraction minus lambda times elapsed
  seconds; record raw reward and normalize to [0, 1] for UCB using fixed bounds.
- Compare UCB with uniform random and each of the six fixed-arm baselines.
- Report quality, candidate cost, latency, arm selection counts, and reward curves
  using reproducible offline tasks and seeds.
- Connect React to FastAPI through versioned JSON contracts; keep model credentials
  and trusted tests on the server.

See [shared interfaces](docs/interfaces.md) for the planned contracts and
[AGENTS.md](AGENTS.md) for contributor requirements.

## Code generation

With `backend/src` on `PYTHONPATH`, use the async service from Python:

```python
from assistant.contracts.models import ARMS, GenerationRequest, Task
from assistant.generation import GenerationService, MockProvider

request = GenerationRequest(
    task=Task(id="identity", instruction="Write identity(x).", test_suite_id="identity-tests"),
    arm=ARMS[0],  # zero_shot_1; ARMS contains all six strategies in stable order
    seed=42,
)
# Inside an async caller:
# batch = await GenerationService(MockProvider()).generate(request)
```

Few-shot requests require one or more `Example` values in `examples`; their count
is independent of candidate count. `create_provider()` defaults to mock and reads
`LLM_PROVIDER` from the environment. Explicitly choosing `http` requires
`MODEL_NAME` and `MODEL_API_KEY`; it uses an HTTPS OpenAI-compatible chat completions
endpoint configured by `LLM_BASE_URL`. It makes one request per candidate with
seeds `seed + sample_index`, a per-request timeout, and no automatic retries.
Remote servers must support the configured fields; seeds do not guarantee remote
determinism. No live provider calls are made by tests.

The mock returns deterministic placeholder Python based on prompt and seed; it
does not solve tasks. Batch/candidate IDs are unique per invocation and wall-clock
timings vary. The generator accepts raw Python or one Python/unlabeled fenced block,
checks syntax using `ast.parse`, and returns source without executing it. Syntax
validation does not establish correctness or safety. Failed samples are omitted,
sanitized errors identify their slots, and later samples are still attempted.
Batch duration measures generation, extraction, and failures together. Cancellation
propagates. Candidate execution is available only through the isolated Docker runner.

## UCB learning

```python
from assistant.learner import UCBLearner

learner = UCBLearner(exploration_coefficient=2 ** 0.5)
arm = learner.select_arm()
# Once a batch has a normalized reward (illustrative value only):
learner.update(arm.id, 0.8)
stats = learner.snapshot()  # Six frozen ArmStats in stable strategy order.
scores = learner.scores()  # Untried arms have infinite priority.
total = learner.total_pulls
learner.reset()
```

The learner first tries each arm in stable order, then selects the largest UCB
score, breaking ties in that same order. Selection does not reserve an arm or
increment counts; update once per completed batch before the next selection.
Reward must already be normalized to [0, 1] according to the documented reward
design. Invalid updates leave state unchanged. The exploration coefficient is a
constructor option; environment variables are not loaded by the learner. State is
local to each instance and reset retains its coefficient. Tests use synthetic
reward streams only.

## Testing and rewards

`assistant.datasets.load_dataset()` loads separate demonstration, development, and
held-out task splits with visible and hidden JSON test suites. Only demonstration
references enter few-shot prompts. `DockerSandboxRunner` implements isolated testing;
`BestCandidateReward` implements best pass fraction minus the elapsed-time penalty
and the documented bounded UCB normalization. Existing contract fields and method
signatures are preserved.

Build the trusted local image with `docker build -t assistant-sandbox:1 sandbox`.
The runner requires a Linux Docker daemon and supported resource controls; it
returns an infrastructure error if unavailable and never falls back to host
execution. See [sandbox setup, limits, and tests](docs/sandbox.md) and
[dataset notes](data/README.md). Run `python -m pytest -q` for all unit tests;
set `RUN_DOCKER_TESTS=1` to include container integration tests. Unavailable Docker
or a missing local image causes explicit integration skips.

## Offline evaluation

The dataset has 30 tasks (6 demonstration, 12 development, 12 held-out), each with
visible and hidden suites. The evaluation CLI collects paired reward tables through
Docker, trains policies on development visible rewards, freezes them for held-out
tasks, and compares UCB, random, cheapest, development-best fixed, and all six fixed
arms over at least five seeds. Reports include CSV/JSON logs, mean ± seed SD,
learning/latency/arm-frequency plots, and a visible-versus-hidden reward-proxy audit.

```powershell
$env:PYTHONPATH = 'backend/src'
python -m assistant.evaluation simulate --out artifacts/simulated-table --seeds 0 1 2 3 4
python -m assistant.evaluation evaluate --table artifacts/simulated-table/table.json --out artifacts/simulated-report --train-rounds 120
```

These commands produce **SIMULATED** outcomes and latencies for pipeline checks,
with no model calls or candidate execution. Measured collection requires Docker
and never substitutes simulation when unavailable. See [reproducible commands,
measured collection, and interpretation](docs/evaluation.md). Artifacts stay ignored;
no measured model results are claimed by the synthetic example.

## Assignment deliverables and final verification

See [assignment report](docs/assignment-report.md) for the architecture, algorithm,
reward design, dataset separation, experimental protocol and limitations, and
[final audit](docs/final-audit.md) for observed check results and artifact hashes.
These reports distinguish implemented behavior from pending empirical validation.
`requirements.lock.txt` pins the security-audited Python dependency set;
`requirements.txt` defines its compatible maintenance ranges and security floors.
Install the lock before reproducing the audit; the previous system environment
was not modified by the isolated validation run.

Reproduce the HTTP transport check after building the frontend:

```powershell
python scripts/http_smoke.py --out artifacts/http-smoke
```

It starts temporary local servers with a temporary SQLite database and a mock-only
configuration, checks production assets/API contracts and an explicit simulated
comparison, then stops its own servers. It makes no model calls and executes no
candidate source. Ports 8000 and 5173 must be free. It does not verify browser rendering.

Use a fresh `API_STATE_DB` when changing models or experiment configuration. After
updating the sandbox harness, rebuild the image and use a new experiment database;
an existing Docker image tag does not update itself. Container tests and measured
experiments require a working Linux Docker daemon, never a host fallback.

### Windows without local Docker

For a mock-only local demo, open two PowerShell terminals in the repository.
Start the backend in the first and the frontend in the second:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-windows.ps1 -Service Backend
# In a separate terminal:
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-windows.ps1 -Service Frontend
```

Use `-Install` on either command to reinstall dependencies from its lock file.
The execution-policy option applies only to that PowerShell process. The helper
does not load credentials from `.env`, modify the existing experiment database,
or enable paid HTTP calls. It uses a separate ignored Windows demo database and
loopback ports 8000 and 5173. Stop each server with Ctrl+C. Open
http://127.0.0.1:5173, choose the Learning dashboard, and run the explicitly
simulated comparison. Live generation remains unavailable without Docker.


You can start the API and dashboard on Windows without Docker to inspect tasks,
the empty learner and explicitly simulated offline comparisons. Follow the setup
above, but omit `docker build` and start Uvicorn and Vite as shown. The API reports
Docker unavailable and generation returns 503 before calling a provider; candidate
execution and measured reward collection require a working Docker sandbox.

For cloud isolation tests, the workflow must first exist on the repository's
default branch: GitHub does not expose `workflow_dispatch` for a workflow that
exists only on a feature branch. After the workflow is added to the default branch,
open **Actions → Cloud testing → Run workflow**, choose the intended branch, and
run it manually. Download the `cloud-testing-<run id>-<attempt>`
artifact from the completed run. It contains Docker/build/test logs, JUnit XML,
and five-seed **simulated** reward tables, CSV/JSON reports and plots. The job fails
if Docker tests are skipped, absent or fail. Simulation does not make model calls,
measure LLM performance, or execute generated code. The cloud job does not supply
Docker to the local Windows app; locally generated code still requires Docker.
