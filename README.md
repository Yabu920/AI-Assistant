# Adaptive AI Code Generation Assistant

An adaptive code generation research project using UCB reinforcement learning
(a multi-armed bandit) and automated unit testing.

**Status:** typed contracts, code generation, and the UCB learner are implemented,
with six strategies, prompt templates, source extraction, and configurable mock/HTTP
providers. Sandbox, API endpoints, evaluation runner, and frontend remain future phases.

## Stack

Python 3.11+, FastAPI, NumPy, Pytest, and Matplotlib; React, TypeScript, and
Tailwind CSS for the planned frontend.

## Layout

```text
backend/src/assistant/
  contracts/       Shared data models and protocol definitions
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
artifacts/         Ignored generated results, logs, and plots
docs/interfaces.md Shared module and API contract
```

## Local preparation

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS/Linux, activate with `source .venv/bin/activate` and copy with
`cp .env.example .env`. Provider configuration reads environment variables;
`.env` files are not loaded automatically.
Keep real keys in your local environment or ignored `.env` files.

Run `python -m pytest` for unit tests; all provider calls use mocks. Frontend dependencies, build tooling,
and launch commands will be added with the first UI implementation.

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
propagates. Reward calculation and generated-code execution are not implemented.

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
reward streams only; no generated-code testing or evaluation runner is included.
