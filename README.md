# Adaptive AI Code Generation Assistant

An adaptive code generation research project using UCB reinforcement learning
(a multi-armed bandit) and automated unit testing.

**Status:** foundation only. No generation, learner, sandbox, API endpoints,
evaluation runner, or frontend application is implemented yet.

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
`cp .env.example .env`. Configuration is documented but not loaded yet.
Keep real keys in your local environment or ignored `.env` files.

Run `python -m pytest` once tests are implemented. An empty scaffold currently
collects no tests (Pytest exit code 5). Frontend dependencies, build tooling,
and launch commands will be added with the first UI implementation.

## Project requirements

- Support exactly six arms: zero-shot and few-shot, each with 1, 3, or 5 candidates.
  Candidate count is independent of the number of few-shot demonstrations.
- Use UCB to select an arm and update it once per completed generation batch.
- Evaluate generated Python against trusted unit tests inside a resource-limited,
  isolated sandbox; never execute generated code in the API or learner process.
- Calculate bounded rewards from test outcomes with explicit failure handling.
- Compare UCB with uniform random and each of the six fixed-arm baselines.
- Report quality, candidate cost, latency, arm selection counts, and reward curves
  using reproducible offline tasks and seeds.
- Connect React to FastAPI through versioned JSON contracts; keep model credentials
  and trusted tests on the server.

See [shared interfaces](docs/interfaces.md) for the planned contracts and
[AGENTS.md](AGENTS.md) for contributor requirements. Keep this foundation small;
do not add product features until explicitly requested.
