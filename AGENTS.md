# Contributor instructions

## Scope

This repository is the foundation for an Adaptive AI Code Generation Assistant
using UCB reinforcement learning and automated unit testing. Keep changes small
and modular. Do not implement features during scaffold-only tasks.

## Architecture and shared interfaces

- Treat `docs/interfaces.md` as the shared contract for all modules.
- Put shared Python models/protocols in `backend/src/assistant/contracts`.
  Contracts must not depend on generation, learner, testing, evaluation, or API.
- Generation, learner, and testing depend on contracts, not on each other.
  API and offline evaluation orchestrate these modules.
- Keep provider SDK details inside generation; keep execution details in testing.
- Keep offline baselines and plotting separate from the online learner.
- The frontend uses versioned HTTP JSON only; derive TypeScript transport types
  from FastAPI OpenAPI when endpoints exist instead of maintaining divergent schemas.
- Update the interface document with any contract change and all affected callers.

## Requirements

- Python/FastAPI/NumPy/Pytest backend; React/TypeScript/Tailwind frontend.
- Six arms: `{zero_shot, few_shot} x {1, 3, 5}` candidate samples.
- Deterministic UCB initialization/ties, bounded rewards, and one update per batch.
- Reward design: best candidate test-pass fraction minus lambda times elapsed
  seconds; record raw reward and use the fixed bounded normalization documented
  in `docs/interfaces.md` for UCB. Do not average candidate fractions.
- Separate demonstrations, development tasks, and held-out evaluation tasks.
- Compare uniform random and all fixed arms under documented equal budgets.
- Record seeds, configuration, model identity, counts, timings, and errors.
- Offline comparisons use at least five seeds, train only on development visible
  rewards, and freeze policies before held-out evaluation. Hidden tests are audit
  data only. Label every table, log, and plot as simulated or measured; never turn
  unavailable Docker runs into simulated measurements.
- Never execute generated code directly on the host. A subprocess alone is not
  a security sandbox. Require isolation, no network, and CPU/memory/time/output limits.
- Never commit secrets, `.env`, real credentials, generated code artifacts, or private
  datasets. `.env.example` contains placeholders only; browser variables are public.

## Validation

For future implementation, add focused tests for UCB selection/update, reward edge
cases, sandbox failures, and API contracts. Mock model calls in unit tests; require
explicit configuration for paid calls and sandbox integration tests. Run relevant
checks before committing, inspect the staged diff for secrets, and document any
checks that could not run. Do not claim an empty test suite verifies features.
