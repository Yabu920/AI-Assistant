# Local API and dashboard

## Start the application

Use Python 3.11+ and Node 20.19+ (or a current supported LTS). From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock.txt
Copy-Item .env.example .env
docker build -t assistant-sandbox:1 sandbox
$env:PYTHONPATH = 'backend/src'
python -m uvicorn assistant.api.main:app --host 127.0.0.1 --port 8000 --workers 1 --env-file .env
```

In a second terminal:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env.local
npm run dev
```

Open `http://127.0.0.1:5173`. API reference is at `http://127.0.0.1:8000/docs`.
On Linux/macOS activate with `source .venv/bin/activate`, use `cp` to copy files,
and `export PYTHONPATH=backend/src`. Uvicorn's explicit `--env-file` loads backend
configuration; Vite reads only the frontend's `.env.local`. The CLI workflows do
not load `.env` automatically. Keep both local environment files untracked.

The default mock provider returns placeholders, not task solutions. Testing those
placeholders in Docker is measured execution, not LLM performance. To enable a real
provider, configure `LLM_PROVIDER=http`, `MODEL_NAME`, `MODEL_API_KEY`, a supported
HTTPS `LLM_BASE_URL`, and explicitly set `API_ALLOW_HTTP=true` on the server. Model
calls may incur cost; tests never make them. Browser configuration is public and
must never contain credentials. No browser request can supply a model key, test
suite, arbitrary task prompt, executable command, or reward value.

The UI and read-only APIs work without Docker. Generation fails with HTTP 503
before provider creation/calls if the trusted Linux Docker environment is unavailable.
No host subprocess is used to execute candidate Python. Simulated evaluations are
explicitly requested and labeled, and never substitute for failed execution.

## HTTP contract

All routes are under `/api/v1`. OpenAPI is the authority for wire schemas.

| Method and route | Behavior |
| --- | --- |
| `GET /health` | Provider/model identity, Docker availability, generation readiness, public reward parameters |
| `GET /tasks` | Task IDs, instructions, splits, and whether they update the learner; no references or test cases |
| `POST /generate` | `{task_id, seed?}` and required UUID `Idempotency-Key` header; select strategy, generate, test in Docker, calculate reward, and atomically record one eligible update |
| `GET /learner` | Six arm statistics, nullable UCB scores, total update count, last 100 reward updates |
| `GET /evaluations` | Available opaque recorded-table IDs and the explicit simulated example |
| `POST /evaluations` | `{source_id, train_rounds?}`; replay a validated table with five or more seeds, returning summaries, curves, arm frequencies and hidden-audit metrics |

Generation responses include mode, provider identity, batch ID, selected arm,
candidate source and visible-test counts/status, raw/normalized reward, selected
candidate ID, update eligibility, and whether a previous response was replayed.
Only development tasks update the online learner. Demonstrations are practice;
held-out tasks use the highest learned empirical mean and remain frozen. Hidden
tests stay in the offline audit workflow. Timeouts and code failures produce zero
candidate fractions; infrastructure failures produce no learner update.

Error bodies use `{error: {code, message, request_id}}`. Validation errors never echo
raw input or headers; unexpected operation errors never expose exception text,
provider credentials, private tests, or server paths. Known errors use 404 for an
unknown task/source, 409 for a conflicting/interrupted request, 422 for invalid
input, and 503 for unavailable infrastructure or disabled HTTP generation.

## Durable idempotency and local state

`API_STATE_DB` defaults to ignored `artifacts/api/state.sqlite3`. SQLite stores
request fingerprints/responses and a unique batch update ledger. A successful
response and its reward update commit in one transaction. The learner is rebuilt
from this ledger, so successful retries and server restarts do not increment it
again. Concurrent generation requests are serialized. A UUID reused with different
input returns 409. Completed failures are also cached; use a new request ID for an
intentional new run after fixing infrastructure. Unknown network outcomes should
retry the same ID; the UI does this automatically on the next retry.

Requests interrupted before completion remain pending and return 409 rather than
automatically re-executing or updating. A new intentional run requires a new ID.
The ledger is not evicted or reset by the UI. Retain the database for the lifetime
of an experiment; deleting it discards both history and deduplication records.
Changing dataset, provider/model settings, UCB coefficient or sandbox/reward
configuration requires a new state database. API startup rejects incompatible
experiment fingerprints. Key rotation alone does not reset the experiment.

This application targets a single local operator, bound to loopback, with one
Uvicorn worker. There is no authentication or multi-user authorization layer.
Do not expose it as a public service without adding those controls. Default CORS
allows only the two localhost/127.0.0.1 Vite origins; a configured external
`FRONTEND_ORIGIN` replaces those defaults. Keep the SQLite state and generated
artifacts private. Schema export does not start application state or Docker.

## Recorded versus simulated learning views

Offline comparison never changes the live learner. The simulated example uses
synthetic binomial outcomes and invented latency; it makes no model calls and runs
no candidates. Every simulated panel/chart has a provenance badge. Measured source
panels retain provider identity so mock execution is not mistaken for model quality.

To expose a real collected table, use the existing CLI:

```powershell
$env:PYTHONPATH = 'backend/src'
python -m assistant.evaluation collect --provider mock --out artifacts/evaluations/docker-mock --seeds 0 1 2 3 4
```

Restart the API after collection. `EVALUATION_ROOT` registers up to 20 child
directories containing `table.json` (maximum 20 MB each). Only complete validated
tables matching the current dataset are admitted. File paths and metadata secrets
are never returned; clients select opaque IDs, not arbitrary filesystem paths.
Use the explicit HTTP flags in [offline evaluation instructions](evaluation.md)
for real LLM collection. The API does not launch bulk/paid table collection.

The learning dashboard shows live measured arm statistics and reward history
separately from offline development curves, frozen held-out comparisons, arm
frequencies and hidden-test gaps. Means/SD are computed across seeds. Hidden metrics
audit the candidate selected on visible tests; they never choose policies or train
them. A gap is a proxy-overfitting signal, not proof of intentional reward hacking.

## Validation and generated types

```powershell
$env:RUN_DOCKER_TESTS = '1'
python -m pytest -q
cd frontend
npm run generate:api
npm run build
npm run preview
```

`generate:api` exports `frontend/openapi.json` from the app factory and derives
`src/api/schema.ts` using locked `openapi-typescript`. Do not edit generated types
manually. Commit both snapshots when wire contracts change. An integration test
compares the OpenAPI snapshot against the live app schema. Builds type-check the
frontend before bundling it. The production output is `frontend/dist/` and contains
no server keys. Vite preview serves it locally; it still needs the FastAPI process.

API integration tests mock generation/Docker without executing source and cover all
arms, rewards, concurrent/restarted retries, infrastructure failure, validation,
CORS, held-out freezing, and simulated replay isolation. Actual container tests
skip when Docker/image is unavailable. A frontend build and HTTP smoke check do
not replace visual browser testing.

The final audit adds a reproducible transport check:

```powershell
python scripts/http_smoke.py --out artifacts/http-smoke
```

Build first and leave ports 8000/5173 free. The script owns temporary mock-only
servers and state, checks asset/schema responses, cached failures, conflicting IDs,
Docker fail-safe behavior and explicit simulated evaluation, and shuts down its
processes. It never generates or executes candidate code or calls an LLM.
HTTP readiness also checks the configured model/key; missing HTTP configuration
returns `provider_unconfigured` (503). Unexpected read errors use a sanitized JSON
500 response rather than leaking private diagnostics or returning an inconsistent
plain-text body. Restored runs are labeled as restored, without another update.

On managed Windows environments where `npm` incorrectly resolves to a JavaScript
file and exits without doing work, invoke its Node entry point explicitly:

```powershell
$npmCli = Join-Path (Split-Path (Get-Command node).Source) 'node_modules/npm/bin/npm-cli.js'
node $npmCli ci
node $npmCli run build
```
