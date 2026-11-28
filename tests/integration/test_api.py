import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from assistant.api.app import create_app
from assistant.api.schemas import GenerateInput
from assistant.api.settings import Settings
from assistant.contracts.models import GenerationBatch, TestResult as Result
from assistant.generation import GenerationService, MockProvider, ProviderConfig


class FakeSandbox:
    def __init__(self, *, available=True, status="completed"):
        self.ready, self.status = available, status
        self.calls = 0

    def available(self):
        return self.ready

    async def run(self, candidate, test_suite_id):
        self.calls += 1
        await asyncio.sleep(0.001)
        return Result(candidate_id=candidate.id, status=self.status, passed=2, failed=0,
                      errors=0, total=2, duration_seconds=0)


class CountingGenerator(GenerationService):
    def __init__(self):
        super().__init__(MockProvider())
        self.calls = 0

    async def generate(self, request):
        self.calls += 1
        await asyncio.sleep(0.01)
        return await super().generate(request)


@pytest.fixture
def setup(tmp_path):
    settings = Settings(state_db=tmp_path / "state.sqlite3", evaluation_root=tmp_path / "evaluations")
    sandbox, generator = FakeSandbox(), CountingGenerator()
    app = create_app(settings, sandbox=sandbox, generator=generator, provider_config=ProviderConfig())
    return app, settings, sandbox, generator


def generate(client, *, key=None, task="sum_even", seed=42):
    return client.post("/api/v1/generate", json={"task_id": task, "seed": seed},
                       headers={"Idempotency-Key": key or str(uuid4())})


def test_tasks_health_and_empty_learner_do_not_expose_private_data(setup):
    app, _, sandbox, generator = setup
    with TestClient(app) as client:
        tasks = client.get("/api/v1/tasks")
        assert tasks.status_code == 200 and len(tasks.json()["tasks"]) == 30
        for field in ("reference_code", '"cases"', '"expected"', "api_key"):
            assert field not in tasks.text
        assert client.get("/api/v1/health").json()["model_name"] == "mock-placeholder-not-an-LLM"
        state = client.get("/api/v1/learner").json()
        assert state["total_pulls"] == 0 and len(state["arms"]) == 6
        assert all(arm["ucb_score"] is None for arm in state["arms"])
        assert sandbox.calls == generator.calls == 0


def test_all_six_strategies_integrate_and_update_once(setup):
    app, _, sandbox, generator = setup
    with TestClient(app) as client:
        ids = []
        for mode in ("zero_shot", "few_shot"):
            for samples in (1, 3, 5):
                response = generate(client)
                assert response.status_code == 200, response.text
                data = response.json()
                assert data["mode"] == "measured" and data["provider"] == "mock"
                assert data["arm"]["id"] == f"{mode}_{samples}"
                assert len(data["candidates"]) == samples
                assert data["learner_updated"] and 0 <= data["reward"]["value"] <= 1
                ids.append(data["batch_id"])
        state = client.get("/api/v1/learner").json()
        assert len(set(ids)) == state["total_pulls"] == generator.calls == 6
        assert sandbox.calls == 18
        assert all(arm["pulls"] == 1 for arm in state["arms"])


def test_retry_and_restart_are_deduplicated(setup):
    app, settings, sandbox, generator = setup
    key = str(uuid4())
    with TestClient(app) as client:
        first = generate(client, key=key).json()
        retry = generate(client, key=key).json()
        assert retry["batch_id"] == first["batch_id"] and retry["replayed"]
        assert client.get("/api/v1/learner").json()["total_pulls"] == 1
        assert generate(client, key=key, seed=99).status_code == 409
    restarted = create_app(settings, sandbox=sandbox, generator=generator, provider_config=ProviderConfig())
    with TestClient(restarted) as client:
        assert generate(client, key=key).json()["replayed"]
        assert client.get("/api/v1/learner").json()["total_pulls"] == 1
    assert generator.calls == 1


def test_concurrent_duplicate_requests_only_execute_once(setup):
    app, _, _, generator = setup
    with TestClient(app) as client:
        key = str(uuid4())
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: generate(client, key=key), range(2)))
        assert all(r.status_code == 200 for r in responses)
        assert len({r.json()["batch_id"] for r in responses}) == 1
        assert generator.calls == client.get("/api/v1/learner").json()["total_pulls"] == 1


def test_interrupted_request_is_not_reexecuted(setup):
    app, _, _, generator = setup
    with TestClient(app) as client:
        key = str(uuid4())
        app.state.service.ledger.claim(key, GenerateInput(task_id="sum_even").model_dump_json())
        assert generate(client, key=key).status_code == 409
        assert generator.calls == 0


@pytest.mark.parametrize("task", ["add", "palindrome"])
def test_demo_and_held_out_do_not_update_learner(setup, task):
    app, _, _, _ = setup
    with TestClient(app) as client:
        response = generate(client, task=task)
        assert response.status_code == 200 and not response.json()["learner_updated"]
        assert client.get("/api/v1/learner").json()["total_pulls"] == 0


def test_unavailable_docker_fails_before_generation_and_caches_failure(setup):
    app, _, sandbox, generator = setup
    sandbox.ready = False
    with TestClient(app) as client:
        key = str(uuid4())
        assert generate(client, key=key).status_code == 503
        sandbox.ready = True
        assert generate(client, key=key).status_code == 503
        assert generator.calls == 0
        assert generate(client).status_code == 200
        assert client.get("/api/v1/learner").json()["total_pulls"] == 1


def test_infrastructure_failure_does_not_update(setup):
    app, _, sandbox, _ = setup
    sandbox.status = "infrastructure_error"
    with TestClient(app) as client:
        assert generate(client).status_code == 503
        assert client.get("/api/v1/learner").json()["total_pulls"] == 0


def test_provider_errors_are_sanitized_and_never_expose_secrets(setup):
    app, _, _, _ = setup
    class Broken:
        async def generate(self, request):
            raise RuntimeError("private-unit-credential")
    with TestClient(app) as client:
        app.state.service.generator = Broken()
        response = generate(client)
        assert response.status_code == 500 and "private-unit-credential" not in response.text
        assert client.get("/api/v1/learner").json()["total_pulls"] == 0


def test_http_requires_server_opt_in(setup):
    _, settings, sandbox, generator = setup
    app = create_app(settings, sandbox=sandbox, generator=generator,
                     provider_config=ProviderConfig(provider="http", model="unit-model", api_key=SecretStr("private-unit-credential")))
    with TestClient(app) as client:
        assert not client.get("/api/v1/health").json()["generation_enabled"]
        response = generate(client)
        assert response.status_code == 503 and generator.calls == 0
        assert "private-unit-credential" not in response.text


def test_validation_and_unknown_task_are_safe(setup):
    app, _, _, _ = setup
    with TestClient(app) as client:
        assert generate(client, task="missing").status_code == 404
        invalid = client.post("/api/v1/generate", json={"task_id": "sum_even", "api_key": "private-unit-credential"},
                              headers={"Idempotency-Key": "private-unit-credential"})
        assert invalid.status_code == 422 and "private-unit-credential" not in invalid.text
        assert generate(client, seed=-1).status_code == 422


def test_simulated_evaluation_does_not_touch_live_learner_or_sandbox(setup):
    app, _, sandbox, generator = setup
    sandbox.ready = False
    with TestClient(app) as client:
        assert client.get("/api/v1/evaluations").json()["sources"][0]["mode"] == "simulated"
        body = {"source_id": "simulation", "train_rounds": 6}
        report = client.post("/api/v1/evaluations", json=body)
        assert report.status_code == 200, report.text
        data = report.json()
        assert data["source"]["mode"] == "simulated" and len(data["source"]["seeds"]) == 5
        assert len({m["policy"] for m in data["summary"]}) == 10
        assert client.post("/api/v1/evaluations", json=body).json() == data
        assert client.get("/api/v1/learner").json()["total_pulls"] == sandbox.calls == generator.calls == 0
        assert client.post("/api/v1/evaluations", json={"source_id": "../../.env"}).status_code == 404
        assert client.post("/api/v1/evaluations", json={"source_id": "simulation", "train_rounds": 10000}).status_code == 422


def test_cors_allows_local_frontend_only(setup):
    with TestClient(setup[0]) as client:
        for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            response = client.get("/api/v1/tasks", headers={"Origin": origin})
            assert response.headers["access-control-allow-origin"] == origin
        response = client.options("/api/v1/generate", headers={"Origin": "https://untrusted.example", "Access-Control-Request-Method": "POST"})
        assert response.status_code == 400


def test_openapi_snapshot_matches_and_has_no_private_config():
    schema = create_app(Settings()).openapi()
    path = Path(__file__).resolve().parents[2] / "frontend" / "openapi.json"
    assert json.loads(path.read_text()) == schema
    assert "api_key" not in json.dumps(schema)


def test_generation_failures_score_missing_slots_without_running_code(setup):
    app, _, sandbox, _ = setup
    class EmptyGenerator:
        async def generate(self, request):
            return GenerationBatch(id=str(uuid4()), task_id=request.task.id, arm_id=request.arm.id,
                                   candidates=(), duration_seconds=0, error="sample_1:provider_error")
    with TestClient(app) as client:
        app.state.service.generator = EmptyGenerator()
        response = generate(client)
        assert response.status_code == 200
        assert response.json()["candidates"] == [] and response.json()["reward"]["raw_value"] <= 0
        assert sandbox.calls == 0
        assert client.get("/api/v1/learner").json()["total_pulls"] == 1


def test_recorded_sources_are_opaque_and_project_only_public_fields(setup):
    from assistant.evaluation.collection import simulate_table
    from assistant.evaluation.table import save_table
    from assistant.datasets import load_dataset
    _, settings, sandbox, generator = setup
    table = simulate_table(load_dataset())
    table.metadata.configuration["private-test-value"] = "must-not-be-returned"
    directory = settings.evaluation_root / "fixture"
    directory.mkdir(parents=True)
    save_table(table, directory / "table.json")
    app = create_app(settings, sandbox=sandbox, generator=generator, provider_config=ProviderConfig())
    with TestClient(app) as client:
        sources = client.get("/api/v1/evaluations")
        recorded = next(s for s in sources.json()["sources"] if s["id"] != "simulation")
        assert "must-not-be-returned" not in sources.text and "fixture" not in recorded["id"]
        assert recorded["mode"] == "simulated"
        report = client.post("/api/v1/evaluations", json={"source_id": recorded["id"], "train_rounds": 6})
        assert report.status_code == 200 and "must-not-be-returned" not in report.text
        assert sandbox.calls == generator.calls == 0


def test_changed_reward_configuration_requires_a_new_state_database(setup):
    app, settings, sandbox, generator = setup
    with TestClient(app) as client:
        assert generate(client).status_code == 200
    changed = create_app(settings.model_copy(update={"time_penalty": 0.1}), sandbox=sandbox,
                         generator=generator, provider_config=ProviderConfig())
    with pytest.raises(RuntimeError, match="configuration changed"):
        with TestClient(changed):
            pass


def test_incomplete_http_configuration_is_not_ready_or_executed(setup):
    _, settings, sandbox, generator = setup
    app = create_app(settings.model_copy(update={"allow_http": True}), sandbox=sandbox,
                     generator=generator, provider_config=ProviderConfig(provider="http"))
    with TestClient(app) as client:
        assert not client.get("/api/v1/health").json()["generation_enabled"]
        response = generate(client)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "provider_unconfigured"
        assert generator.calls == sandbox.calls == 0


def test_unexpected_read_errors_follow_safe_json_contract(setup, monkeypatch):
    app, _, _, _ = setup
    with TestClient(app, raise_server_exceptions=False) as client:
        def broken():
            raise RuntimeError("private-unit-credential")
        monkeypatch.setattr(app.state.service, "learner_response", broken)
        response = client.get("/api/v1/learner")
        assert response.status_code == 500 and "private-unit-credential" not in response.text
        assert response.json()["error"]["code"] == "operation_failed"
