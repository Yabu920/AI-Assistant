"""Application orchestration; concrete module details stay behind existing contracts."""

import asyncio
from collections import defaultdict
import hashlib
import json
from math import isfinite
from time import perf_counter

import numpy as np

from assistant.contracts.models import ARMS, GenerationRequest
from assistant.datasets import load_dataset
from assistant.evaluation.collection import simulate_table
from assistant.evaluation.reporting import scalar_row, summarize
from assistant.evaluation.runner import compare
from assistant.evaluation.table import dataset_hash, load_table
from assistant.generation import GenerationService, ProviderConfig, create_provider
from assistant.learner import UCBLearner
from assistant.testing import BestCandidateReward, DockerSandboxRunner, InfrastructureFailure, SandboxConfig

from .ledger import RequestLedger
from .schemas import (
    ArmView, CandidateView, CurvePoint, EvaluationResponse, EvaluationSource, FrequencyPoint,
    GenerateResponse, HistoryPoint, LearnerResponse, MetricSummary,
)


class ApplicationError(RuntimeError):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


class ApplicationService:
    def __init__(self, settings, *, sandbox=None, generator=None, provider_config=None):
        self.settings = settings
        self.dataset = load_dataset()
        self.provider_config = provider_config or ProviderConfig.from_env()
        self.generator = generator
        self.sandbox = sandbox or DockerSandboxRunner(self.dataset.suites, SandboxConfig(
            image=settings.sandbox_image, timeout_seconds=settings.sandbox_timeout, memory_mb=settings.sandbox_memory_mb))
        self.reward = BestCandidateReward(settings.time_penalty, settings.normalization_seconds)
        public_experiment = dict(dataset=dataset_hash(self.dataset),
            settings=settings.model_dump(mode="json", exclude={"state_db", "evaluation_root", "frontend_origin", "allow_http"}),
            provider=self.provider_config.model_dump(mode="json", exclude={"api_key"}))
        experiment = hashlib.sha256(json.dumps(public_experiment, sort_keys=True).encode()).hexdigest()
        self.ledger = RequestLedger(settings.state_db, experiment)
        self.generation_lock = asyncio.Lock()
        self.evaluation_lock = asyncio.Lock()
        self.tables = {}
        self.evaluations = {}
        for path in sorted(settings.evaluation_root.glob("*/table.json"))[:20]:
            try:
                if path.stat().st_size > 20_000_000:
                    continue
                table = load_table(path)
                if table.metadata.dataset_sha256 != dataset_hash(self.dataset):
                    continue
                self.tables[hashlib.sha256(path.read_bytes()).hexdigest()[:16]] = table
            except (OSError, ValueError, RuntimeError):
                continue

    @property
    def provider(self):
        return self.provider_config.provider

    @property
    def model_name(self):
        return "mock-placeholder-not-an-LLM" if self.provider == "mock" else self.provider_config.model

    @property
    def provider_configured(self):
        return self.provider == "mock" or bool(
            self.provider_config.model.strip() and self.provider_config.api_key.get_secret_value().strip())

    def learner(self):
        learner = UCBLearner(self.settings.exploration)
        for _, arm_id, value, _, _ in self.ledger.updates():
            learner.update(arm_id, value)
        return learner

    def learner_response(self):
        learner = self.learner()
        scores = learner.scores()
        return LearnerResponse(arms=tuple(ArmView(**stats.model_dump(), arm=arm,
            ucb_score=scores[arm.id] if isfinite(scores[arm.id]) else None)
            for arm, stats in zip(ARMS, learner.snapshot())), total_pulls=learner.total_pulls,
            history=tuple(HistoryPoint(batch_id=batch, arm_id=arm, reward=value, raw_reward=raw, elapsed_seconds=elapsed)
                          for batch, arm, value, raw, elapsed in self.ledger.updates()[-100:]))

    async def generate(self, body, request_id):
        entry = next((entry for entry in self.dataset.tasks if entry.task.id == body.task_id), None)
        if entry is None:
            raise ApplicationError(404, "task_not_found", "Choose a registered task.")
        if self.provider == "http" and not self.settings.allow_http:
            raise ApplicationError(503, "provider_disabled", "HTTP model calls are disabled by the server.")
        if not self.provider_configured:
            raise ApplicationError(503, "provider_unconfigured", "Configure the HTTP model and credentials on the server before starting a run.")
        if not await asyncio.to_thread(self.sandbox.available):
            raise ApplicationError(503, "sandbox_unavailable", "Docker isolation is unavailable. Start the Linux Docker daemon and build the trusted sandbox image, then start a new run.")
        learner = self.learner()
        arm = learner.select_arm() if entry.split != "test" else ARMS[max(range(6), key=lambda i: learner.snapshot()[i].mean_reward)]
        started = perf_counter()
        generator = self.generator or GenerationService(create_provider(self.provider_config))
        batch = await generator.generate(GenerationRequest(task=entry.task, arm=arm, seed=body.seed,
            examples=self.dataset.demonstrations() if arm.prompt_mode == "few_shot" else ()))
        results = tuple([await self.sandbox.run(candidate, entry.task.test_suite_id) for candidate in batch.candidates])
        try:
            reward = self.reward.calculate(batch, results, arm.sample_count, elapsed_seconds=perf_counter()-started)
        except InfrastructureFailure:
            raise ApplicationError(503, "sandbox_failed", "Sandbox infrastructure failed. No learner update was applied.") from None
        candidates = tuple(CandidateView(candidate=candidate, test_result=result, pass_fraction=fraction)
                           for candidate, result, fraction in zip(batch.candidates, results, reward.candidate_rewards))
        selected = max(candidates, key=lambda c: c.pass_fraction).candidate.id if candidates else None
        return GenerateResponse(request_id=request_id, batch_id=batch.id, task_id=body.task_id, arm=arm,
            provider=self.provider, model_name=self.model_name, candidates=candidates,
            selected_candidate_id=selected, reward=reward, generation_error=batch.error,
            learner_updated=entry.split == "development")

    def source(self, identifier, table):
        model = table.rows[0].visible.model_name
        provider = table.metadata.configuration.get("provider", "recorded")
        return EvaluationSource(id=identifier, label="Simulated example" if identifier == "simulation" else f"{table.metadata.mode.title()} · {model}",
            mode=table.metadata.mode, provider=provider if provider in {"mock", "http", "none"} else "recorded",
            model_name=model, seeds=table.metadata.seeds, task_count=len(table.metadata.task_splits))

    def sources(self):
        return (EvaluationSource(id="simulation", label="Simulated example · synthetic outcomes", mode="simulated",
            provider="none", model_name="synthetic_fixture", seeds=(0,1,2,3,4), task_count=24),
            *(self.source(identifier, table) for identifier, table in self.tables.items()))

    def evaluate(self, body):
        key = (body.source_id, body.train_rounds)
        if key in self.evaluations:
            return self.evaluations[key]
        if body.source_id == "simulation":
            table = simulate_table(self.dataset)
        elif body.source_id in self.tables:
            table = self.tables[body.source_id]
        else:
            raise ApplicationError(404, "evaluation_not_found", "Choose an available evaluation source.")
        records, _ = compare(table, self.dataset, train_rounds=body.train_rounds, exploration_coefficient=self.settings.exploration)
        index = table.index()
        scalars = [scalar_row(index[r.seed, r.task_id, r.arm_id], policy=r.policy,
            phase=r.configuration["phase"], round_number=r.configuration["round"], mode=table.metadata.mode) for r in records]
        _, summary = summarize(scalars)
        curves = defaultdict(list)
        cumulative = defaultdict(float)
        for r in records:
            if r.configuration["phase"] == "development":
                cumulative[r.policy, r.seed] += r.reward.value
                curves[r.policy, r.configuration["round"]].append(cumulative[r.policy, r.seed]/r.configuration["round"])
        # Running means are computed per seed before summarizing across seeds.
        points = tuple(CurvePoint(policy=policy, round=round_number, mean=float(np.mean(values)),
                                 std=float(np.std(values, ddof=1)))
                       for (policy, round_number), values in curves.items())
        frequencies = []
        for policy in sorted({r.policy for r in records}):
            for arm in ARMS:
                values = []
                for seed in table.metadata.seeds:
                    chosen = [r for r in records if r.policy == policy and r.seed == seed and r.configuration["phase"] == "test"]
                    values.append(sum(r.arm_id == arm.id for r in chosen)/len(chosen))
                frequencies.append(FrequencyPoint(policy=policy, arm_id=arm.id, mean=float(np.mean(values)), std=float(np.std(values, ddof=1))))
        response = EvaluationResponse(id=hashlib.sha256(str(key).encode()).hexdigest()[:16], source=self.source(body.source_id, table),
            train_rounds=body.train_rounds, summary=tuple(MetricSummary(**{k:v for k,v in row.items() if k != "mode"}) for row in summary),
            curves=points, frequencies=tuple(frequencies), notes=(
                "Synthetic outcomes and invented latency; not model performance." if table.metadata.mode == "simulated" else "Measured reward table replay; provider identity is shown separately.",
                "Policies train on development visible rewards and are frozen on held-out tasks. No live learner updates.",
                "Hidden gaps audit the visible-selected candidate; they do not prove deliberate reward hacking.",))
        if len(self.evaluations) >= 20:
            self.evaluations.pop(next(iter(self.evaluations)))
        self.evaluations[key] = response
        return response
