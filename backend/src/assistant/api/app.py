"""Local FastAPI application; generated source execution is Docker-only."""

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from .ledger import LedgerConflict
from .schemas import (
    ErrorDetail, ErrorResponse, EvaluateInput, EvaluationResponse, GenerateInput, GenerateResponse,
    HealthResponse, LearnerResponse, SourceList, TaskList, TaskOption,
)
from .service import ApplicationError, ApplicationService
from .settings import Settings


def error_payload(code, message, request_id=None):
    return ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=request_id or str(uuid4()))).model_dump(mode="json")


def create_app(settings: Settings | None = None, *, sandbox=None, generator=None, provider_config=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = ApplicationService(settings, sandbox=sandbox, generator=generator, provider_config=provider_config)
        yield

    app = FastAPI(title="Adaptive Code Assistant API", version="0.1.0", lifespan=lifespan)
    origins = [settings.frontend_origin]
    if settings.frontend_origin in {"http://localhost:5173", "http://127.0.0.1:5173"}:
        origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "Idempotency-Key"], allow_credentials=False)
    errors = {code: {"model": ErrorResponse} for code in (404, 409, 422, 500, 503)}

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Validation errors must not echo raw input, headers, or credentials.
        return JSONResponse(error_payload("invalid_request", "Request validation failed. Check the task, seed and request identifier."), status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse(error_payload("http_error", "The requested operation is unavailable."), status_code=exc.status_code)

    @app.exception_handler(ApplicationError)
    async def application_error(request, exc):
        return JSONResponse(error_payload(exc.code, exc.message), status_code=exc.status)

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        return JSONResponse(error_payload("operation_failed", "The operation could not be completed. Retry a generation request with the same request ID to recover its recorded outcome."), status_code=500)

    @app.get("/api/v1/health", response_model=HealthResponse)
    async def health(request: Request):
        service = request.app.state.service
        available = await asyncio.to_thread(service.sandbox.available)
        return HealthResponse(sandbox_available=available, provider=service.provider, model_name=service.model_name,
            generation_enabled=available and service.provider_configured and (service.provider != "http" or settings.allow_http),
            time_penalty=settings.time_penalty, normalization_seconds=settings.normalization_seconds)

    @app.get("/api/v1/tasks", response_model=TaskList)
    async def tasks(request: Request):
        return TaskList(tasks=tuple(TaskOption(id=entry.task.id, instruction=entry.task.instruction,
            split=entry.split, updates_learner=entry.split == "development") for entry in request.app.state.service.dataset.tasks))

    @app.get("/api/v1/learner", response_model=LearnerResponse)
    async def learner(request: Request):
        return request.app.state.service.learner_response()

    @app.post("/api/v1/generate", response_model=GenerateResponse, responses=errors)
    async def generate(request: Request, body: GenerateInput,
                       idempotency_key: Annotated[UUID, Header(alias="Idempotency-Key")]):
        service = request.app.state.service
        key = str(idempotency_key)
        async with service.generation_lock:
            try:
                cached = service.ledger.claim(key, body.model_dump_json())
            except LedgerConflict:
                return JSONResponse(error_payload("request_conflict", "Request ID is already used for different input, or an interrupted run. Start a new run.", key), status_code=409)
            if cached is not None:
                status, payload = cached
                if status == 200:
                    payload["replayed"] = True
                return JSONResponse(payload, status_code=status)
            try:
                response = await service.generate(body, key)
                payload = response.model_dump(mode="json")
                # Reward insertion and completion of the request are one transaction.
                service.ledger.finish(key, 200, payload, update=response.reward if response.learner_updated else None)
                return JSONResponse(payload)
            except ApplicationError as exc:
                payload = error_payload(exc.code, exc.message, key)
                service.ledger.finish(key, exc.status, payload)
                return JSONResponse(payload, status_code=exc.status)
            except Exception:
                payload = error_payload("operation_failed", "The run failed. No learner update was applied.", key)
                # A failed transaction cannot leave a partially applied reward.
                service.ledger.finish(key, 500, payload)
                return JSONResponse(payload, status_code=500)

    @app.get("/api/v1/evaluations", response_model=SourceList)
    async def sources(request: Request):
        return SourceList(sources=request.app.state.service.sources())

    @app.post("/api/v1/evaluations", response_model=EvaluationResponse, responses=errors)
    async def evaluate(request: Request, body: EvaluateInput):
        service = request.app.state.service
        async with service.evaluation_lock:
            try:
                return await asyncio.to_thread(service.evaluate, body)
            except ApplicationError:
                raise
            except Exception:
                raise ApplicationError(500, "evaluation_failed", "Evaluation could not be completed. The live learner was not changed.") from None

    return app
