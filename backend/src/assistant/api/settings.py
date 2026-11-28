"""Server-owned environment settings. No settings object is returned over HTTP."""

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    state_db: Path = Path("artifacts/api/state.sqlite3")
    evaluation_root: Path = Path("artifacts/evaluations")
    frontend_origin: str = "http://localhost:5173"
    allow_http: bool = False
    exploration: float = Field(default=2**0.5, ge=0, allow_inf_nan=False)
    time_penalty: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    normalization_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    sandbox_image: str = "assistant-sandbox:1"
    sandbox_timeout: float = Field(default=10, ge=1, le=120)
    sandbox_memory_mb: int = Field(default=256, ge=128, le=1024)

    @classmethod
    def from_env(cls):
        return cls(state_db=os.getenv("API_STATE_DB", "artifacts/api/state.sqlite3"),
                   evaluation_root=os.getenv("EVALUATION_ROOT", "artifacts/evaluations"),
                   frontend_origin=os.getenv("FRONTEND_ORIGIN", "http://localhost:5173"),
                   allow_http=os.getenv("API_ALLOW_HTTP", "false"),
                   exploration=os.getenv("UCB_EXPLORATION", str(2**0.5)),
                   time_penalty=os.getenv("REWARD_TIME_PENALTY", "0.01"),
                   normalization_seconds=os.getenv("REWARD_NORMALIZATION_SECONDS", "60"),
                   sandbox_image=os.getenv("SANDBOX_IMAGE", "assistant-sandbox:1"),
                   sandbox_timeout=os.getenv("SANDBOX_TIMEOUT_SECONDS", "10"),
                   sandbox_memory_mb=os.getenv("SANDBOX_MEMORY_MB", "256"))
