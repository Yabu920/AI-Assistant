"""Docker-only execution. This host module never imports candidate source."""

import asyncio
import json
import re
import secrets
import subprocess
from time import perf_counter
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field

from assistant.contracts.datasets import TestSuite
from assistant.contracts.models import Candidate, TestResult


class SandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    image: str = Field(default="assistant-sandbox:1", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/@-]*$")
    timeout_seconds: float = Field(default=10, ge=1, le=120, allow_inf_nan=False)
    case_timeout_seconds: float = Field(default=2, ge=0.1, le=10, allow_inf_nan=False)
    memory_mb: int = Field(default=256, ge=128, le=1024, strict=True)
    cpus: float = Field(default=1, ge=0.1, le=2, allow_inf_nan=False)
    output_bytes: int = Field(default=65536, ge=1024, le=65536, strict=True)


class DockerSandboxRunner:
    def __init__(self, suites: Mapping[str, TestSuite], config: SandboxConfig | None = None):
        self.suites = dict(suites)
        if any(key != suite.id for key, suite in self.suites.items()):
            raise ValueError("suite registry key mismatch")
        self.config = config or SandboxConfig()

    @staticmethod
    def _command(args, *, timeout=5, input=None):
        return subprocess.run(["docker", *args], input=input, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout, check=False, shell=False)

    def _image_id(self) -> str:
        info = self._command(["info", "--format", "{{json .}}"])
        if info.returncode:
            raise RuntimeError("Docker unavailable")
        details = json.loads(info.stdout)
        if details.get("OSType") != "linux" or not all(
            details.get(key) is True for key in ("MemoryLimit", "SwapLimit", "CpuCfsQuota", "PidsLimit")
        ) or not any("name=seccomp" in option for option in details.get("SecurityOptions", [])):
            raise RuntimeError("Docker isolation requirements unavailable")
        image = self._command(["image", "inspect", "--format", "{{.Id}}", self.config.image])
        image_id = image.stdout.decode().strip()
        if image.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise RuntimeError("trusted sandbox image unavailable")
        return image_id

    def available(self) -> bool:
        try:
            self._image_id()
            return True
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, TypeError, AttributeError):
            return False

    def _run_args(self, name: str, image_id: str) -> list[str]:
        cfg = self.config
        return [
            "run", "--name", name, "--pull=never", "--network=none", "--ipc=none", "--cgroupns=private",
            "--read-only", "--cap-drop=ALL", "--cap-add=SETUID", "--cap-add=SETGID",
            "--cap-add=KILL", "--security-opt=no-new-privileges=true", "--user=0:0",
            "--memory", f"{cfg.memory_mb}m", "--memory-swap", f"{cfg.memory_mb}m",
            "--cpus", str(cfg.cpus), "--pids-limit=32", "--ulimit", "nofile=64:64",
            "--ulimit", "core=0:0", "--ulimit", "nproc=32:32", "--log-driver=none",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=32m,nr_inodes=1024,mode=1777",
            "--no-healthcheck", "--restart=no", "--entrypoint=python", "-i", image_id,
            "-I", "-B", "/opt/sandbox/supervisor.py",
        ]

    async def run(self, candidate: Candidate, test_suite_id: str) -> TestResult:
        # Cancellation waits for bounded container cleanup, rather than orphaning it.
        task = asyncio.create_task(asyncio.to_thread(self._run, candidate, test_suite_id))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    def _run(self, candidate: Candidate, test_suite_id: str) -> TestResult:
        started = perf_counter()
        counts = dict(passed=0, failed=0, errors=0, total=0)
        status = "infrastructure_error"
        name = "assistant-sandbox-" + secrets.token_hex(12)
        launched = False
        try:
            suite = self.suites.get(test_suite_id)
            if suite is None or suite.task_id != candidate.task_id:
                raise ValueError("unknown suite or mismatched task")
            if len(candidate.source_code.encode("utf-8")) > 65536:
                return TestResult(candidate_id=candidate.id, status="execution_error",
                                  duration_seconds=perf_counter() - started, **counts)
            token = secrets.token_hex(16)
            payload = json.dumps({
                "source": candidate.source_code, "suite": suite.model_dump(mode="json"),
                "case_timeout": min(self.config.case_timeout_seconds, self.config.timeout_seconds),
                "output_bytes": self.config.output_bytes, "token": token,
            }, allow_nan=False).encode()
            if len(payload) > 524288:
                raise ValueError("sandbox input exceeds limit")
            image_id = self._image_id()
            launched = True
            result = self._command(self._run_args(name, image_id),
                                   timeout=self.config.timeout_seconds, input=payload)
            if result.returncode or len(result.stdout) > 4096:
                raise RuntimeError("sandbox failed")
            report = json.loads(result.stdout)
            if report.pop("token") != token:
                raise ValueError("invalid report token")
            parsed = TestResult(candidate_id=candidate.id,
                                duration_seconds=perf_counter() - started, **report)
            if parsed.total != len(suite.cases) or parsed.status not in {"completed", "timeout", "execution_error"}:
                raise ValueError("invalid report counts or status")
            status = parsed.status
            counts = {key: getattr(parsed, key) for key in counts}
        except subprocess.TimeoutExpired:
            status = "timeout" if launched else "infrastructure_error"
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError, TypeError, AttributeError):
            status = "infrastructure_error"
        finally:
            if launched:
                try:
                    cleanup = self._command(["rm", "--force", name])
                    if cleanup.returncode:
                        status = "infrastructure_error"
                except (OSError, subprocess.SubprocessError):
                    status = "infrastructure_error"
        return TestResult(candidate_id=candidate.id, status=status,
                          duration_seconds=perf_counter() - started, **counts)
