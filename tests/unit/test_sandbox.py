import asyncio
import json
import subprocess

import pytest

from assistant.contracts.models import Candidate
from assistant.datasets import load_dataset
from assistant.testing import DockerSandboxRunner, SandboxConfig


INFO = {"OSType": "linux", "MemoryLimit": True, "SwapLimit": True,
        "CpuCfsQuota": True, "PidsLimit": True, "SecurityOptions": ["name=seccomp,profile=builtin"]}
IMAGE = "sha256:" + "a" * 64


def candidate(source="def add(a, b): return a + b"):
    return Candidate(id="c", task_id="add", arm_id="zero_shot_1", source_code=source)


def install_docker_mock(monkeypatch, mode="success", info=None):
    calls = []

    def command(argv, **kwargs):
        calls.append((argv, kwargs))
        assert argv[0] == "docker"  # No host interpreter can execute candidate code.
        assert kwargs["shell"] is False
        output, code = b"", 0
        if argv[1] == "info":
            if mode == "unavailable":
                raise FileNotFoundError("private local path")
            output = json.dumps(INFO if info is None else info).encode()
        elif argv[1] == "image":
            code = 1 if mode == "missing_image" else 0
            output = IMAGE.encode()
        elif argv[1] == "run":
            payload = json.loads(kwargs["input"])
            if mode == "timeout":
                raise subprocess.TimeoutExpired(argv, 10)
            if mode == "failure":
                code = 125
            else:
                report = dict(token=payload["token"], status="completed", passed=2, failed=0, errors=0, total=2)
                if mode == "forged":
                    report["token"] = "not-the-token"
                if mode == "bad_counts":
                    report["total"] = report["passed"] = 99
                output = json.dumps(report).encode()
        elif argv[1] == "rm" and mode == "cleanup_failure":
            code = 1
        return subprocess.CompletedProcess(argv, code, stdout=output, stderr=b"private diagnostic")

    monkeypatch.setattr(subprocess, "run", command)
    return calls


def run(runner, code=None, suite="add.visible"):
    return asyncio.run(runner.run(code or candidate(), suite))


def test_sandbox_flags_and_controlled_report(monkeypatch):
    calls = install_docker_mock(monkeypatch)
    runner = DockerSandboxRunner(load_dataset().suites)
    result = run(runner)
    assert result.status == "completed" and result.passed == 2
    argv, options = next(call for call in calls if call[0][1] == "run")
    for flag in ("--pull=never", "--network=none", "--ipc=none", "--cgroupns=private", "--read-only", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges=true", "--pids-limit=32", "--log-driver=none"):
        assert flag in argv
    assert argv[argv.index("--memory") + 1] == argv[argv.index("--memory-swap") + 1] == "256m"
    assert "--cpus" in argv and "nofile=64:64" in argv and "nproc=32:32" in argv
    assert "--mount" not in argv and "-v" not in argv and "--privileged" not in argv
    assert "--env" not in argv and "-e" not in argv
    assert IMAGE in argv
    assert options["timeout"] == 10
    assert calls[-1][0][1:3] == ["rm", "--force"]


@pytest.mark.parametrize("mode,status", [("unavailable", "infrastructure_error"),
                                          ("missing_image", "infrastructure_error"),
                                          ("timeout", "timeout"), ("failure", "infrastructure_error"),
                                          ("forged", "infrastructure_error"),
                                          ("bad_counts", "infrastructure_error"),
                                          ("cleanup_failure", "infrastructure_error")])
def test_fail_safe_and_cleanup(monkeypatch, mode, status):
    calls = install_docker_mock(monkeypatch, mode)
    result = run(DockerSandboxRunner(load_dataset().suites))
    assert result.status == status
    assert "private" not in result.model_dump_json()
    if any(argv[1] == "run" for argv, _ in calls):
        assert calls[-1][0][1] == "rm"
    else:
        assert not any(argv[1] == "rm" for argv, _ in calls)


@pytest.mark.parametrize("key", ["OSType", "MemoryLimit", "SwapLimit", "CpuCfsQuota", "PidsLimit", "SecurityOptions"])
def test_unsupported_isolation_rejected(monkeypatch, key):
    info = dict(INFO)
    info[key] = "windows" if key == "OSType" else ([] if key == "SecurityOptions" else False)
    calls = install_docker_mock(monkeypatch, info=info)
    runner = DockerSandboxRunner(load_dataset().suites)
    assert not runner.available()
    assert run(runner).status == "infrastructure_error"
    assert not any(argv[1] == "run" for argv, _ in calls)


def test_unknown_or_mismatched_suite_never_launches(monkeypatch):
    calls = install_docker_mock(monkeypatch)
    runner = DockerSandboxRunner(load_dataset().suites)
    assert run(runner, suite="../hidden").status == "infrastructure_error"
    assert run(runner, suite="clamp.hidden").status == "infrastructure_error"
    assert calls == []


def test_oversize_candidate_rejected_without_docker(monkeypatch):
    calls = install_docker_mock(monkeypatch)
    assert run(DockerSandboxRunner(load_dataset().suites), candidate("x" * 65537)).status == "execution_error"
    assert calls == []


def test_unsafe_config_rejected():
    with pytest.raises(ValueError):
        SandboxConfig(image="--privileged")
    with pytest.raises(ValueError):
        SandboxConfig(memory_mb=0)
