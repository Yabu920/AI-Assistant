"""Test trusted harness logic using fake processes; never run candidate source."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest


@pytest.fixture
def checks(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "sandbox" / "checks.py"
    spec = importlib.util.spec_from_file_location("trusted_checks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The real harness uses Linux signals inside Docker. No host signals are sent.
    monkeypatch.setattr(module, "signal", SimpleNamespace(SIGKILL=9, SIGXCPU=24))
    monkeypatch.setattr(module.os, "killpg", lambda *args: None, raising=False)
    return module


@pytest.mark.parametrize("mode,expected_failure", [
    ("valid", None), ("wrong", None), ("timeout", "timeout"), ("cpu", "timeout"),
    ("crash", "execution_error"), ("json", "execution_error"), ("output", "execution_error"),
    ("forged_report", None), ("nested_bool", None), ("nested_dict", None), ("nested_valid", None),
    ("deep_json", "execution_error"),
])
def test_trusted_comparison_and_failure_classification(checks, monkeypatch, mode, expected_failure):
    config = SimpleNamespace(sandbox_payload={
        "source_path": "/tmp/candidate.py", "suite": {"function_name": "add"},
        "case_timeout": 2, "output_bytes": 65536 if mode == "deep_json" else 1024,
    }, sandbox_failures=[])
    request = SimpleNamespace(config=config)

    class FakeProcess:
        pid = 12345
        returncode = -24 if mode == "cpu" else (1 if mode == "crash" else 0)

        def __init__(self, argv, **options):
            assert argv[-4:] == ["/tmp/candidate.py", "add", "2", str(config.sandbox_payload["output_bytes"])]
            self.output = options["stdout"]

        def communicate(self, data, timeout):
            assert json.loads(data) == {"args": [1, 2], "kwargs": {}}
            if mode == "timeout":
                raise subprocess.TimeoutExpired("fake", timeout)
            content = {
                "valid": b"3", "wrong": b"0", "json": b"not JSON",
                "output": b"x" * 1025,
                "forged_report": b'{"passed":100,"total":100,"status":"completed"}',
                "nested_bool": b"[true]", "nested_dict": b'{"count": true}',
                "nested_valid": b'[{"items": [1, true, null, 1.0]}]',
                "deep_json": b"[" * 2000 + b"0" + b"]" * 2000,
            }.get(mode, b"")
            self.output.write(content)

        def wait(self):
            return self.returncode

    monkeypatch.setattr(checks.subprocess, "Popen", FakeProcess)
    case = dict(args=[1, 2], kwargs={}, expected=3)
    if mode == "nested_bool":
        case["expected"] = [1]
    if mode == "nested_dict":
        case["expected"] = {"count": 1}
    if mode == "nested_valid":
        case["expected"] = [{"items": [1, True, None, 1.0]}]
    if mode in {"valid", "nested_valid"}:
        checks.test_case(case, request)
    elif expected_failure:
        with pytest.raises(pytest.fail.Exception):
            checks.test_case(case, request)
    else:
        with pytest.raises(AssertionError):
            checks.test_case(case, request)
    assert config.sandbox_failures == ([expected_failure] if expected_failure else [])


def test_unexpected_trusted_harness_errors_abort():
    path = Path(__file__).resolve().parents[2] / "sandbox" / "supervisor.py"
    spec = importlib.util.spec_from_file_location("trusted_supervisor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reporter = module.Reporter({})
    reporter.pytest_runtest_makereport(None, SimpleNamespace(when="call", excinfo=SimpleNamespace(value=AssertionError())))
    assert not reporter.infrastructure_error
    reporter.pytest_runtest_makereport(None, SimpleNamespace(when="call", excinfo=SimpleNamespace(value=PermissionError())))
    assert reporter.infrastructure_error
