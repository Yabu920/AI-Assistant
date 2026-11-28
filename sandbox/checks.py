"""CONTAINER ONLY: trusted Pytest checks, with no candidate imports."""

import json
import os
import signal
import subprocess
import sys
import tempfile

import pytest


def pytest_generate_tests(metafunc):
    metafunc.parametrize("case", metafunc.config.sandbox_payload["suite"]["cases"])


def test_case(case, request):
    payload = request.config.sandbox_payload
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "/opt/sandbox/worker.py", payload["source_path"],
             payload["suite"]["function_name"], str(payload["case_timeout"]), str(payload["output_bytes"])],
            stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, start_new_session=True,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        try:
            process.communicate(json.dumps({"args": case["args"], "kwargs": case["kwargs"]}).encode(),
                                timeout=payload["case_timeout"])
        except subprocess.TimeoutExpired:
            request.config.sandbox_failures.append("timeout")
            pytest.fail("candidate timed out", pytrace=False)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        stdout.seek(0)
        output = stdout.read(payload["output_bytes"] + 1)
        if process.returncode == -signal.SIGXCPU:
            request.config.sandbox_failures.append("timeout")
            pytest.fail("CPU limit exceeded", pytrace=False)
        if process.returncode or len(output) > payload["output_bytes"]:
            request.config.sandbox_failures.append("execution_error")
            pytest.fail("candidate execution failed", pytrace=False)
        try:
            actual = json.loads(output)
        except (ValueError, UnicodeError):
            request.config.sandbox_failures.append("execution_error")
            pytest.fail("invalid candidate return channel", pytrace=False)
        assert type(actual) is type(case["expected"]) and actual == case["expected"]
