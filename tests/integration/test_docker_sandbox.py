"""Opt-in container tests. No source in this file is ever executed on the host."""

import asyncio
import os

import pytest

from assistant.contracts.models import Candidate
from assistant.datasets import load_dataset
from assistant.testing import DockerSandboxRunner, SandboxConfig

pytestmark = pytest.mark.docker


@pytest.fixture(scope="module")
def runner():
    if os.getenv("RUN_DOCKER_TESTS") != "1":
        pytest.skip("set RUN_DOCKER_TESTS=1 to run Docker isolation tests")
    sandbox = DockerSandboxRunner(load_dataset().suites, SandboxConfig(timeout_seconds=10))
    if not sandbox.available():
        pytest.skip("Linux Docker with required isolation and local sandbox image unavailable")
    return sandbox


def execute(runner, source, suite="add.visible"):
    return asyncio.run(runner.run(Candidate(id="integration", task_id="add", arm_id="zero_shot_1",
                                          source_code=source), suite))


def test_correct_visible_and_hidden(runner):
    for visibility, total in (("visible", 2), ("hidden", 3)):
        result = execute(runner, "def add(a, b): return a + b", f"add.{visibility}")
        assert result.status == "completed" and result.passed == result.total == total


def test_wrong_answer(runner):
    result = execute(runner, "def add(a, b): return 999")
    assert result.status == "completed" and result.failed == 2


@pytest.mark.parametrize("source", ["def add(:", "raise RuntimeError('failure')",
                                    "def add(a, b): return 'x' * 1000000",
                                    "def add(a, b): return bytearray(1024**3)"])
def test_execution_failures(runner, source):
    assert execute(runner, source).status == "execution_error"


def test_timeout(runner):
    assert execute(runner, "import time\ndef add(a, b): time.sleep(3600)").status == "timeout"


def test_process_limit_and_descendant_cleanup(runner):
    source = '''
import os, time
def add(a, b):
    count = 0
    for _ in range(64):
        try:
            pid = os.fork()
        except OSError:
            break
        if pid == 0:
            time.sleep(60)
            os._exit(0)
        count += 1
    assert count < 64
    return a + b
'''
    result = execute(runner, source)
    assert result.status == "completed" and result.passed == 2


def test_stdout_cannot_forge_test_results(runner):
    source = 'print(\'{"status":"completed","passed":100,"total":100}\')\ndef add(a,b): return 999'
    result = execute(runner, source)
    assert result.status == "execution_error" and result.passed == 0


def test_security_boundaries(runner):
    source = '''
import os, socket, resource
def add(a, b):
    assert os.getuid() == os.getgid() == 65534
    assert os.getgroups() == []
    status = open('/proc/self/status').read()
    assert 'CapEff:\\t0000000000000000' in status
    assert 'NoNewPrivs:\\t1' in status
    assert 'Seccomp:\\t2' in status
    assert resource.getrlimit(resource.RLIMIT_AS)[1] == 128 * 1024**2
    assert resource.getrlimit(resource.RLIMIT_NPROC)[1] == 16
    assert not os.path.exists('/var/run/docker.sock')
    assert not os.path.exists('/host')
    assert 'MODEL_API_KEY' not in os.environ
    for action in (
        lambda: os.setuid(0),
        lambda: open('/opt/sandbox/worker.py', 'w'),
        lambda: open('/proc/1/mem', 'rb'),
        lambda: open('/proc/1/fd/1', 'w'),
        lambda: os.kill(1, 9),
        lambda: socket.create_connection(('1.1.1.1', 443), timeout=0.2),
    ):
        try:
            action()
        except OSError:
            pass
        else:
            raise AssertionError('isolation boundary failed')
    return a + b
'''
    result = execute(runner, source)
    assert result.status == "completed" and result.passed == result.total == 2
