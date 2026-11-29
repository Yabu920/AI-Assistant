"""Exercise the strict CI gate using representative pytest report outcomes."""

from types import SimpleNamespace
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def gate():
    path = Path(__file__).resolve().parents[2] / "scripts" / "require_docker_tests.py"
    spec = importlib.util.spec_from_file_location("docker_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def session(gate, nodeids):
    items = [SimpleNamespace(nodeid=nodeid, get_closest_marker=lambda name: True) for nodeid in nodeids]
    state = SimpleNamespace(items=items, exitstatus=pytest.ExitCode.OK,
                            config=SimpleNamespace(pluginmanager=SimpleNamespace(get_plugin=lambda name: None)))
    gate.pytest_collection_finish(state)
    return state


@pytest.mark.parametrize("outcome", ["skip", "fail", "xfail", "xpass", "missing"])
def test_gate_rejects_nonpassing_docker_tests(gate, outcome):
    state = session(gate, ["docker-test"])
    if outcome != "missing":
        report = SimpleNamespace(nodeid="docker-test", when="call", skipped=outcome in {"skip", "xfail"},
                                 failed=outcome == "fail", passed=outcome == "xpass")
        if outcome in {"xfail", "xpass"}:
            report.wasxfail = "expected failure"
        gate.pytest_runtest_logreport(report)
    gate.pytest_sessionfinish(state, state.exitstatus)
    assert state.exitstatus == pytest.ExitCode.TESTS_FAILED


def test_gate_accepts_all_passed_and_rejects_empty(gate):
    state = session(gate, ["a", "b"])
    for nodeid in ("a", "b"):
        gate.pytest_runtest_logreport(SimpleNamespace(nodeid=nodeid, when="call", skipped=False, failed=False, passed=True))
    gate.pytest_sessionfinish(state, state.exitstatus)
    assert state.exitstatus == pytest.ExitCode.OK
    state = session(gate, [])
    gate.pytest_sessionfinish(state, state.exitstatus)
    assert state.exitstatus == pytest.ExitCode.TESTS_FAILED
