"""Pytest plugin: require every collected Docker-marked test to pass in CI."""

import pytest

collected = set()
passed = set()
unsuccessful = set()


def pytest_collection_finish(session):
    collected.clear()
    passed.clear()
    unsuccessful.clear()
    collected.update(item.nodeid for item in session.items if item.get_closest_marker("docker"))


def pytest_runtest_logreport(report):
    if report.nodeid not in collected:
        return
    if report.skipped or report.failed or hasattr(report, "wasxfail"):
        unsuccessful.add(report.nodeid)
    if report.when == "call" and report.passed:
        passed.add(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    if not collected or unsuccessful or passed != collected:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            reporter.write_line(
                f"Docker test requirement failed: collected={len(collected)}, "
                f"passed={len(passed)}, skipped or failed={len(unsuccessful)}", red=True,
            )
