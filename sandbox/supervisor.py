"""CONTAINER ONLY: trusted root supervisor; candidates run under a different UID."""

import contextlib
import json
import os
import sys
import tempfile

import pytest


class Reporter:
    def __init__(self, payload):
        self.payload = payload
        self.counts = dict(passed=0, failed=0, errors=0, total=0)
        self.failures = []
        self.infrastructure_error = False

    def pytest_configure(self, config):
        config.sandbox_payload = self.payload
        config.sandbox_failures = self.failures

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.counts["total"] += 1
            self.counts["passed" if report.passed else "failed"] += 1
        elif report.failed:
            self.counts["total"] += 1
            self.counts["errors"] += 1

    def pytest_runtest_makereport(self, item, call):
        # Unexpected trusted-harness exceptions must not become candidate rewards.
        if call.when == "call" and call.excinfo is not None:
            if not isinstance(call.excinfo.value, (AssertionError, pytest.fail.Exception)):
                self.infrastructure_error = True


def main():
    os.umask(0o077)
    payload = json.loads(sys.stdin.buffer.read(524289))
    with tempfile.TemporaryDirectory() as directory:
        # Only candidate source is readable to the untrusted UID. Tests stay in memory.
        os.chmod(directory, 0o711)
        path = os.path.join(directory, "candidate.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(payload.pop("source"))
        os.chmod(path, 0o444)
        payload["source_path"] = path
        reporter = Reporter(payload)
        # Pytest's own output cannot share the result channel. No candidate plugins.
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            code = pytest.main(["/opt/sandbox/checks.py", "-q", "-c", "/dev/null", "--noconftest", "-p", "no:cacheprovider",
                                "--confcutdir=/opt/sandbox", "--basetemp=/tmp/pytest"], plugins=[reporter])
        if code not in (0, 1) or reporter.infrastructure_error or reporter.counts["errors"] or reporter.counts["total"] != len(payload["suite"]["cases"]):
            raise RuntimeError("trusted harness failed")
        status = "timeout" if "timeout" in reporter.failures else (
            "execution_error" if reporter.failures else "completed")
        print(json.dumps({**reporter.counts, "status": status, "token": payload["token"]}))


if __name__ == "__main__":
    main()
