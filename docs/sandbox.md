# Docker sandbox and rewards

## Preparation and execution

The runner requires a Linux Docker daemon with memory, swap, CPU quota, process
limits, and the default seccomp profile available. It fails with
`status="infrastructure_error"` if Docker, these facilities, or the trusted local
image are unavailable. There is no host execution fallback or runtime image pull.

Build the trusted image explicitly from the repository root on a configured machine:

```powershell
docker build -t assistant-sandbox:1 sandbox
```

The build downloads a Python base image and pinned Pytest dependency; only the
three trusted harness files enter the image. Deployment operators should pin and
review the base image digest for their environment. The runner resolves the local
image tag to an image ID before starting a container, preventing tag changes between
inspection and execution. Use only a trusted image built from this Dockerfile.

Inside an async caller:

```python
from assistant.datasets import load_dataset
from assistant.testing import DockerSandboxRunner, SandboxConfig, BestCandidateReward

dataset = load_dataset()
runner = DockerSandboxRunner(dataset.suites, SandboxConfig(timeout_seconds=10))
# result = await runner.run(candidate, "add.visible")
# reward = BestCandidateReward(time_penalty=0.01, normalization_seconds=60).calculate(
#     batch, results, requested_count=3, elapsed_seconds=whole_batch_wall_time)
```

Construct configuration explicitly; `.env` sandbox/reward variables are documented
examples for future orchestration and are not loaded automatically. The caller owns
whole-batch timing, visible/hidden suite selection, and one learner update per batch.
No API, evaluation runner, or generation/testing orchestration is added in this phase.

## Isolation and result integrity

Every candidate gets a new named container with no external network, no host bind
mounts, no Docker socket, no forwarded credentials, a read-only root filesystem,
and a 32 MiB tmpfs with noexec/nosuid/nodev and an inode limit. Docker applies 256 MiB
memory with no extra swap, one CPU, 32 processes, 64 file descriptors, no core dumps,
no restart, no healthcheck, and no persistent logs. The host enforces a 10-second
execution timeout and always attempts force removal, including after timeouts and
cancellation. Control commands have independent five-second timeouts. Cleanup
failure is an infrastructure error, so its reward cannot update UCB.

The immutable trusted supervisor runs Pytest as container root. All capabilities
are dropped except SETUID/SETGID to lower worker privileges and KILL to terminate
workers and descendants. Candidates run as UID/GID 65534 with no supplementary
groups or effective capabilities and cannot regain privilege (`no-new-privileges`).
Their CPU time, address space (128 MiB), file output (64 KiB per stream), process
count (16), and per-case wall time (two seconds) are additionally limited. The
container memory/process/tmpfs limits also contain descendants that change sessions.

The supervisor never imports candidate code. It holds expected values in private
memory and writes only candidate source to a read-only file. The separate worker
receives only the current inputs. Worker stdout is a bounded JSON return-value
channel; it cannot supply pass counts or Pytest reports. The trusted parent compares
the value with its own expectation and emits a small token-correlated report.
Extra output, malformed JSON, crashes, and resource failures are execution errors;
wrong JSON values are ordinary test failures. Any candidate timeout or execution
error makes its entire pass fraction zero. No tests or expected outputs are mounted
into workers. Third-party plugin autoload, external config files, and conftest
discovery are disabled. Unexpected trusted-harness exceptions abort as infrastructure
failures rather than yielding a candidate reward.

Docker shares its host kernel; this design is intended for local controlled
experiments. It does not establish protection against container-runtime or kernel
vulnerabilities. Use an appropriately maintained dedicated execution host for
untrusted workloads. Runtime options follow the [Docker run reference](https://docs.docker.com/reference/cli/docker/container/run/)
and [resource constraints](https://docs.docker.com/engine/containers/resource_constraints/).

## Reward rules

`BestCandidateReward` implements the existing `RewardCalculator` protocol. It
requires exactly one result per generated candidate, checks requested count against
the arm, and pads missing generation slots with zero fractions. Fractions follow
candidate order, followed by padded zeros. Invalid, duplicate, missing, or unrelated
results are rejected. Infrastructure failures raise `InfrastructureFailure`; callers
must abort that batch without a learner update.

For completed tests, fraction is `passed / total`, or zero for no collected tests.
The best fraction across requested slots is used, rather than their average:

```text
raw_value = best_fraction - lambda * elapsed_seconds
L = -lambda * T
value = (clip(raw_value, L, 1) - L) / (1 - L)
```

The elapsed time covers generation, all testing, failures, and overhead for the
whole batch. It cannot be less than generation time or any individual test run.
Choose finite lambda >= 0 and finite T > 0 before an experiment, keep them fixed
across all policies, and record both raw and normalized values. Defaults are
lambda=0.01 and T=60 seconds. Raw values remain negative when appropriate;
normalization clips to [0, 1]. Only normalized `BatchReward.value` goes to UCB.

## Verification

```powershell
$env:RUN_DOCKER_TESTS = '1'
python -m pytest -q
Remove-Item Env:RUN_DOCKER_TESTS
```

Unit tests mock Docker's CLI and verify flags, invalid reports, timeouts, cleanup,
unavailable infrastructure, task separation, and reward edge cases. Integration
tests run correct and failing fixtures, timeout/memory/output/process limits,
report spoofing, and UID/capability/filesystem/network boundaries inside containers.
They skip explicitly if the opt-in variable is absent or Docker/image preflight
fails. A skipped integration suite does not verify live isolation.

The audited JSON comparator checks types recursively, including inside arrays and
objects. Returning `[true]` for expected `[1]`, or a Boolean for an integer count in
a dictionary, is a test failure. Rebuild the sandbox image after updating harness
files; an existing local image tag does not automatically include source changes.
