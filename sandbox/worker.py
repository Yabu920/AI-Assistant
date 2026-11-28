"""CONTAINER ONLY: drop privileges before reading or executing candidate code."""

import json
import math
import os
import resource
import sys


def main():
    source_path, function, cpu_seconds, output_bytes = sys.argv[1:]
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (int(output_bytes), int(output_bytes)))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024**2, 128 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
    limit = max(1, math.ceil(float(cpu_seconds)))
    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit + 1))
    # Expected outputs and test suite never enter this process.
    case = json.load(sys.stdin)
    with open(source_path, encoding="utf-8") as handle:
        source = handle.read()
    namespace = {"__name__": "candidate"}
    exec(compile(source, "candidate.py", "exec"), namespace)
    result = namespace[function](*case["args"], **case["kwargs"])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
