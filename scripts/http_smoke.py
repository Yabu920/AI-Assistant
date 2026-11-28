"""Check built frontend/API over HTTP without model calls or candidate execution.

Run from a prepared checkout: python scripts/http_smoke.py --out artifacts/http-smoke
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from uuid import uuid4


def http(url, *, body=None, headers=None):
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
    try:
        response = urllib.request.urlopen(request, timeout=30)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, response.read(), response.headers


def ready(process, url):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Validation server exited; see its log")
        try:
            if http(url)[0] == 200:
                return
        except urllib.error.URLError:
            pass
        time.sleep(0.1)
    raise RuntimeError("Validation server did not become ready")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--frontend-port", type=int, default=5173)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    node = shutil.which("node")
    if not node or not (root / "frontend/dist/index.html").is_file():
        raise RuntimeError("Install frontend dependencies and run npm run build first")
    for port in (args.api_port, args.frontend_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))  # Refuse to reuse or stop unrelated servers.
    api = f"http://127.0.0.1:{args.api_port}"
    frontend = f"http://127.0.0.1:{args.frontend_port}"
    processes = []
    with tempfile.TemporaryDirectory() as temporary, (args.out / "api.log").open("wb") as api_log, (args.out / "frontend.log").open("wb") as ui_log:
        env = {**os.environ, "PYTHONPATH": str(root / "backend/src"), "LLM_PROVIDER": "mock",
               "MODEL_NAME": "", "MODEL_API_KEY": "", "LLM_BASE_URL": "https://api.openai.com/v1",
               "API_ALLOW_HTTP": "false", "API_STATE_DB": str(Path(temporary) / "state.sqlite3"),
               "EVALUATION_ROOT": str(Path(temporary) / "evaluations"), "FRONTEND_ORIGIN": frontend}
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            processes.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "assistant.api.main:app",
                "--host", "127.0.0.1", "--port", str(args.api_port), "--workers", "1"], cwd=root,
                env=env, stdout=api_log, stderr=subprocess.STDOUT, creationflags=flags))
            processes.append(subprocess.Popen([node, str(root / "frontend/node_modules/vite/bin/vite.js"),
                "preview", "--host", "127.0.0.1", "--port", str(args.frontend_port), "--strictPort"],
                cwd=root / "frontend", stdout=ui_log, stderr=subprocess.STDOUT, creationflags=flags))
            ready(processes[0], api + "/api/v1/tasks")
            ready(processes[1], frontend)
            status, html, _ = http(frontend)
            assert status == 200 and b"Adaptive" in html
            assets = re.findall(r'(?:src|href)="(/assets/[^\"]+)"', html.decode())
            assert len(assets) >= 2
            assert all(http(frontend + asset)[0] == 200 for asset in assets)
            assert json.loads(http(api + "/openapi.json")[1]) == json.loads((root / "frontend/openapi.json").read_text())
            assert len(json.loads(http(api + "/api/v1/tasks")[1])["tasks"]) >= 30
            health = json.loads(http(api + "/api/v1/health")[1])
            key = str(uuid4())
            headers = {"Idempotency-Key": key}
            invalid = {"task_id": "unknown-task", "seed": 42}
            first, data, _ = http(api + "/api/v1/generate", body=invalid, headers=headers)
            retry, again, _ = http(api + "/api/v1/generate", body=invalid, headers=headers)
            assert first == retry == 404 and data == again
            assert http(api + "/api/v1/generate", body={**invalid, "seed": 43}, headers=headers)[0] == 409
            if not health["sandbox_available"]:
                assert http(api + "/api/v1/generate", body={"task_id": "sum_even"},
                            headers={"Idempotency-Key": str(uuid4())})[0] == 503
            status, data, _ = http(api + "/api/v1/evaluations", body={"source_id": "simulation", "train_rounds": 24})
            report = json.loads(data)
            assert status == 200 and report["source"]["mode"] == "simulated" and len(report["source"]["seeds"]) >= 5
            assert len({m["policy"] for m in report["summary"]}) == 10
            assert json.loads(http(api + "/api/v1/learner")[1])["total_pulls"] == 0
            assert http(api + "/api/v1/tasks", headers={"Origin": frontend})[2]["Access-Control-Allow-Origin"] == frontend
            result = {"status": "passed", "scope": "HTTP contracts and production assets; not browser rendering",
                "sandbox_available": health["sandbox_available"], "candidate_execution": False, "model_calls": False,
                "evaluation_mode": "simulated", "policies": 10, "seeds": len(report["source"]["seeds"]),
                "frontend_assets": len(assets), "idempotency": "cached 404 and conflicting-input 409; no learner updates"}
            (args.out / "http-smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(result))
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


if __name__ == "__main__":
    main()
