"""Reproducible offline collection, explicit simulation, and frozen evaluation CLI."""

import argparse
import asyncio
import hashlib
import importlib.metadata
from pathlib import Path
import subprocess
import sys

from assistant.datasets import load_dataset
from assistant.generation import GenerationService, ProviderConfig, create_provider
from assistant.testing import BestCandidateReward, DockerSandboxRunner, InfrastructureFailure, SandboxConfig

from .collection import collect_table, metadata, simulate_table
from .reporting import save_report, table_csv
from .runner import compare
from .table import load_table, save_table, write_json


def provenance():
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
    head, dirty = git("rev-parse", "HEAD"), git("diff", "--quiet", "HEAD")
    return {"python": sys.version, "packages": {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib", "pydantic", "pytest")},
            "source_revision": head.stdout.decode().strip() if head and head.returncode == 0 else "unknown",
            "tracked_source_dirty": dirty.returncode != 0 if dirty else None}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--dataset", type=Path, default=None)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("simulate", "collect"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True, help="new artifact directory")
        command.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
        command.add_argument("--time-penalty", type=float, default=0.01)
        command.add_argument("--normalization-seconds", type=float, default=60)
        if name == "collect":
            command.add_argument("--provider", choices=("mock", "http"), default="mock")
            command.add_argument("--allow-http", action="store_true", help="explicitly enable potentially paid model calls")
            command.add_argument("--image", default="assistant-sandbox:1")
            command.add_argument("--timeout-seconds", type=float, default=10)
    command = commands.add_parser("evaluate")
    command.add_argument("--table", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--train-rounds", type=int, default=120)
    command.add_argument("--exploration", type=float, default=2**0.5)
    return root


async def measured(args, dataset):
    if args.provider == "http" and not args.allow_http:
        raise ValueError("HTTP collection requires explicit --allow-http")
    sandbox = DockerSandboxRunner(dataset.suites, SandboxConfig(image=args.image, timeout_seconds=args.timeout_seconds))
    if not sandbox.available():
        raise InfrastructureFailure("Linux Docker isolation and trusted local image are required")
    # Resolve the trusted image once for reproducibility across the entire collection.
    image_id = sandbox._image_id()
    sandbox = DockerSandboxRunner(dataset.suites, sandbox.config.model_copy(update={"image": image_id}))
    config = ProviderConfig.from_env().model_copy(update={"provider": args.provider})
    # Constructor validation rejects credentials/query strings in HTTP URLs before logging.
    provider = create_provider(config)
    public = config.model_dump(mode="json", exclude={"api_key"}) if args.provider == "http" else {"provider": "mock"}
    meta = metadata(dataset, args.seeds, "measured", {
        "provider_config": public, "provider": args.provider,
        "model_name": config.model if args.provider == "http" else "mock-placeholder-not-an-LLM",
        "sandbox_config": sandbox.config.model_dump(mode="json"), **provenance(),
    }, args.time_penalty, args.normalization_seconds)
    write_json(args.out / "metadata.json", meta.model_dump(mode="json"))
    generator = GenerationService(provider)
    with (args.out / "partial_rows.jsonl").open("w", encoding="utf-8") as stream:
        def append(row):
            stream.write(row.model_dump_json() + "\n")
            stream.flush()
        return await collect_table(dataset, meta, generator, sandbox,
                                   BestCandidateReward(args.time_penalty, args.normalization_seconds), on_row=append)


def main(argv=None):
    args = parser().parse_args(argv)
    # Refuse overwrites, including source tables and interrupted collections.
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except OSError:
        print("Output must be a new writable directory.", file=sys.stderr)
        return 2
    try:
        dataset = load_dataset(args.dataset)
        if args.command == "evaluate":
            table = load_table(args.table)
            records, frozen = compare(table, dataset, train_rounds=args.train_rounds, exploration_coefficient=args.exploration)
            save_report(table, records, frozen, args.out)
            from .plots.render import EvaluationPlotter
            EvaluationPlotter().render(records, args.out / "plots")
            write_json(args.out / "manifest.json", {"status": "complete", "mode": table.metadata.mode,
                       "table_sha256": hashlib.sha256(args.table.read_bytes()).hexdigest(),
                       "train_rounds": args.train_rounds, "exploration": args.exploration,
                       "table_metadata": table.metadata.model_dump(mode="json"), **provenance()})
        else:
            table = (simulate_table(dataset, args.seeds, time_penalty=args.time_penalty,
                                    normalization_seconds=args.normalization_seconds)
                     if args.command == "simulate" else asyncio.run(measured(args, dataset)))
            save_table(table, args.out / "table.json")
            table_csv(table, args.out / "reward_table.csv")
            write_json(args.out / "manifest.json", {"status": "complete", **table.metadata.model_dump(mode="json"), **provenance()})
        print(f"{table.metadata.mode.upper()}: {args.command} complete: {args.out}")
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        write_json(args.out / "failure.json", {"status": "failed", "command": args.command,
                    "mode": "measured" if args.command == "collect" else ("simulated" if args.command == "simulate" else "source_table"),
                    "error_type": type(error).__name__, "completed_results": False})
        print(f"{args.command} failed ({type(error).__name__}); no completed report was published. See docs/evaluation.md.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
