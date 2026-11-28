"""Small, disjoint task fixtures; test suites never enter generation requests."""

import json
from pathlib import Path

from pydantic import TypeAdapter

from assistant.contracts.datasets import DatasetTask, TestSuite
from assistant.contracts.models import Example


class TaskDataset:
    def __init__(self, directory: Path):
        self.tasks = TypeAdapter(tuple[DatasetTask, ...]).validate_json(
            (directory / "tasks.json").read_text(encoding="utf-8"))
        suites = []
        for visibility in ("visible", "hidden"):
            entries = TypeAdapter(tuple[TestSuite, ...]).validate_json(
                (directory / "tests" / f"{visibility}.json").read_text(encoding="utf-8"))
            if any(s.visibility != visibility for s in entries):
                raise ValueError("suite visibility does not match its file")
            suites.extend(entries)
        task_ids = {entry.task.id for entry in self.tasks}
        if len(task_ids) != len(self.tasks) or len({s.id for s in suites}) != len(suites):
            raise ValueError("duplicate task or suite ID")
        if any(s.task_id not in task_ids for s in suites):
            raise ValueError("suite references unknown task")
        self.suites = {s.id: s for s in suites}
        for entry in self.tasks:
            owned = [s for s in suites if s.task_id == entry.task.id]
            if sorted(s.visibility for s in owned) != ["hidden", "visible"]:
                raise ValueError("each task requires separate visible and hidden suites")
            if entry.task.test_suite_id not in {s.id for s in owned if s.visibility == "visible"}:
                raise ValueError("default task suite must be its visible suite")
        # Reject non-finite JSON values before they can enter the sandbox protocol.
        json.dumps([s.model_dump(mode="json") for s in suites], allow_nan=False)

    def tasks_for(self, split: str) -> tuple[DatasetTask, ...]:
        if split not in {"demonstration", "development", "test"}:
            raise ValueError("unknown split")
        return tuple(entry for entry in self.tasks if entry.split == split)

    def demonstrations(self) -> tuple[Example, ...]:
        return tuple(entry.as_example() for entry in self.tasks_for("demonstration"))


def load_dataset(directory: Path | None = None) -> TaskDataset:
    return TaskDataset(directory if directory is not None else Path(__file__).resolve().parents[4] / "data")
