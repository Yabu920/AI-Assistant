import json

import pytest

from assistant.datasets import load_dataset
from assistant.generation.prompts import build_prompt
from assistant.contracts.models import ARMS, GenerationRequest


def test_dataset_splits_and_hidden_tests_stay_out_of_prompts():
    dataset = load_dataset()
    splits = [{entry.task.id for entry in dataset.tasks_for(split)}
              for split in ("demonstration", "development", "test")]
    assert all(splits)
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])
    assert len(dataset.suites) == len(dataset.tasks) * 2
    for entry in dataset.tasks:
        owned = [s for s in dataset.suites.values() if s.task_id == entry.task.id]
        assert {s.visibility for s in owned} == {"visible", "hidden"}
        assert all(s.cases for s in owned)
    entry = dataset.tasks_for("test")[0]
    prompt = json.loads(build_prompt(GenerationRequest(task=entry.task, arm=ARMS[3],
                                                       examples=dataset.demonstrations())))
    assert set(prompt["task"]) == {"instruction", "language"}
    assert len(prompt["examples"]) == len(splits[0])
    assert "cases" not in prompt
    with pytest.raises(ValueError):
        entry.as_example()


def test_duplicate_tasks_rejected(tmp_path):
    dataset = load_dataset()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tasks.json").write_text(json.dumps([dataset.tasks[0].model_dump()] * 2))
    for visibility in ("visible", "hidden"):
        (tmp_path / "tests" / f"{visibility}.json").write_text("[]")
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(tmp_path)
