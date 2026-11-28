"""JSON-only trusted task fixtures shared by dataset loading and testing."""

from typing import Literal

from pydantic import Field, JsonValue, model_validator

from .models import Contract, Example, Identifier, Task


class TestCase(Contract):
    args: tuple[JsonValue, ...] = ()
    kwargs: dict[str, JsonValue] = Field(default_factory=dict)
    expected: JsonValue


class TestSuite(Contract):
    id: Identifier
    task_id: Identifier
    visibility: Literal["visible", "hidden"]
    function_name: Identifier
    cases: tuple[TestCase, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def simple_function_name(self) -> "TestSuite":
        if not self.function_name.isidentifier() or self.function_name.startswith("_"):
            raise ValueError("function_name must be a public Python identifier")
        return self


class DatasetTask(Contract):
    task: Task
    split: Literal["demonstration", "development", "test"]
    reference_code: str | None = None

    @model_validator(mode="after")
    def reference_only_for_demonstrations(self) -> "DatasetTask":
        if (self.split == "demonstration") != bool(self.reference_code):
            raise ValueError("only demonstrations must contain reference code")
        return self

    def as_example(self) -> Example:
        if self.split != "demonstration":
            raise ValueError("cannot use development or test tasks as demonstrations")
        return Example(instruction=self.task.instruction, reference_code=self.reference_code)
