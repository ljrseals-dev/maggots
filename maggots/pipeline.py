"""Declarative sequential pipeline definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PipelineStep:
    name: str
    model: str

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.model.strip():
            raise ValueError("step name and model name must be non-empty")


class Pipeline:
    def __init__(self, steps: list[PipelineStep] | tuple[PipelineStep, ...]) -> None:
        if not steps:
            raise ValueError("pipeline must contain at least one step")
        names = [step.name for step in steps]
        if len(names) != len(set(names)):
            raise ValueError("pipeline step names must be unique")
        self._steps = tuple(steps)

    @property
    def steps(self) -> tuple[PipelineStep, ...]:
        return self._steps
