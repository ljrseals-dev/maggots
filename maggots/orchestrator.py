"""CPU-first PyTorch inference orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

import torch
from torch import nn

from .pipeline import Pipeline
from .registry import ModelRegistry


@dataclass(frozen=True, slots=True)
class StepTiming:
    step: str
    model: str
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    started_at: str
    device: str
    output: object
    timings: tuple[StepTiming, ...]


class Orchestrator:
    """Runs registered modules in pipeline order on an explicitly selected device."""

    def __init__(self, registry: ModelRegistry, device: str | torch.device = "cpu") -> None:
        self.registry = registry
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this PyTorch environment")

    def run(self, pipeline: Pipeline, value: object) -> RunResult:
        run_id = str(uuid4())
        started_at = datetime.now(timezone.utc).isoformat()
        current = value
        timings: list[StepTiming] = []

        with torch.inference_mode():
            for step in pipeline.steps:
                model = self.registry.get(step.model)
                if not isinstance(model, nn.Module):
                    raise TypeError(f"registered object for {step.model!r} is not a torch module")
                model = model.to(self.device)
                model.eval()
                current = self._move_input(current, self.device)
                start = perf_counter()
                current = self._invoke(model, current)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                timings.append(StepTiming(step.name, step.model, perf_counter() - start))

        return RunResult(run_id, started_at, str(self.device), current, tuple(timings))

    @classmethod
    def _move_input(cls, value: object, device: torch.device) -> object:
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, tuple):
            items = [cls._move_input(item, device) for item in value]
            # namedtuples take positional fields, not a single iterable
            return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        if isinstance(value, list):
            return [cls._move_input(item, device) for item in value]
        if isinstance(value, dict):
            return {key: cls._move_input(item, device) for key, item in value.items()}
        return value

    @staticmethod
    def _invoke(model: nn.Module, value: object) -> object:
        if isinstance(value, tuple):
            return model(*value)
        if isinstance(value, dict):
            return model(**value)
        return model(value)
