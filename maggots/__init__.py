"""Maggots: modular orchestration for PyTorch models."""

from .orchestrator import Orchestrator, RunResult
from .pipeline import Pipeline, PipelineStep
from .registry import ModelRegistry

__all__ = ["ModelRegistry", "Orchestrator", "Pipeline", "PipelineStep", "RunResult"]
__version__ = "0.1.0"
