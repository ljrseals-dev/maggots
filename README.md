# Maggots

**Maggots** is a modular PyTorch orchestration layer for registering models, composing inference pipelines, selecting execution devices, and recording reproducible runs.

This repository orchestrates PyTorch; it does **not** reimplement, vendor, or fork the PyTorch framework. The first milestone is a small, testable CPU-first core with optional CUDA execution.

## Status

Initial orchestration foundation. Hardware-specific acceleration, distributed execution, training orchestration, service APIs, and external model adapters are future stages—not claimed as implemented.

## Requirements

- Python 3.10+
- PyTorch 2.4+ (install the build appropriate for your CPU/CUDA environment)

Install:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Quick start

```python
import torch
from maggots import ModelRegistry, Orchestrator, Pipeline, PipelineStep

class Double(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * 2

registry = ModelRegistry()
registry.register("double", Double())
runner = Orchestrator(registry, device="cpu")
pipeline = Pipeline([PipelineStep("double", "double")])
result = runner.run(pipeline, torch.tensor([1.0, 2.0]))
print(result.output)  # tensor([2., 4.])
```

## Design

- **Registry:** explicit, duplicate-safe model registration and lookup.
- **Pipeline:** ordered, named steps with validated references.
- **Orchestrator:** device placement, inference-mode execution, timings, and structured run results.
- **Resource inspection:** reports available CPU/CUDA device information without silently changing devices.
- **Reproducibility:** run IDs, timestamps, model names, device, step timings, and errors are captured in results.

No implicit downloads, remote code execution, model deserialization from untrusted files, telemetry, or background GPU allocation.

## Development

```bash
python -m unittest discover -s tests -v
maggots doctor
```

CUDA checks are conditional on the installed PyTorch build and available hardware. CPU tests are the baseline; CUDA availability is not inferred from a successful import.

## Roadmap

1. CPU-first model registry and sequential inference orchestration.
2. Resource-aware scheduling, bounded concurrency, and cancellation.
3. Training jobs, checkpoint policy, and reproducible experiment tracking.
4. Distributed execution through supported PyTorch APIs (DDP/FSDP/TorchElastic) where validated.
5. Optional adapters for external VLA/RUA or other model runtimes.

Each stage must preserve a working baseline and provide executable evidence before being marked complete.
