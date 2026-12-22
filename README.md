# Maggots

**Maggots** is a modular orchestration layer for PyTorch. PyTorch performs tensor computation; Maggots coordinates model lifecycle, resources, inference, training helpers, checkpoints, durable job metadata, distributed process-group setup, agent work orders, and execution evidence.

## Current status

Maggots-PyTorch-01 provides a CPU-first model registry and sequential inference pipeline. MAGGOTS-PYTORCH-02 adds the infrastructure modules listed below. This is an incremental engineering build, not a production-readiness claim.

## Requirements and installation

- Python 3.10+
- PyTorch 2.4+ (install a build appropriate for the host)
- Optional `psutil` for RAM inventory

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -e .
```

## Quick start

```python
import torch
from maggots import ModelRegistry, Orchestrator, Pipeline, PipelineStep

class Double(torch.nn.Module):
    def forward(self, value):
        return value * 2

registry = ModelRegistry()
registry.register("double", Double())
result = Orchestrator(registry, device="cpu").run(
    Pipeline([PipelineStep("double-step", "double")]),
    torch.tensor([1.0, 2.0]),
)
print(result.output)
```

## Added infrastructure

- `maggots.models`: factory-based lifecycle registry and explicit state transitions.
- `maggots.resources`: CPU/CUDA inventory and advisory GPU memory reservations.
- `maggots.training`: small native PyTorch training loop.
- `maggots.checkpoints`: tensor-only state-dict checkpoints, SHA-256 verification, restricted loading.
- `maggots.jobs`: SQLite job metadata and conservative interrupted-job recovery.
- `maggots.distributed`: guarded `torch.distributed` process-group adapter.
- `maggots.agents`: structured work orders and permission-checked in-process handlers.
- `maggots.config`: JSON and TOML configuration loading.
- `maggots.observability`: atomic JSON run manifests.

## CLI

```bash
maggots doctor
maggots system info
maggots devices list
maggots jobs list
maggots jobs inspect JOB_ID
maggots jobs cancel JOB_ID
maggots distributed inspect
```

The jobs database defaults to `~/.maggots/jobs.sqlite`; override it with `maggots jobs --database PATH ...`.

## Validation

```bash
python -m unittest discover -s tests -v
maggots doctor
```

GPU and multi-process distributed tests require suitable hardware and runtime support. No large model downloads occur in ordinary CI. Do not interpret an available import or a successful single-process test as proof of DDP, FSDP2, NCCL, or TorchElastic support.

## Security and limitations

Maggots does not download models, execute configuration-provided Python, or run shell commands for agents. Checkpoint loading uses SHA-256 verification and `weights_only=True`. Resource reservations are advisory, not guarantees of physical memory. Restart recovery marks interrupted jobs failed rather than replaying work. Agent handlers are trusted in-process Python and are not OS-sandboxed.

See [architecture](docs/architecture.md), [model management](docs/model-management.md), [resource management](docs/resource-management.md), [training](docs/training.md), [checkpoint management](docs/checkpoint-management.md), [job management](docs/job-management.md), [distributed execution](docs/distributed-execution.md), [agent orchestration](docs/agent-orchestration.md), [observability](docs/observability.md), and [security](docs/security.md).
