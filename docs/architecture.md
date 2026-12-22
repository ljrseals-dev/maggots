# Architecture: initial orchestration core

## Responsibility boundary

Maggots coordinates already-created PyTorch modules. PyTorch remains responsible for tensor operations, autograd, device kernels, compilation, and distributed primitives. Maggots does not duplicate those facilities.

## Execution path

1. Caller creates or obtains a trusted `torch.nn.Module`.
2. Caller explicitly registers the module under a stable name.
3. Caller defines an ordered `Pipeline` referencing registered names.
4. `Orchestrator` moves the module and tensor inputs to the selected device, switches the module to evaluation mode, and executes under `torch.inference_mode()`.
5. A `RunResult` records run ID, UTC start time, device, output, and per-step elapsed time.

## Safety and lifecycle constraints

- No automatic model downloads or remote code imports.
- No loading of pickle-based model artifacts.
- No shell execution from model metadata.
- Device selection is explicit; CUDA requests fail closed if CUDA is unavailable.
- This milestone is inference-only. It does not change optimizer state or perform training.
- Models are moved to the selected device at execution time. Shared-model concurrency and model residency policies are not yet implemented; do not run concurrent jobs against the same model instance.
- Timings are local wall-clock measurements. CUDA timing synchronizes after each step; performance claims require dedicated benchmark methodology and recorded hardware/software details.

## Next architecture gates

Before adding concurrent scheduling, define ownership and locking for model instances, memory budgets, cancellation semantics, and cleanup behavior. Before distributed execution, add rank topology validation, failure handling, and multi-process integration tests. Never report a distributed or accelerator path as supported solely because its import succeeds.
