# Maggots architecture

## Responsibility boundary

Maggots coordinates trusted PyTorch modules, resource reservations, training helpers, checkpoint artifacts, job metadata, and orchestration evidence. PyTorch remains responsible for tensor computation, autograd, optimizer primitives, and distributed collectives.

## Current execution layers

- **Control plane:** CLI and Python APIs.
- **Model management:** lifecycle-aware factory registry, explicit state transitions, metadata.
- **Resources:** read-only CPU/CUDA discovery and advisory reservation accounting.
- **Inference:** original sequential pipeline and orchestrator.
- **Training:** explicit single-process loop built on torch.nn, DataLoader, and torch.optim.
- **Artifacts:** tensor-only state-dict checkpoints with SHA-256 verification and restricted loading.
- **Jobs:** SQLite metadata state machine; restart recovery marks in-flight jobs failed rather than replaying them.
- **Distributed:** process-group initialization/status/cleanup adapter over torch.distributed.
- **Agents:** structured in-process work orders with permission checks.
- **Evidence:** atomic JSON manifests.

## Safety boundaries

No implicit model downloads, remote imports, config-triggered shell commands, or arbitrary object deserialization. A model factory must be supplied by trusted application code. Agent handlers are trusted in-process Python and are not sandboxed. GPU reservations are advisory and never guarantee physical free memory. Active models are not silently migrated.

## Known gaps

The current stage does not yet provide DDP/FSDP2 wrappers, DeviceMesh/DTensor, TorchElastic orchestration, durable worker execution, dynamic batching, queue backpressure, cancellation races, optimizer-state resume, AMP, schedulers, validation orchestration, retention policies, GPU utilization telemetry, or a full benchmark suite. Multi-process and GPU support must remain unclaimed until their integration tests pass.

## Integration sequence

Establish model lifecycle and resource ownership first; add durable job execution and cancellation semantics next; then implement distributed wrappers and multi-process tests. Hardware-specific acceptance must name the actual device/runtime and attach executed evidence.
