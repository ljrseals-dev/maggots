# Observability

write_manifest emits an atomic JSON manifest and computes a SHA-256 digest over its canonical pre-digest payload. Callers must supply truthful run facts; the helper does not infer model identity, commit SHA, hardware, metrics, or artifact provenance. GPU utilization telemetry and centralized metrics/tracing are not implemented.
