# Inference

The original `Orchestrator` and `Pipeline` remain the baseline sequential inference path. Inputs may be tensors, tuples, lists, and dictionaries; tuple inputs are positional arguments and dictionary inputs are keyword arguments. The contract is model-defined and no arbitrary model signature is inferred. This milestone does not implement asynchronous scheduling, request queues, cancellation, dynamic batching, or concurrency-safe shared model residency.
