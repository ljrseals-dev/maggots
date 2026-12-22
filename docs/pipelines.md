# Pipelines

Pipelines are ordered sequences of named model references validated by the original pipeline implementation. Each step receives the previous step's output. Structured tuple and dictionary values are passed using the original orchestrator's positional/keyword convention. Schema-level input/output contracts, DAG scheduling, conditional branches, and parallel fan-out are not implemented.
