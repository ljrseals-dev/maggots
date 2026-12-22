# Agent orchestration

Agents are registered Python handlers with explicit roles and permission sets. WorkOrder is a structured, immutable task envelope. Dispatch checks the requested permission before invoking the handler. The interface does not execute shell commands, import code from work orders, or grant filesystem/network access. This is an in-process adapter, not a distributed agent runtime.
