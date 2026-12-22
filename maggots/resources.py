"""Read-only runtime and device diagnostics."""

from __future__ import annotations

import os
import platform
import torch


def runtime_report() -> dict[str, object]:
    """Return runtime facts; does not initialize a model or allocate a CUDA context."""
    cuda_available = torch.cuda.is_available()
    devices: list[dict[str, object]] = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({
                "index": index,
                "name": props.name,
                "total_memory_bytes": props.total_memory,
                "compute_capability": f"{props.major}.{props.minor}",
            })
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_devices": devices,
        "cpu_count": os.cpu_count(),
    }
