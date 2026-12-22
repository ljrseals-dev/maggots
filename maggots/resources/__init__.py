"""Resource discovery and reservation, including legacy diagnostics API."""
import platform
import torch
from .manager import ResourceManager, ResourceRequest, ResourceReservation

def runtime_report():
    inventory=ResourceManager().inventory()
    return {
        "python": inventory["python"],
        "platform": platform.platform(),
        "torch": inventory["torch"],
        "cuda_build": torch.version.cuda,
        "cuda_available": inventory["cuda_available"],
        "cuda_devices": inventory["devices"],
        "cpu_count": inventory["cpu_count"],
    }

__all__=["ResourceManager","ResourceRequest","ResourceReservation","runtime_report"]
