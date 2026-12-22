from __future__ import annotations
from dataclasses import dataclass
import os
import torch
import torch.distributed as dist
@dataclass(frozen=True,slots=True)
class DistributedStatus:
 available:bool; initialized:bool; rank:int|None; world_size:int|None; backend:str|None
class DistributedManager:
 def status(self):
  active=dist.is_available() and dist.is_initialized()
  return DistributedStatus(dist.is_available(),active,dist.get_rank() if active else None,
   dist.get_world_size() if active else None,str(dist.get_backend()) if active else None)
 def initialize(self,backend="gloo",init_method="env://",rank=None,world_size=None):
  if not dist.is_available(): raise RuntimeError("torch.distributed unavailable")
  if dist.is_initialized(): raise RuntimeError("process group already initialized")
  er,ew=os.getenv("RANK"),os.getenv("WORLD_SIZE")
  rank=rank if rank is not None else (int(er) if er is not None else None)
  world_size=world_size if world_size is not None else (int(ew) if ew is not None else None)
  if rank is None or world_size is None or world_size<1: raise ValueError("rank/world_size required")
  if not 0<=rank<world_size: raise ValueError("rank must satisfy 0 <= rank < world_size")
  if backend=="nccl" and not torch.cuda.is_available(): raise RuntimeError("NCCL requires CUDA")
  dist.init_process_group(backend=backend,init_method=init_method,rank=rank,world_size=world_size)
  return self.status()
 def shutdown(self):
  if dist.is_available() and dist.is_initialized(): dist.destroy_process_group()
