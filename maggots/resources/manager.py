from __future__ import annotations
from dataclasses import dataclass
from threading import RLock
import os, platform, uuid
import torch

@dataclass(frozen=True,slots=True)
class ResourceRequest:
 device:str="auto"; memory_bytes:int=0; cpu_threads:int=1; allow_cpu_fallback:bool=True
 def __post_init__(self):
  if self.memory_bytes<0 or self.cpu_threads<1: raise ValueError("invalid resource request")
@dataclass(frozen=True,slots=True)
class ResourceReservation:
 reservation_id:str; device:str; memory_bytes:int; cpu_threads:int

class ResourceManager:
 def __init__(self): self._reservations={}; self._lock=RLock()
 def inventory(self):
  devices=[]
  if torch.cuda.is_available():
   for i in range(torch.cuda.device_count()):
    p=torch.cuda.get_device_properties(i); free=total=None
    try: free,total=torch.cuda.mem_get_info(i)
    except (RuntimeError,AttributeError): pass
    devices.append({"index":i,"device":f"cuda:{i}","compute_capability":f"{p.major}.{p.minor}","name":p.name,"total_memory_bytes":p.total_memory,
                    "free_memory_bytes":free,"utilization_percent":None})
  try:
   import psutil
   ram={"total_bytes":psutil.virtual_memory().total,"available_bytes":psutil.virtual_memory().available}
  except ImportError: ram={"total_bytes":None,"available_bytes":None}
  with self._lock: held=list(self._reservations.values())
  return {"python":platform.python_version(),"torch":torch.__version__,"cpu_count":os.cpu_count(),
          "ram":ram,"cuda_available":torch.cuda.is_available(),"devices":devices,
          "reservations":[{"reservation_id":r.reservation_id,"device":r.device,
            "memory_bytes":r.memory_bytes,"cpu_threads":r.cpu_threads} for r in held]}
 def reserve(self,request:ResourceRequest):
  with self._lock:
   req=request.device
   if req=="cpu": device="cpu"
   elif req.startswith("cuda:"):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    idx=int(req.split(":",1)[1])
    if idx<0 or idx>=torch.cuda.device_count(): raise ValueError("CUDA index out of range")
    device=req
   elif req=="auto":
    candidates=[]
    if torch.cuda.is_available():
     for i in range(torch.cuda.device_count()):
      try: free,_=torch.cuda.mem_get_info(i)
      except (RuntimeError,AttributeError): free=None
      used=sum(x.memory_bytes for x in self._reservations.values() if x.device==f"cuda:{i}")
      if free is None or free-used>=request.memory_bytes: candidates.append((-(free or 0)+used,i))
    device=f"cuda:{min(candidates)[1]}" if candidates else "cpu"
    if device=="cpu" and not request.allow_cpu_fallback:
     raise RuntimeError("no CUDA device satisfies reservation")
   else: raise ValueError("device must be auto, cpu, or cuda:N")
   if device.startswith("cuda:"):
    free,_=torch.cuda.mem_get_info(torch.device(device))
    used=sum(x.memory_bytes for x in self._reservations.values() if x.device==device)
    if request.memory_bytes>max(0,free-used): raise MemoryError("GPU memory budget exceeded")
   r=ResourceReservation(str(uuid.uuid4()),device,request.memory_bytes,request.cpu_threads)
   self._reservations[r.reservation_id]=r; return r
 def release(self,reservation_id):
  with self._lock:
   if reservation_id not in self._reservations: raise KeyError(f"unknown reservation: {reservation_id}")
   del self._reservations[reservation_id]
