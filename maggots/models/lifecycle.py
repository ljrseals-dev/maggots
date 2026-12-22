from __future__ import annotations
from enum import Enum
from threading import RLock
from datetime import datetime, timezone
from typing import Callable
import torch
from torch import nn
from .metadata import ModelMetadata

class ModelState(str, Enum):
    REGISTERED="REGISTERED"; INITIALIZING="INITIALIZING"; READY="READY"
    RUNNING="RUNNING"; IDLE="IDLE"; UNLOADING="UNLOADING"
    UNLOADED="UNLOADED"; FAILED="FAILED"

_ALLOWED = {
 ModelState.REGISTERED:{ModelState.INITIALIZING,ModelState.UNLOADED},
 ModelState.INITIALIZING:{ModelState.READY,ModelState.FAILED},
 ModelState.READY:{ModelState.RUNNING,ModelState.UNLOADING,ModelState.FAILED},
 ModelState.RUNNING:{ModelState.IDLE,ModelState.FAILED},
 ModelState.IDLE:{ModelState.RUNNING,ModelState.UNLOADING,ModelState.FAILED},
 ModelState.UNLOADING:{ModelState.UNLOADED,ModelState.FAILED},
 ModelState.UNLOADED:{ModelState.INITIALIZING},
 ModelState.FAILED:{ModelState.INITIALIZING,ModelState.UNLOADING},
}
class ModelLifecycle:
 def __init__(self, metadata: ModelMetadata, factory: Callable[[], nn.Module]):
  self.metadata,self.factory=metadata,factory
  self.state=ModelState.REGISTERED; self.instance=None; self.error=None; self._lock=RLock()
 def _transition(self,state):
  if state not in _ALLOWED[self.state]: raise RuntimeError(f"invalid model transition: {self.state.value} -> {state.value}")
  self.state=state
 def initialize(self,device="cpu"):
  with self._lock:
   if self.state not in {ModelState.REGISTERED,ModelState.UNLOADED,ModelState.FAILED}:
    if self.instance is not None and self.state in {ModelState.READY,ModelState.IDLE}: return self.instance
    raise RuntimeError(f"cannot initialize model in state {self.state.value}")
   self._transition(ModelState.INITIALIZING)
   try:
    target=torch.device(device)
    if target.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    model=self.factory()
    if not isinstance(model,nn.Module): raise TypeError("model factory must return torch.nn.Module")
    model.to(target); model.eval(); self.instance=model
    self.metadata.device=str(target); self.metadata.initialized_at=datetime.now(timezone.utc).isoformat()
    self.metadata.health="healthy"; self.error=None; self._transition(ModelState.READY)
    return model
   except Exception as exc:
    self.instance=None; self.error=f"{type(exc).__name__}: {exc}"; self.metadata.health="failed"
    self._transition(ModelState.FAILED); raise
 def begin_run(self):
  with self._lock:
   if self.state not in {ModelState.READY,ModelState.IDLE} or self.instance is None: raise RuntimeError("model is not ready")
   self._transition(ModelState.RUNNING); return self.instance
 def end_run(self,failed=False):
  with self._lock:
   if self.state!=ModelState.RUNNING: raise RuntimeError("model is not running")
   self.metadata.last_execution_at=datetime.now(timezone.utc).isoformat()
   self._transition(ModelState.FAILED if failed else ModelState.IDLE)
   if failed: self.metadata.health="failed"
 def unload(self):
  with self._lock:
   if self.state==ModelState.UNLOADED: return
   if self.state==ModelState.RUNNING: raise RuntimeError("cannot unload a running model")
   if self.state==ModelState.REGISTERED:
    self._transition(ModelState.UNLOADED); return
   self._transition(ModelState.UNLOADING); self.instance=None; self.metadata.device=None
   if torch.cuda.is_available(): torch.cuda.empty_cache()
   self._transition(ModelState.UNLOADED)
