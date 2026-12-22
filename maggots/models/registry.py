from __future__ import annotations
from threading import RLock
from .lifecycle import ModelLifecycle
from .metadata import ModelMetadata

class LifecycleRegistry:
 def __init__(self):
  self._items={}; self._lock=RLock()
 def register(self,metadata:ModelMetadata,factory):
  with self._lock:
   if metadata.model_id in self._items: raise KeyError(f"model already registered: {metadata.model_id}")
   item=ModelLifecycle(metadata,factory); self._items[metadata.model_id]=item; return item
 def get(self,model_id):
  try: return self._items[model_id]
  except KeyError as exc: raise KeyError(f"unknown model: {model_id}") from exc
 def unregister(self,model_id):
  with self._lock:
   item=self.get(model_id)
   if item.state.value not in {"REGISTERED","UNLOADED","FAILED"}: raise RuntimeError("unload model before unregistering")
   item.unload(); del self._items[model_id]
 def list(self):
  with self._lock: return tuple(self._items[k].metadata for k in sorted(self._items))
 def __contains__(self,model_id): return model_id in self._items
