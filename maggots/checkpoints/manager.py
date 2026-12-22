from __future__ import annotations
from dataclasses import asdict,dataclass
from pathlib import Path
import hashlib,json,os,tempfile
import torch
from torch import nn

@dataclass(frozen=True,slots=True)
class CheckpointRecord:
 checkpoint_id:str; path:str; sha256:str; model_id:str; model_version:str; created_at:str

class CheckpointManager:
 def __init__(self,root):
  self.root=Path(root).expanduser().resolve(); self.root.mkdir(parents=True,exist_ok=True)
  self.index_path=self.root/"index.json"
 def _index(self):
  if not self.index_path.exists(): return {}
  value=json.loads(self.index_path.read_text(encoding="utf-8"))
  if not isinstance(value,dict): raise ValueError("invalid checkpoint index")
  return value
 @staticmethod
 def _hash(path):
  h=hashlib.sha256()
  with path.open("rb") as f:
   for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
  return h.hexdigest()
 def save(self,checkpoint_id,model:nn.Module,*,model_id,model_version="0"):
  if not checkpoint_id or Path(checkpoint_id).name!=checkpoint_id or checkpoint_id in {".",".."}:
   raise ValueError("invalid checkpoint_id")
  target=(self.root/f"{checkpoint_id}.pt").resolve()
  if target.parent!=self.root: raise ValueError("checkpoint path escapes root")
  if target.exists(): raise FileExistsError(f"checkpoint already exists: {checkpoint_id}")
  fd,tmp=tempfile.mkstemp(prefix=".checkpoint-",suffix=".tmp",dir=self.root); os.close(fd); temp=Path(tmp)
  try:
   torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temp)
   with temp.open("rb") as f: os.fsync(f.fileno())
   digest=self._hash(temp); os.link(temp,target); temp.unlink()
   from datetime import datetime,timezone
   rec=CheckpointRecord(checkpoint_id,str(target),digest,model_id,model_version,datetime.now(timezone.utc).isoformat())
   index=self._index(); index[checkpoint_id]=asdict(rec)
   fd,tmp_index=tempfile.mkstemp(prefix=".index-",suffix=".tmp",dir=self.root)
   try:
    with os.fdopen(fd,"w",encoding="utf-8") as f:
     json.dump(index,f,sort_keys=True,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp_index,self.index_path)
   finally:
    if os.path.exists(tmp_index): os.unlink(tmp_index)
   return rec
  finally:
   if temp.exists(): temp.unlink()
 def verify(self,checkpoint_id):
  rec=self._index().get(checkpoint_id)
  if rec is None: raise KeyError(f"unknown checkpoint: {checkpoint_id}")
  path=Path(rec["path"]).resolve()
  return path.parent==self.root and path.is_file() and self._hash(path)==rec["sha256"]
 def load_into(self,checkpoint_id,model):
  if not self.verify(checkpoint_id): raise ValueError("checkpoint integrity verification failed")
  state=torch.load(self._index()[checkpoint_id]["path"],map_location="cpu",weights_only=True)
  if not isinstance(state,dict) or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()):
   raise ValueError("checkpoint must be a tensor-only state dictionary")
  model.load_state_dict(state,strict=True)
 def list(self):
  return tuple(CheckpointRecord(**v) for _,v in sorted(self._index().items()))
