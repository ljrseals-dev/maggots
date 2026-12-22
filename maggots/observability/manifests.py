from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,tempfile
def write_manifest(directory,payload):
 if not isinstance(payload,dict): raise TypeError("payload must be a dictionary")
 root=Path(directory).expanduser().resolve(); root.mkdir(parents=True,exist_ok=True)
 record=dict(payload); record.setdefault("created_at",datetime.now(timezone.utc).isoformat())
 encoded=json.dumps(record,sort_keys=True,separators=(",",":"),default=str).encode()
 record["manifest_sha256"]=hashlib.sha256(encoded).hexdigest()
 fd,name=tempfile.mkstemp(prefix=".manifest-",suffix=".tmp",dir=root)
 target=root/f"{record.get('run_id','run')}.json"
 try:
  with os.fdopen(fd,"w",encoding="utf-8") as stream:
   json.dump(record,stream,sort_keys=True,indent=2,default=str); stream.flush(); os.fsync(stream.fileno())
  os.replace(name,target)
 finally:
  if os.path.exists(name): os.unlink(name)
 return target
