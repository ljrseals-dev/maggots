from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime,timezone
from pathlib import Path
import json,sqlite3,uuid

_ALLOWED={"CREATED":{"QUEUED","CANCELLED"},"QUEUED":{"ALLOCATING","CANCELLED"},
 "ALLOCATING":{"RUNNING","FAILED","CANCELLED","QUEUED"},
 "RUNNING":{"COMPLETED","FAILED","CANCELLED","PAUSED"},"PAUSED":{"QUEUED","CANCELLED"},
 "FAILED":{"RETRYING"},"RETRYING":{"QUEUED","FAILED","CANCELLED"}}
@dataclass(frozen=True,slots=True)
class JobRecord:
 job_id:str; job_type:str; state:str; config:dict; priority:int; created_at:str; updated_at:str; error:str|None=None
class JobManager:
 def __init__(self,database):
  path=Path(database).expanduser().resolve(); path.parent.mkdir(parents=True,exist_ok=True); self.database=str(path)
  with self._connect() as db:
   db.execute("""CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY,job_type TEXT NOT NULL,state TEXT NOT NULL,config TEXT NOT NULL,priority INTEGER NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,error TEXT)""")
 @contextmanager
 def _connect(self):
  # sqlite3's own context manager commits but never closes, so close here.
  db=sqlite3.connect(self.database,timeout=30); db.row_factory=sqlite3.Row
  try:
   with db: yield db
  finally: db.close()
 @staticmethod
 def _record(row):
  return JobRecord(row["job_id"],row["job_type"],row["state"],json.loads(row["config"]),row["priority"],row["created_at"],row["updated_at"],row["error"])
 def create(self,job_type,config,priority=0):
  if job_type not in {"TRAIN","EVALUATE","INFER","VALIDATE","CHECKPOINT","PIPELINE"}: raise ValueError("unsupported job type")
  if not isinstance(config,dict): raise TypeError("job config must be a dictionary")
  now=datetime.now(timezone.utc).isoformat(); record=JobRecord(str(uuid.uuid4()),job_type,"CREATED",config,priority,now,now)
  with self._connect() as db:
   db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?)",(record.job_id,job_type,"CREATED",json.dumps(config),priority,now,now,None))
  return record
 def transition(self,job_id,state,error=None):
  with self._connect() as db:
   db.execute("BEGIN IMMEDIATE")  # lock before reading so two writers can't both transition
   row=db.execute("SELECT * FROM jobs WHERE job_id=?",(job_id,)).fetchone()
   if row is None: raise KeyError(f"unknown job: {job_id}")
   if state not in _ALLOWED.get(row["state"],set()): raise RuntimeError(f"invalid job transition: {row['state']} -> {state}")
   now=datetime.now(timezone.utc).isoformat()
   db.execute("UPDATE jobs SET state=?,updated_at=?,error=? WHERE job_id=?",(state,now,error,job_id))
  return self.get(job_id)
 def get(self,job_id):
  with self._connect() as db: row=db.execute("SELECT * FROM jobs WHERE job_id=?",(job_id,)).fetchone()
  if row is None: raise KeyError(f"unknown job: {job_id}")
  return self._record(row)
 def list(self,states=None):
  with self._connect() as db:
   if states:
    marks=",".join("?" for _ in states); rows=db.execute(f"SELECT * FROM jobs WHERE state IN ({marks}) ORDER BY priority DESC,created_at",states).fetchall()
   else: rows=db.execute("SELECT * FROM jobs ORDER BY priority DESC,created_at").fetchall()
  return tuple(self._record(r) for r in rows)
 def cancel(self,job_id):
  """Cancel a job that has not started; the state check and update are one statement."""
  now=datetime.now(timezone.utc).isoformat()
  with self._connect() as db:
   cur=db.execute("UPDATE jobs SET state='CANCELLED',updated_at=? WHERE job_id=? AND state IN ('CREATED','QUEUED','PAUSED')",(now,job_id))
  job=self.get(job_id)
  if not cur.rowcount: raise RuntimeError(f"job cannot be safely cancelled from state {job.state}")
  return job
 def recover_interrupted(self):
  now=datetime.now(timezone.utc).isoformat()
  with self._connect() as db:
   cur=db.execute("UPDATE jobs SET state='FAILED',updated_at=?,error=? WHERE state IN ('RUNNING','ALLOCATING')",(now,"process restarted; automatic replay is disabled"))
   return cur.rowcount
