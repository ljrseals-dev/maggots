from __future__ import annotations
from pathlib import Path
import json,tomllib

def load_config(path):
 file=Path(path).expanduser().resolve()
 if not file.is_file(): raise FileNotFoundError(file)
 suffix=file.suffix.lower()
 with file.open("rb") as stream:
  if suffix==".toml": value=tomllib.load(stream)
  elif suffix==".json": value=json.loads(stream.read().decode("utf-8"))
  else: raise ValueError("configuration format must be TOML or JSON")
 if not isinstance(value,dict): raise ValueError("configuration root must be an object")
 return value
