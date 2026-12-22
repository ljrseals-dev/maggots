import json,tempfile,unittest
from pathlib import Path
from maggots.config import load_config
from maggots.observability import write_manifest

class ConfigManifestTests(unittest.TestCase):
 def test_json_config(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"config.json"; p.write_text('{"seed": 9}')
   self.assertEqual(load_config(p),{"seed":9})
 def test_manifest_atomic_output(self):
  with tempfile.TemporaryDirectory() as d:
   path=write_manifest(d,{"run_id":"r1","commit_sha":"abc"})
   data=json.loads(path.read_text())
   self.assertEqual(data["commit_sha"],"abc")
   self.assertEqual(len(data["manifest_sha256"]),64)

if __name__=="__main__": unittest.main()
