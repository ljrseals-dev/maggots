import json,tempfile,unittest
from pathlib import Path
import torch
from torch.utils.data import DataLoader,TensorDataset
from maggots.checkpoints import CheckpointManager
from maggots.jobs import JobManager
from maggots.models import LifecycleRegistry,ModelMetadata
from maggots.observability import write_manifest
from maggots.resources import ResourceManager,ResourceRequest
from maggots.training import TrainingConfig,train

class RegressionTests(unittest.TestCase):
 def test_unregister_never_initialized_model(self):
  registry=LifecycleRegistry(); registry.register(ModelMetadata("m"),lambda:None)
  registry.unregister("m")
  self.assertNotIn("m",registry)

 def test_job_cancel(self):
  with tempfile.TemporaryDirectory() as d:
   jobs=JobManager(Path(d)/"jobs.sqlite"); job=jobs.create("TRAIN",{})
   self.assertEqual(jobs.cancel(job.job_id).state,"CANCELLED")
   with self.assertRaises(RuntimeError): jobs.cancel(job.job_id)
   with self.assertRaises(KeyError): jobs.cancel("missing")

 def test_manifest_hash_ignores_supplied_hash(self):
  with tempfile.TemporaryDirectory() as d:
   data=json.loads(write_manifest(d,{"run_id":"r","created_at":"t","manifest_sha256":"old"}).read_text())
   digest=data.pop("manifest_sha256")
   import hashlib
   self.assertEqual(digest,hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest())

 def test_no_cpu_fallback_is_honored(self):
  if torch.cuda.is_available(): self.skipTest("CPU-only behavior")
  with self.assertRaises(RuntimeError): ResourceManager().reserve(ResourceRequest(allow_cpu_fallback=False))

 def test_checkpoints_survive_directory_move(self):
  with tempfile.TemporaryDirectory() as d:
   model=torch.nn.Linear(1,1); CheckpointManager(Path(d)/"a").save("c",model,model_id="m")
   (Path(d)/"a").rename(Path(d)/"b")
   other=torch.nn.Linear(1,1); CheckpointManager(Path(d)/"b").load_into("c",other)
   self.assertTrue(torch.equal(model.weight,other.weight))

 def test_partial_accumulation_group_matches_true_average(self):
  data=TensorDataset(torch.ones(2,1),torch.ones(2,1)); grads=[]
  for steps in (1,4):
   torch.manual_seed(0); model=torch.nn.Linear(1,1)
   train(model,DataLoader(data,batch_size=2),torch.nn.MSELoss(),TrainingConfig(gradient_accumulation_steps=steps))
   grads.append(model.weight.detach().clone())
  self.assertTrue(torch.allclose(*grads))

 def test_empty_loader_is_rejected(self):
  data=TensorDataset(torch.empty(0,1),torch.empty(0,1))
  with self.assertRaises(ValueError):
   train(torch.nn.Linear(1,1),DataLoader(data),torch.nn.MSELoss(),TrainingConfig())

if __name__=="__main__": unittest.main()
