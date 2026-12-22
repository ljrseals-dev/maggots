import unittest
import torch
from torch.utils.data import DataLoader,TensorDataset
from maggots.training import TrainingConfig,train
from maggots.distributed import DistributedManager
from maggots.agents import AgentRegistry,AgentRole,WorkOrder

class TrainingAndAgentTests(unittest.TestCase):
 def test_cpu_training(self):
  model=torch.nn.Linear(1,1)
  data=TensorDataset(torch.ones(4,1),torch.ones(4,1))
  result=train(model,DataLoader(data,batch_size=2),torch.nn.MSELoss(),TrainingConfig(epochs=1,seed=3))
  self.assertEqual(result.epochs_completed,1)
  self.assertEqual(result.device,"cpu")
 def test_agent_permission_enforced(self):
  registry=AgentRegistry()
  registry.register("verify",AgentRole.VERIFICATION_WORKER,lambda order:"ok",{"verify"})
  order=WorkOrder("CHECK",(),"result",("assert result",),agent_id="verify")
  self.assertEqual(registry.dispatch(order,"verify"),"ok")
  with self.assertRaises(PermissionError): registry.dispatch(order,"train")
 def test_distributed_status_read_only(self):
  status=DistributedManager().status()
  self.assertTrue(status.available)
  self.assertFalse(status.initialized)

if __name__=="__main__": unittest.main()
