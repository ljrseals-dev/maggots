from __future__ import annotations
from dataclasses import dataclass,field
from enum import Enum
from typing import Any
import uuid

class AgentRole(str,Enum):
 PLANNER="planner"; MODEL_EXECUTOR="model_executor"; TRAINING_WORKER="training_worker"
 EVALUATION_WORKER="evaluation_worker"; DATASET_WORKER="dataset_worker"
 RESOURCE_MONITOR="resource_monitor"; VERIFICATION_WORKER="verification_worker"

@dataclass(frozen=True,slots=True)
class WorkOrder:
 task_type:str
 input_references:tuple[str,...]
 expected_output:str
 validation_criteria:tuple[str,...]
 resource_requirements:dict[str,Any]=field(default_factory=dict)
 execution_limits:dict[str,Any]=field(default_factory=dict)
 task_id:str=field(default_factory=lambda:str(uuid.uuid4()))
 agent_id:str=""
 def __post_init__(self):
  if not self.task_type.strip() or not self.expected_output.strip(): raise ValueError("task_type and expected_output are required")
  if not self.agent_id.strip(): raise ValueError("agent_id is required")

class AgentRegistry:
 def __init__(self): self._agents={}
 def register(self,agent_id,role,handler,permissions):
  if not agent_id.strip(): raise ValueError("agent_id required")
  if agent_id in self._agents: raise KeyError(f"agent already registered: {agent_id}")
  if not callable(handler): raise TypeError("agent handler must be callable")
  self._agents[agent_id]=(AgentRole(role),handler,frozenset(permissions))
 def dispatch(self,order:WorkOrder,required_permission):
  if order.agent_id not in self._agents: raise KeyError(f"unknown agent: {order.agent_id}")
  role,handler,permissions=self._agents[order.agent_id]
  if required_permission not in permissions: raise PermissionError("agent lacks required permission")
  return handler(order)
 def list(self): return tuple((key,value[0].value,tuple(sorted(value[2]))) for key,value in sorted(self._agents.items()))
