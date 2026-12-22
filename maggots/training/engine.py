from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime,timezone
from time import perf_counter
import random
import torch
from torch import nn
from torch.utils.data import DataLoader

@dataclass(frozen=True,slots=True)
class TrainingConfig:
 epochs:int=1; learning_rate:float=1e-3; seed:int=0; gradient_accumulation_steps:int=1
 gradient_clip_norm:float|None=None; device:str="cpu"
 def __post_init__(self):
  if self.epochs<1 or self.learning_rate<=0 or self.gradient_accumulation_steps<1: raise ValueError("invalid training configuration")
  if self.gradient_clip_norm is not None and self.gradient_clip_norm<=0: raise ValueError("gradient_clip_norm must be positive")
@dataclass(frozen=True,slots=True)
class TrainingResult:
 started_at:str; duration_seconds:float; epochs_completed:int; mean_loss:float; device:str; seed:int; torch_version:str
def train(model:nn.Module,loader:DataLoader,loss_fn,config:TrainingConfig):
 target=torch.device(config.device)
 if target.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
 random.seed(config.seed); torch.manual_seed(config.seed)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(config.seed)
 model.to(target); optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate)
 started=datetime.now(timezone.utc).isoformat(); begin=perf_counter(); losses=[]; completed=0; model.train()
 def step():
  if config.gradient_clip_norm is not None: torch.nn.utils.clip_grad_norm_(model.parameters(),config.gradient_clip_norm)
  optimizer.step(); optimizer.zero_grad(set_to_none=True)
 for _ in range(config.epochs):
  optimizer.zero_grad(set_to_none=True); batch_count=0
  for batch_count,batch in enumerate(loader,start=1):
   if not isinstance(batch,(tuple,list)) or len(batch)!=2: raise TypeError("batches must be (inputs, targets)")
   inputs,targets=batch; prediction=model(inputs.to(target)); loss=loss_fn(prediction,targets.to(target))
   (loss/config.gradient_accumulation_steps).backward(); losses.append(float(loss.detach().cpu()))
   if batch_count%config.gradient_accumulation_steps==0: step()
  if not batch_count: raise ValueError("training loader produced no batches")
  remainder=batch_count%config.gradient_accumulation_steps
  if remainder:
   # A short final group was divided by the full step count; restore its true average.
   for p in model.parameters():
    if p.grad is not None: p.grad.mul_(config.gradient_accumulation_steps/remainder)
   step()
  completed+=1
 model.eval()
 return TrainingResult(started,perf_counter()-begin,completed,sum(losses)/len(losses),str(target),config.seed,torch.__version__)
