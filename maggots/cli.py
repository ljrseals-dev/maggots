"""Maggots command-line diagnostics and durable job inspection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .resources import runtime_report
from .jobs import JobManager
from .distributed import DistributedManager

def _jobs(args):
    manager=JobManager(args.database)
    if args.jobs_command=="list":
        print(json.dumps([{"job_id":j.job_id,"type":j.job_type,"state":j.state,
                           "priority":j.priority,"created_at":j.created_at} for j in manager.list()],indent=2))
    elif args.jobs_command=="inspect":
        job=manager.get(args.job_id)
        print(json.dumps({"job_id":job.job_id,"type":job.job_type,"state":job.state,
                          "config":job.config,"priority":job.priority,"error":job.error},indent=2))
    elif args.jobs_command=="cancel":
        job=manager.get(args.job_id)
        if job.state not in {"CREATED","QUEUED","PAUSED"}:
            raise SystemExit("job cannot be safely cancelled from its current state")
        manager.transition(args.job_id,"CANCELLED")
        print(f"cancelled {args.job_id}")

def main() -> None:
    parser=argparse.ArgumentParser(prog="maggots",description="PyTorch orchestration utilities")
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("doctor",help="show runtime diagnostics")
    system=sub.add_parser("system"); system_sub=system.add_subparsers(dest="system_command",required=True)
    system_sub.add_parser("info")
    devices=sub.add_parser("devices"); devices_sub=devices.add_subparsers(dest="devices_command",required=True)
    devices_sub.add_parser("list")
    jobs=sub.add_parser("jobs"); jobs.add_argument("--database",default=str(Path.home()/".maggots"/"jobs.sqlite"))
    jobs_sub=jobs.add_subparsers(dest="jobs_command",required=True)
    jobs_sub.add_parser("list")
    inspect=jobs_sub.add_parser("inspect"); inspect.add_argument("job_id")
    cancel=jobs_sub.add_parser("cancel"); cancel.add_argument("job_id")
    distributed=sub.add_parser("distributed"); distributed_sub=distributed.add_subparsers(dest="distributed_command",required=True)
    distributed_sub.add_parser("inspect")
    args=parser.parse_args()
    if args.command=="doctor" or args.command=="system":
        print(json.dumps(runtime_report(),indent=2))
    elif args.command=="devices":
        print(json.dumps(runtime_report()["cuda_devices"],indent=2))
    elif args.command=="jobs":
        _jobs(args)
    elif args.command=="distributed":
        print(json.dumps(DistributedManager().status().__dict__ if hasattr(DistributedManager().status(),"__dict__") else {
            "available":DistributedManager().status().available,
            "initialized":DistributedManager().status().initialized,
            "rank":DistributedManager().status().rank,
            "world_size":DistributedManager().status().world_size,
            "backend":DistributedManager().status().backend},indent=2))

if __name__=="__main__":
    main()
