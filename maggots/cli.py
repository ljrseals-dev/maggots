"""Command-line diagnostics."""

from __future__ import annotations

import argparse
import json

from .resources import runtime_report


def main() -> None:
    parser = argparse.ArgumentParser(prog="maggots", description="PyTorch orchestration utilities")
    parser.add_argument("command", choices=["doctor"], help="operation to run")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(runtime_report(), indent=2))


if __name__ == "__main__":
    main()
