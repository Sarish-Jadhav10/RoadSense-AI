"""Minimal CLI entrypoint for RoadSense AI."""

from __future__ import annotations

import argparse
import json

from roadsense.config import load_config
from roadsense.reproducibility import set_seed
from roadsense.runtime import get_runtime_info


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(prog="roadsense", description="RoadSense AI CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    info_parser = subparsers.add_parser("info", help="Print resolved config and runtime info")
    info_parser.add_argument(
        "--env",
        choices=("local", "colab"),
        default=None,
        help="Override environment profile (defaults to auto-detection)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the RoadSense CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        cfg = load_config(env=args.env)
        set_seed(
            seed=cfg["project"]["seed"],
            deterministic=cfg["project"].get("deterministic", True),
        )
        payload = {
            "project": cfg["project"],
            "environment": cfg["environment"],
            "paths": cfg["paths"],
            "hardware": cfg["hardware"],
            "runtime": get_runtime_info(cfg["hardware"]["device"]),
        }
        print(json.dumps(payload, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
