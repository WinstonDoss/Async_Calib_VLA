#!/usr/bin/env python3
"""Extract ordered successes from one LeRobot eval_info.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot_env_fixed_lag.manifest import extract_run_manifest
from lerobot_env_fixed_lag.protocol import smoke_protocol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-info", type=Path, required=True)
    parser.add_argument("--reset-audit", type=Path, required=True)
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--condition", choices=("clean", "lagged"), required=True)
    parser.add_argument("--visual-lag-steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = smoke_protocol(args.visual_lag_steps)
    reset_audit = [
        json.loads(line)
        for line in args.reset_audit.read_text().splitlines()
        if line.strip()
    ]
    result = extract_run_manifest(
        json.loads(args.eval_info.read_text()),
        condition=args.condition,
        protocol=protocol,
        reset_audit=reset_audit,
        resolved_config=json.loads(args.resolved_config.read_text()),
        verified_inputs=json.loads(args.inputs.read_text()),
        output_dir=str(args.eval_info.parent.resolve()),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["source_summary"], indent=2))


if __name__ == "__main__":
    main()
