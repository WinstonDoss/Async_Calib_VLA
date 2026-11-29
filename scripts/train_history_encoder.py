#!/usr/bin/env python3
"""Train one live-episode history encoder, or run the comparison sweep.

Examples:
  python scripts/train_history_encoder.py --config facts-state
  python scripts/train_history_encoder.py --sweep
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot_metaworld_delay.history_encoder import fact_configs
from lerobot_metaworld_delay.history_training import run_sweep, train_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=[config.name for config in fact_configs()])
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/delay_dataset"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/history_encoder"))
    args = parser.parse_args()
    if args.sweep == (args.config is not None):
        raise SystemExit("pass either --sweep or --config")
    cache = args.out / "features"
    if args.sweep:
        summary = run_sweep(args.dataset, args.out, cache)
        test = summary["test"]
        print(
            f"winner {summary['winner']['name']} test MAE {test['mae_steps']:.3f} steps "
            f"({test['mae_ms']:.1f} ms) accuracy {test['accuracy']:.3f}",
            flush=True,
        )
        return
    config = next(config for config in fact_configs() if config.name == args.config)
    report = train_config(config, args.dataset, args.out / config.name, cache)
    print(
        f"{config.name} dev MAE {report['mae_steps']:.3f} steps ({report['mae_ms']:.1f} ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
