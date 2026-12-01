#!/usr/bin/env python3
"""Train one live-episode history encoder, or run the comparison sweep.

Examples:
  python scripts/train_history_encoder.py --config facts-state
  python scripts/train_history_encoder.py --config age-estimator --seed 1729
  python scripts/train_history_encoder.py --config age-estimator --steps 3
  python scripts/train_history_encoder.py --sweep
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot_metaworld_delay.delay_stack import named_stacks
from lerobot_metaworld_delay.history_encoder import fact_configs
from lerobot_metaworld_delay.history_training import evaluate_split, run_sweep, train_config


def main() -> None:
    stacks = named_stacks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=[config.name for config in fact_configs()] + list(stacks))
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval", choices=("dev", "test"), default=None)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/delay_dataset"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/history_encoder"))
    args = parser.parse_args()
    if args.sweep == (args.config is not None):
        raise SystemExit("pass either --sweep or --config")
    cache = args.out / "features"
    if args.sweep:
        if args.steps is not None:
            raise SystemExit("--steps does not apply to --sweep")
        summary = run_sweep(args.dataset, args.out, cache)
        test = summary["test"]
        print(
            f"winner {summary['winner']['name']} test MAE {test['mae_steps']:.3f} steps "
            f"({test['mae_ms']:.1f} ms) accuracy {test['accuracy']:.3f}",
            flush=True,
        )
        return
    if args.config in stacks:
        config = stacks[args.config]
        if args.eval is not None:
            root = args.out / config.name
            seeds = sorted(path for path in root.iterdir() if (path / "metrics.json").exists())
            if not seeds:
                raise SystemExit(f"no finished seeds in {root}")
            for run in seeds:
                report = evaluate_split(run, args.dataset, cache, args.eval)
                print(
                    f"{config.name} seed {run.name} {args.eval} MAE {report['mae_steps']:.3f} steps "
                    f"({report['mae_ms']:.1f} ms)",
                    flush=True,
                )
            return
        leaf = "smoke" if args.steps is not None else str(args.seed)
        report = train_config(
            config, args.dataset, args.out / config.name / leaf, cache,
            seed=args.seed, max_steps=args.steps,
        )
        if args.steps is not None:
            return
        print(
            f"{config.name} seed {args.seed} dev MAE {report['mae_steps']:.3f} steps "
            f"({report['mae_ms']:.1f} ms)",
            flush=True,
        )
        return
    if args.steps is not None:
        raise SystemExit("--steps is for a stack config")
    config = next(config for config in fact_configs() if config.name == args.config)
    report = train_config(config, args.dataset, args.out / config.name, cache)
    print(
        f"{config.name} dev MAE {report['mae_steps']:.3f} steps ({report['mae_ms']:.1f} ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
