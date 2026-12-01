# Adopted stack checkpoints

These are the three trained seeds of the age estimator. Seed 1731 is the one used in the report. Each file contains the weights, the config, and the state statistics, and loads on any NVIDIA GPU.

```bash
export PYTHONPATH="$PWD/src"
python scripts/eval_delay_control.py --grid \
  --checkpoint checkpoints/adopted/1731.pt \
  --control-out artifacts/delay_control/adopted \
  --cadence 16
```

The result is [results/adopted_stack/report.md](../../results/adopted_stack/report.md).
