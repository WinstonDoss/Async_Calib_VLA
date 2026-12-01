# Age estimator checkpoints

Seed 1731 is the checkpoint used in the report. Seeds 1729 and 1730 are the other two training runs. Each file contains the weights, the config, and the state statistics, and loads on any NVIDIA GPU.

```bash
export PYTHONPATH="$PWD/src"
python scripts/eval_delay_control.py --grid \
  --checkpoint checkpoints/age-estimator/1731.pt \
  --control-out artifacts/delay_control/age-estimator \
  --cadence 16
```

The result is [results/age_estimator/report.md](../../results/age_estimator/report.md).
