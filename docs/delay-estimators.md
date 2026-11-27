# Hidden camera-delay estimation

Complete the [README setup](../README.md#reproduce-the-experiments), then run from the repository root with the `idl-vla-metaworld` environment active. The four stages use the pinned Meta-World runtime and write to `artifacts/estimators/v1`. The README populates the default offline Hugging Face cache under `.worktrees/metaworld-single-camera`. Use `--runtime-root` to point at another copy of that cache and `--out` for an independent run.

```bash
export PYTHONPATH="$PWD/src"
python scripts/delay_estimators.py collect
python scripts/delay_estimators.py train
python scripts/delay_estimators.py evaluate
python scripts/delay_estimators.py pilot
```

Collection resumes from the checksummed manifest. `collect --limit 1` verifies the first shard and projects storage before the full collection. Each episode contains the policy's synchronized observation stream resized to 128×128 RGB, the four observed state values and the four actions passed to the simulator. The reset observation precedes action zero. The terminal observation is retained. The loader splits by seed and constructs stale inputs on read.

Training uses only simulator states and labels from training trajectories. The position baseline predicts standardized XYZ and picks the closest recorded XYZ. The matcher gives 35 candidate delays scores from the received image, past state, observed motion and previously executed action. Its auxiliary head predicts XYZ. The single-frame ResNet-18 and SmolVLA are frozen. A simulator capture index is used only to synthesize the received image and compute a target.

Each training epoch draws 8,192 windows with uniform episode, step and requested delay sampling. Validation MAE after startup determines the saved checkpoint, and validation NLL determines the matcher's scalar temperature. The two heads have independent checkpoints. Test queries occur at the same 16-step cadence used for control. Outputs include epoch histories, offline metrics, per-query pilot records and a Markdown report.

The pilot uses the same estimate for historical-state retrieval and action shifting. It checks that every selected chunk segment equals its native 16-action slice. A seed controls the simulator and policy noise for each condition. Reuse a completed pilot only with the same checkpoints. To repeat training as a new experiment, choose a fresh output directory with a copy of the dataset manifest and shards.

## Replaying the faucet experiments

The [trained heads](../checkpoints/delay-estimators/) and [dataset manifest](../results/delay_estimators_pilot/dataset.json) are sufficient to load the two estimators. The faucet evaluators also require the pinned Meta-World environment, cached SmolVLA and ResNet-18 weights, and an EGL-capable GPU. Run the following from the repository root in the environment prepared by the README. The per-episode records are generated locally.

```bash
export PYTHONPATH="$PWD/src"
mkdir -p artifacts/estimators/v1
cp checkpoints/delay-estimators/*.pt results/delay_estimators_pilot/dataset.json artifacts/estimators/v1/
for worker in 0 1 2; do python scripts/faucet_transfer.py --worker "$worker"; done
python scripts/summarize_faucet_transfer.py
python scripts/faucet_switch.py prepare
for worker in 0 1 2; do python scripts/faucet_switch.py validate --worker "$worker"; done
python scripts/faucet_switch.py select
for worker in 0 1 2; do python scripts/faucet_switch.py test --worker "$worker"; done
for worker in 0 1 2; do python scripts/check_faucet_switch_oracle.py "$worker"; done
python scripts/summarize_faucet_switch.py
```
