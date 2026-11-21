# Fixed visual-lag SmolVLA/LIBERO smoke test

This project implements the September 13 smoke-test milestone: the released
`lerobot/smolvla_libero` policy is evaluated on one hard-reset LIBERO task with
clean observations and with a fixed 10-step visual delay. Images are delayed at
the scalar environment's raw-observation boundary; proprioception is current,
and the native LeRobot LIBERO and policy processors remain downstream.

## Result

`artifacts/latest-run.txt` names the latest completed evidence directory (ignored
by Git because it contains generated logs and videos). Its `comparison.json`
and `comparison.md` contain the measured rates, Wilson intervals, paired
absolute change, gate decisions, and discordant seeds. The comparison makes no
statistical-significance claim.

## Reproduce

The bootstrap script creates or validates the `idl-vla` Conda environment,
checks out LeRobot at the exact source commit, syncs the upstream frozen lock
with the `libero`, `smolvla`, and `test` extras, and installs this plugin:

```bash
scripts/bootstrap_environment.sh
```

Run the complete gated protocol:

```bash
scripts/run_smoke_test.sh
```

The runner creates a timestamped directory under `artifacts/runs/`, records
every exact command and exit code, verifies/downloads exact Hub revisions,
writes an isolated project-local LIBERO configuration, captures hardware and
package manifests, snapshots and hashes the exact project sources, runs unit
and live EGL tests, validates a live observation through the released model,
and evaluates clean first. Every scalar-environment reset records the seed it
actually received and the effective environment configuration; manifest
extraction rejects missing or mismatched audit records. A project-owned
evaluation entry point also records the fully resolved LeRobot environment,
evaluator, policy, checkpoint path, action-processing, and rename settings;
manifest extraction validates those observed values against the verified input
pins and protocol. If clean is below 10/20, the runner writes
`gate-status.json`, does not start the delayed condition, and exits 20.

After verified downloads, evaluation sets `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`, preventing an accidental moving-revision fallback.
The base model is fetched by exact commit and the project-local cache's offline
`main` ref is explicitly pinned to that snapshot because the released policy
metadata does not carry a base-model revision.
The project-local `NUMBA_CACHE_DIR` is required because robosuite enables Numba
caching at import time. `LIBERO_CONFIG_PATH` prevents changes to `~/.libero`.

## Pins

- LeRobot: `5aa74557f84c54d4b458f8b9643c5aa2982acfed`
- policy: `lerobot/smolvla_libero@31d453f7edd78c839a8bbc39744a292686daf0de`
- SmolVLM dependency: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct@7b375e1b73b11138ff12fe22c8f2822d8fe03467`
- LIBERO assets (dataset repo): `lerobot/libero-assets@0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`
- dataset provenance only, not downloaded or asserted as the training revision: `lerobot/libero@a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`
- Python 3.12.13, uv 0.11.26, PyTorch 2.11.0+cu128,
  torchvision 0.26.0+cu128, MuJoCo 3.8.1, robosuite 1.4.0,
  hf-libero 0.1.4

The checkpoint config says six state dimensions and three cameras, but its saved
normalizer is eight-dimensional and the released LIBERO path supplies two
cameras. `scripts/diagnose_live.py` records that metadata discrepancy, verifies
the actual `(1, 8)` state and two `(1, 3, 360, 360)` cameras, loads the unchanged
weights, and requires a `(1, 7)` action.

## Implementation map

- `visual_lag.py`: pixel-only delay, warm-up, timestamped bounded histories,
  reset isolation, and `info` diagnostics.
- `config.py`: project-owned LeRobot registration as `libero_fixed_lag`, scalar
  wrapping before vectorization, and pinned asset routing.
- `manifest.py` / `compare.py`: strict protocol and seed pairing, Wilson
  intervals, discordant seeds, gates, and JSON/Markdown output.
- `runtime_config.py` / `audited_lerobot_eval.py`: resolved evaluator/policy
  capture and strict run-level validation against verified inputs.
- `provenance.py` / `capture_source_provenance.py`: imported-module checks,
  exact source snapshots, and deterministic per-file/tree hashes.
- `tests/`: unit coverage plus an opt-in live EGL construction/reset/step test.

The LIBERO baseline uses frozen policy weights.

## Meta-World single-camera baseline

The isolated Meta-World validation is documented in
[`results/single_camera_metaworld/report.md`](results/single_camera_metaworld/report.md).
It compares the official two-placeholder configuration with genuine one-camera
SmolVLA inference over ten strictly paired `metaworld-push-v3` seeds. Bootstrap
and execution use `scripts/bootstrap_metaworld_environment.sh` and
`scripts/run_metaworld_baseline.sh`; they do not alter the LIBERO environment.

## Hidden camera-delay estimation

The [dataset and training guide](docs/delay-estimators.md) describes the learned matcher and position baseline. The [button-press pilot](results/delay_estimators_pilot/report.md), [faucet transfer test](results/faucet_transfer/report.md) and [fixed-offset and switching-delay experiment](results/faucet_switch/report.md) report the results with frozen SmolVLA.

Open [the faucet lesson](results/faucet_switch/index.html) locally for the interactive seed walkthrough. The page includes the camera frame and action commands that the controllers compared.
