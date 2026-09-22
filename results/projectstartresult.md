Resume command unavailable: session ID not exposed.

# Project Start Smoke-Test Result

Date: 2026-09-19 (America/New_York)

## Outcome

The September 13 smoke-test milestone is complete.

- Clean: **18/20 (90.0%)**, Wilson 95% CI **69.9%–97.2%**.
- Fixed 10-step visual lag: **12/20 (60.0%)**, Wilson 95% CI **38.7%–78.1%**.
- Absolute change: **−30.0 percentage points**.
- Clean gate (at least 10/20): **passed**.
- Planned degradation threshold (at least 10 percentage points): **passed**.
- Interpretation: this run supports the planned visual-lag degradation hypothesis. No statistical-significance claim is made.

The paired discordances were:

- Clean-only successes: seeds `1000`, `1004`, `1007`, `1010`, `1014`, `1018`, `1019`.
- Lagged-only success: seed `1012`.
- Both succeeded: 11 seeds.
- Both failed: 1 seed.

## Protocol actually run

- Suite/task: `libero_spatial`, task 0, “pick up the black bowl between the plate and the ramekin and place it on the plate”.
- Seeds: `1000`–`1019`, in the same order in both conditions. These are the
  seeds each scalar environment actually received at reset, not a reconstructed
  range; all 40 reset records passed manifest validation.
- Episodes: 20 per condition; synchronous vector batch size 1.
- Hard reset: true; initial states: true.
- Relative control at 20 Hz; native 280-step horizon.
- Clean delay: 0 steps. Delayed condition: 10 steps = 0.5 seconds.
- Released checkpoint default retained: `n_action_steps=50`, `chunk_size=50`, AMP disabled.
- Checkpoint weights were not modified or substituted.

## Fixed-lag implementation

The project registers a project-owned LeRobot environment type named `libero_fixed_lag`; the pinned upstream checkout is unchanged. Each scalar `LiberoEnv` is wrapped after `_format_raw_obs` produces raw LeRobot observations and before `preprocess_observation`, `LiberoProcessorStep`, and the policy processors.

The wrapper:

- delays both `pixels.image` and `pixels.image2`;
- keeps the complete current `robot_state` for proprioception;
- retains unchanged observation keys and declared observation space;
- deep-copies bounded, timestamped image/state/action histories;
- clears all histories on reset;
- uses `min(t, d)` warm-up, repeating the reset image without no-op simulator steps;
- exposes requested/effective lag and image/proprio indices only in `info`, never in the policy observation.
- fails immediately if the required current `robot_state` is absent and, when
  evidence capture is enabled, records the received reset seed and effective
  simulator configuration in JSONL.

The live EGL test constructed the real task, performed a hard reset and step, verified both delayed cameras, current proprioception, unchanged observation keys, and `info`-only supervision.

## Model/input diagnostic

The released checkpoint has stale config metadata declaring six state dimensions and three cameras. The actual saved normalizer has eight state values. A live observation passed through the native LIBERO processor, the released policy preprocessor, the unchanged released model, and the action postprocessor with:

- live state: `(1, 8)`;
- live cameras: `observation.images.image` and `observation.images.image2`, each `(1, 3, 360, 360)`;
- normalizer state shape: `(8,)`;
- policy action: `(1, 7)` on CUDA;
- weights modified: false.

## Reproducibility pins

- LeRobot: `5aa74557f84c54d4b458f8b9643c5aa2982acfed`.
- Policy: `lerobot/smolvla_libero@31d453f7edd78c839a8bbc39744a292686daf0de`.
- SmolVLM dependency resolved and cached offline: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct@7b375e1b73b11138ff12fe22c8f2822d8fe03467`. Because the released policy metadata omits its base-model revision, the project-local cache's offline `main` ref was explicitly pinned to this verified snapshot; reproduction does not depend on the remote repository's current `main`.
- Assets (Hub dataset repository): `lerobot/libero-assets@0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`.
- Dataset provenance only: `lerobot/libero@a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`. The dataset was not downloaded, and this revision is not claimed as the checkpoint's training revision; `train_config.json` records a null dataset revision.
- Conda environment: `idl-vla`; Python 3.12.13; uv 0.11.26.
- Locked stack includes `hf-libero==0.1.4`, MuJoCo 3.8.1, robosuite 1.4.0, PyTorch 2.11.0+cu128, and torchvision 0.26.0+cu128.
- Hardware: NVIDIA GeForce RTX 3090 Ti (24564 MiB, compute capability 8.6), NVIDIA driver 580.178.04, PyTorch CUDA runtime 12.8.

After verified downloads, both evaluations ran with offline Hugging Face/Transformers mode. LIBERO configuration and Numba, Matplotlib, Torch, and Hugging Face caches were project-local; the global `~/.libero` configuration was not changed.

## Evidence

Completed run directory:

`/home/dtc/Academics/Fall_2026/IDL_code/Project/artifacts/runs/20260919T210042Z`

Key files:

- `comparison.json` and `comparison.md`: final rates, Wilson intervals, paired discordances, and gates.
- `clean-reset-audit.jsonl` and `lagged-reset-audit.jsonl`: 20 runtime-captured reset seeds and effective environment configurations per condition.
- `clean-resolved-config.json` and `lagged-resolved-config.json`: the fully
  resolved LeRobot environment, evaluator, and policy configurations captured
  immediately before each evaluation. Manifest extraction validated the exact
  runtime classes, checkpoint snapshot path/revision, batch/sync mode,
  `n_action_steps=50`, `chunk_size=50`, CUDA/AMP settings, rename map, seed,
  output directory, and non-delay settings against the verified inputs and
  protocol.
- `clean-manifest.json` and `lagged-manifest.json`: validated per-episode audit records paired with raw Boolean outcomes.
- `clean/eval_info.json` and `lagged/eval_info.json`: native LeRobot results.
- `tensor-diagnostic.json`: actual state/camera/normalizer/model compatibility.
- `commands.sh` and `exit-codes.tsv`: exact commands and exit codes.
- `logs/`: unit, live EGL, model diagnostic, clean, delayed, and comparison logs.
- `clean/videos/` and `lagged/videos/`: LeRobot's default first 10 episode videos per condition.
- `environment/`: Conda list, explicit Conda specification, pip freeze, GPU/driver report, runtime JSON, relevant environment variables, OS, and LeRobot Git status/revision.
- `inputs.json`: requested/resolved Hub revisions and the explicit dataset non-download/non-claim flags.
- `source-provenance.json` and `source-snapshot/`: imported module paths,
  editable-install origins, clean pinned LeRobot commit, a complete project
  source snapshot, per-file hashes, and source-tree SHA-256
  `70266e5e9933717551ecb092674d436358edfcf498ad74f079f5489ef8ec7560`.

All 12 recorded pipeline stages exited 0. A final read-only evidence audit
independently checked exact revisions, the pinned offline base-model ref, all
runtime reset records, both resolved run configurations, manifests, comparison
values, diagnostic fields, current and archived source hashes, test summaries,
and video counts.

## Verification and reproduction

- Final non-live suite: 26 passed, 1 deselected, 7 parameterized subtests passed.
- Live EGL suite: 1 passed.
- Shell syntax and Python compilation checks passed.
- Upstream LeRobot checkout is clean at the pinned detached commit.
- Active imports resolve to the pinned project checkout and this workspace,
  matching their editable-install metadata and the archived source hashes.

From `/home/dtc/Academics/Fall_2026/IDL_code/Project`:

```bash
scripts/bootstrap_environment.sh
scripts/run_smoke_test.sh
```

The runner enforces the clean gate and creates a new timestamped evidence directory.

## Scope confirmation

No fine-tuning, offset estimator, correction model, alternate task, delay sweep, baseline suite, or later milestone was performed. No Git commits were created, as requested.
