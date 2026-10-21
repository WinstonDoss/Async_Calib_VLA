# Drawer-close synchronized action-cadence screen

[Browser report and all 30 videos](index.html)

| Execution k | Success | Mean return | Mean steps | Mean queries | Mean inference s/episode |
|---|---|---|---|---|---|
| 50 | 10/10 (100%) | 17.475 | 79.0 | 2.0 | 0.831 |
| 20 | 10/10 (100%) | 18.399 | 81.1 | 4.6 | 1.320 |
| 10 | 10/10 (100%) | 21.995 | 83.5 | 8.8 | 2.119 |

## Recommendation and evidence

Use k=10: it is the smallest tested execution horizon with at least 9/10 successes and ten valid episodes.

Initial camera/state hashes matched across all three cadences for 9/10 seeds. Mismatched seeds: 1000. They remain in the success denominators; their paired cadence comparisons are invalid and are listed in the evidence.

All 30 episodes passed camera and cadence validation. Every one of 154 model calls used exactly one real image and no placeholder images. All generated chunks had shape [1,50,4]; only their first k actions were executed.

The environment captures and preprocesses observations each step. SmolVLA uses the current synchronized image/state only when its action queue is empty; intervening select_action calls consume queued actions. Query count is ceil(actual episode length/k), so use measured lengths rather than assuming an 80-step episode.

This is an initial screen on the same seeds used to select drawer-close. Cadence affects the controller and the number of diffusion-noise draws; success changes cannot be attributed to temporal delay. Validate the chosen cadence on fresh seeds before studying delay. Ten successes in ten trials has a Wilson 95% interval of about 72.2–100%.

## Frozen policy and execution settings

Checkpoint: `lerobot/smolvla_metaworld@cd6778d2cfa724c1bf5fc637490548e54d81dc4c`.

Native policy overrides: `--policy.chunk_size=50 --policy.n_action_steps=k`. The queue slices the first k actions before insertion; there is no manual queue clearing, action blending, RTC, or architecture change. The denoising integration count remains `num_steps=10`, independent of execution k.

Each cadence uses seeds 1000–1009, one independent CUDA process per seed, synchronous environments, batch size one, horizon 500, the fixed external corner2 camera, and `empty_cameras=0`. The checkpoint, preprocessing, action postprocessing, and four-dimensional live state are unchanged. No temporal delay was introduced.

Every generated chunk is audited at its actual environment step. Selected-action hashes match the generated prefix in order, and queue lengths match native depletion/replenishment. Camera inputs are [1,3,512,512] with a true mask; state is normalized as [1,4] and padded to [1,32]. Frozen files and existing result trees were checked before and after; exact pins, source snapshots, commands, and environments are in evidence/.

Known warnings: checkpoint metadata declares 6D state although live/normalizer state is 4D; upstream assigns a default job name and emits a torch_dtype deprecation notice. Full logs retain all notices. Execution and audit errors: zero.

## Timing

Inference timing is CUDA-synchronized around native action generation, excluding weight loading, action pops, and extra evidence hashing. Cold and steady-state means are separated below. Controller wall time spans the first action selection through the last environment step, including audit/preprocessing/simulation overhead between them; it excludes model loading. These rollouts run synchronously without real-time pacing.

| k | Cold inference ms | Steady inference ms | Mean controller wall s |
|---|---|---|---|
| 50 | 631.7 | 199.5 | 1.509 |
| 20 | 622.9 | 193.7 | 1.967 |
| 10 | 625.5 | 191.5 | 2.807 |

## Per-seed results

### k=50

| Seed | Success | Return | Steps | Queries | Query steps | Video |
|---|---|---|---|---|---|---|
| 1000 | Success | 14.036 | 79 | 2 | 0, 50 | [Watch](videos/k50-1000.mp4) |
| 1001 | Success | 23.734 | 78 | 2 | 0, 50 | [Watch](videos/k50-1001.mp4) |
| 1002 | Success | 11.548 | 78 | 2 | 0, 50 | [Watch](videos/k50-1002.mp4) |
| 1003 | Success | 11.651 | 79 | 2 | 0, 50 | [Watch](videos/k50-1003.mp4) |
| 1004 | Success | 11.663 | 84 | 2 | 0, 50 | [Watch](videos/k50-1004.mp4) |
| 1005 | Success | 11.625 | 78 | 2 | 0, 50 | [Watch](videos/k50-1005.mp4) |
| 1006 | Success | 13.138 | 80 | 2 | 0, 50 | [Watch](videos/k50-1006.mp4) |
| 1007 | Success | 19.332 | 78 | 2 | 0, 50 | [Watch](videos/k50-1007.mp4) |
| 1008 | Success | 45.723 | 77 | 2 | 0, 50 | [Watch](videos/k50-1008.mp4) |
| 1009 | Success | 12.304 | 79 | 2 | 0, 50 | [Watch](videos/k50-1009.mp4) |

### k=20

| Seed | Success | Return | Steps | Queries | Query steps | Video |
|---|---|---|---|---|---|---|
| 1000 | Success | 23.610 | 83 | 5 | 0, 20, 40, 60, 80 | [Watch](videos/k20-1000.mp4) |
| 1001 | Success | 24.247 | 76 | 4 | 0, 20, 40, 60 | [Watch](videos/k20-1001.mp4) |
| 1002 | Success | 11.553 | 80 | 4 | 0, 20, 40, 60 | [Watch](videos/k20-1002.mp4) |
| 1003 | Success | 11.653 | 80 | 4 | 0, 20, 40, 60 | [Watch](videos/k20-1003.mp4) |
| 1004 | Success | 11.761 | 81 | 5 | 0, 20, 40, 60, 80 | [Watch](videos/k20-1004.mp4) |
| 1005 | Success | 11.624 | 84 | 5 | 0, 20, 40, 60, 80 | [Watch](videos/k20-1005.mp4) |
| 1006 | Success | 16.633 | 83 | 5 | 0, 20, 40, 60, 80 | [Watch](videos/k20-1006.mp4) |
| 1007 | Success | 22.785 | 82 | 5 | 0, 20, 40, 60, 80 | [Watch](videos/k20-1007.mp4) |
| 1008 | Success | 37.684 | 79 | 4 | 0, 20, 40, 60 | [Watch](videos/k20-1008.mp4) |
| 1009 | Success | 12.437 | 83 | 5 | 0, 20, 40, 60, 80 | [Watch](videos/k20-1009.mp4) |

### k=10

| Seed | Success | Return | Steps | Queries | Query steps | Video |
|---|---|---|---|---|---|---|
| 1000 | Success | 21.429 | 83 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1000.mp4) |
| 1001 | Success | 40.727 | 79 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/k10-1001.mp4) |
| 1002 | Success | 11.569 | 85 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1002.mp4) |
| 1003 | Success | 11.655 | 82 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1003.mp4) |
| 1004 | Success | 11.691 | 85 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1004.mp4) |
| 1005 | Success | 11.626 | 83 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1005.mp4) |
| 1006 | Success | 13.801 | 89 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1006.mp4) |
| 1007 | Success | 27.547 | 86 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1007.mp4) |
| 1008 | Success | 56.883 | 78 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/k10-1008.mp4) |
| 1009 | Success | 13.019 | 85 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/k10-1009.mp4) |

## Videos and reproduction

All 30 source MP4s use the same fixed external camera, encoded at 80 fps. The browser defaults to 0.25× inspection playback. Upstream recordings include the initial frame and omit the terminal post-step/autoreset frame; success comes from raw environment flags. All frames decode, and each frame count matches the actual executed step count.

From the validated worktree, using its existing evaluation environment:

```bash
PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python scripts/screen_metaworld_cadence.py --run-id YOUR_NEW_RUN_ID
```

Build the report with the existing reporting environment (the evaluation environment is not modified):

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/metaworld-cadence-mpl /home/dtc/miniconda3/envs/idl-vla/bin/python scripts/publish_metaworld_cadence.py --run artifacts/metaworld/cadence-screening/YOUR_NEW_RUN_ID --output results/YOUR_NEW_REPORT
```

Raw run: `artifacts/metaworld/cadence-screening/20261004Tcadence01`. Existing push and task-screening results are unchanged. No outcome-based retry or filtering was used.
