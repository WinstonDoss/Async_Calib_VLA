# Meta-World synchronized task screening

[Open browser report and all rollout videos](index.html)

All 60 rollouts have MP4 recordings from the fixed external camera (not a robot-mounted camera). The gallery defaults to 0.25× playback for inspection; the source files retain the evaluator’s 80 fps encoding. Playback speed does not alter the experiment. Upstream videos include the initial frame and omit the final post-step/autoreset frame; success is determined from the recorded environment flags, not the last saved video frame.

## Comparison

| Task | Success | Mean return | Mean episode length | Notes |
|---|---:|---:|---:|---|
| push-v3 (existing) | 8/10 (80%) | 200.054 | 150.8 | Existing baseline, unchanged; lengths from videos |
| reach-v3 | 1/10 (10%) | 2219.601 | 457.4 | Below 90% screen; Target misses despite substantial reward |
| drawer-open-v3 | 7/10 (70%) | 352.384 | 216.8 | Below 90% screen; Three failures leave drawer shut |
| drawer-close-v3 | 10/10 (100%) | 17.476 | 79.0 | Meets 90% screen; Primary recommendation; 77–84 steps |
| button-press-topdown-v3 | 10/10 (100%) | 149.771 | 70.3 | Meets 90% screen; Complementary recommendation; 61–76 steps |
| door-open-v3 | 8/10 (80%) | 628.550 | 160.4 | Below 90% screen; Two partial-opening failures |
| window-open-v3 | 8/10 (80%) | 96.123 | 178.8 | Below 90% screen; Two missed-contact failures |

Intervals are shown in the chart. Ten seeds per task are an exploratory screen, not a reliability certification. Selecting the best of several tasks introduces selection optimism; confirm the chosen task on new seeds before interpreting delay effects. Returns are task-specific and are not used to rank tasks.

## Recommendation and limitations

Use drawer-close-v3 as the primary synchronized baseline: 10/10 successes, with lengths tightly clustered at 77–84 steps. Its visible drawer displacement and sliding contact make it a plausible candidate for studying camera–proprioception timing. This timing sensitivity is a task-structure hypothesis, not a measured delay result.

Use button-press-topdown-v3 as a complementary task: 10/10 successes in 61–76 steps, with a visually simple approach-and-press sequence. It provides a compact contact event distinct from the drawer’s sliding motion. Neither task was selected by reward: drawer-close has the lowest mean return in this screen but perfect observed success.

Both recommendations meet the requested ≥90% observed-success criterion. However, 10/10 has a Wilson 95% interval of approximately 72.2–100%; it does not establish a population success probability of ≥90%. This was exploratory selection over six tasks. Confirm on fresh held-out seeds before interpreting later delay effects.

Preserve the checkpoint’s existing 50-step action-chunk cadence in later comparisons. Every recommended-task rollout used exactly two model calls (at steps 0 and 50), so there are few opportunities to expose the controller to stale observations. This limits sensitivity and should be stated when designing the separate delay experiment. No delay injection, retraining, fine-tuning, or cadence change was performed here.

All 60 first-attempt episodes passed validation, with zero execution errors. All 251 model calls had exactly one real image and no placeholder images. Checkpoint/input hashes matched before and after, and the existing push-v3 results tree was byte-for-byte unchanged. Per-seed lengths, raw success flags, runtime warnings, and all 60 rollout videos are included.

## Failure observations

reach-v3: nine failures reach the 500-step horizon. Their final recorded hand-to-target distances range from about 0.102 to 0.393 m, versus about 0.049 m for the successful seed. Sampled video frames show an offset/stalled reach in seed 1000. The high accumulated reward is not reliable task completion.

drawer-open-v3: seeds 1003, 1005, and 1008 time out at 500 steps, each with final obj_to_target ≈0.190 m. Sampled frames of seed 1003 show the gripper moving away while the drawer remains shut. This suggests unsuccessful handle engagement; it is not an execution or camera-contract error.

door-open-v3: seeds 1000 and 1007 time out at 500 steps. Sampled frames show partial opening followed by the gripper remaining away from the handle; the environment never flags success. Do not interpret this task’s obj_to_target=0 field as success: the installed door environment hard-codes that diagnostic field to zero.

window-open-v3: seeds 1004 and 1009 time out at 500 steps, both with final obj_to_target=0.240 m. Sampled frames of seed 1004 show the arm moving right without opening the window, consistent with a missed handle/contact. These task-level observations are diagnostic hypotheses, not a proven causal attribution to the checkpoint or single-camera configuration.

The old push-v3 8/10 row is copied for context, not rerun. Its mean episode length is inferred from its saved video frame counts. Unlike that earlier paired camera experiment’s canonical-reset checks, this single-condition task screen records initial hashes and counts every first attempt, without reset-hash retry or outcome filtering. Cross-task comparison is descriptive, not a paired causal test.

## Protocol

Six candidates were fixed before observing outcomes: reach, drawer-open, drawer-close, button-press-topdown, door-open, and window-open. Each uses seeds 1000–1009, one independent process per seed, batch size one, synchronous environments, CUDA, `empty_cameras=0`, and the unchanged frozen checkpoint and preprocessing. No temporal delay was introduced. First attempts count; no failed rollout is retried or excluded.

The camera is the fixed external `corner2` view. Every model call is audited for one real `[1,3,512,512]` image with a true mask, no placeholders, state `[1,4] → [1,32]`, language tokens without task ID, and CUDA parameters/inputs. Actual lengths come from a transparent environment step hook, with matching video frame counts. Raw step success/reward signals are cross-checked against upstream output. Initial image/state hashes are recorded for every seed; this single-condition screen does not retry based on canonical image hashes.

Checkpoint: `cd6778d2cfa724c1bf5fc637490548e54d81dc4c`; LeRobot: `5aa74557f84c54d4b458f8b9643c5aa2982acfed`; VLM: `7b375e1b73b11138ff12fe22c8f2822d8fe03467`. Meta-World 3.0.0; Python 3.12.13; torch 2.11.0+cu128. Exact dependencies and input pins are in `evidence/`.

Candidate support is established from the pinned evaluator task map and the associated MT50 metadata prompts. The [official checkpoint card](https://huggingface.co/lerobot/smolvla_metaworld) identifies MT50 as its training dataset. The checkpoint does not record the training dataset revision; current metadata is provenance only.

## Per-seed results

### reach-v3

| Seed | Success | Return | Steps | Video |
|---:|:---:|---:|---:|---|
| 1000 | Failure | 2663.941 | 500 | [Watch](videos/reach-v3-1000.mp4) |
| 1001 | Failure | 498.833 | 500 | [Watch](videos/reach-v3-1001.mp4) |
| 1002 | Success | 493.493 | 74 | [Watch](videos/reach-v3-1002.mp4) |
| 1003 | Failure | 3037.421 | 500 | [Watch](videos/reach-v3-1003.mp4) |
| 1004 | Failure | 2915.407 | 500 | [Watch](videos/reach-v3-1004.mp4) |
| 1005 | Failure | 3019.053 | 500 | [Watch](videos/reach-v3-1005.mp4) |
| 1006 | Failure | 1901.533 | 500 | [Watch](videos/reach-v3-1006.mp4) |
| 1007 | Failure | 2370.831 | 500 | [Watch](videos/reach-v3-1007.mp4) |
| 1008 | Failure | 1469.962 | 500 | [Watch](videos/reach-v3-1008.mp4) |
| 1009 | Failure | 3825.532 | 500 | [Watch](videos/reach-v3-1009.mp4) |

Warnings: checkpoint declares 6D state, but live and saved-normalizer state is 4D; upstream uses a default job name and emits a `torch_dtype` deprecation notice. These are recorded, not suppressed; full per-episode logs are in `evidence/episodes/`. Runtime execution errors: 0.

### drawer-open-v3

| Seed | Success | Return | Steps | Video |
|---:|:---:|---:|---:|---|
| 1000 | Success | 263.909 | 93 | [Watch](videos/drawer-open-v3-1000.mp4) |
| 1001 | Success | 223.863 | 99 | [Watch](videos/drawer-open-v3-1001.mp4) |
| 1002 | Success | 324.503 | 95 | [Watch](videos/drawer-open-v3-1002.mp4) |
| 1003 | Failure | 483.081 | 500 | [Watch](videos/drawer-open-v3-1003.mp4) |
| 1004 | Success | 244.786 | 94 | [Watch](videos/drawer-open-v3-1004.mp4) |
| 1005 | Failure | 484.620 | 500 | [Watch](videos/drawer-open-v3-1005.mp4) |
| 1006 | Success | 370.846 | 95 | [Watch](videos/drawer-open-v3-1006.mp4) |
| 1007 | Success | 357.141 | 95 | [Watch](videos/drawer-open-v3-1007.mp4) |
| 1008 | Failure | 473.600 | 500 | [Watch](videos/drawer-open-v3-1008.mp4) |
| 1009 | Success | 297.486 | 97 | [Watch](videos/drawer-open-v3-1009.mp4) |

Warnings: checkpoint declares 6D state, but live and saved-normalizer state is 4D; upstream uses a default job name and emits a `torch_dtype` deprecation notice. These are recorded, not suppressed; full per-episode logs are in `evidence/episodes/`. Runtime execution errors: 0.

### drawer-close-v3

| Seed | Success | Return | Steps | Video |
|---:|:---:|---:|---:|---|
| 1000 | Success | 14.038 | 79 | [Watch](videos/drawer-close-v3-1000.mp4) |
| 1001 | Success | 23.734 | 78 | [Watch](videos/drawer-close-v3-1001.mp4) |
| 1002 | Success | 11.548 | 78 | [Watch](videos/drawer-close-v3-1002.mp4) |
| 1003 | Success | 11.651 | 79 | [Watch](videos/drawer-close-v3-1003.mp4) |
| 1004 | Success | 11.663 | 84 | [Watch](videos/drawer-close-v3-1004.mp4) |
| 1005 | Success | 11.625 | 78 | [Watch](videos/drawer-close-v3-1005.mp4) |
| 1006 | Success | 13.138 | 80 | [Watch](videos/drawer-close-v3-1006.mp4) |
| 1007 | Success | 19.332 | 78 | [Watch](videos/drawer-close-v3-1007.mp4) |
| 1008 | Success | 45.723 | 77 | [Watch](videos/drawer-close-v3-1008.mp4) |
| 1009 | Success | 12.304 | 79 | [Watch](videos/drawer-close-v3-1009.mp4) |

Warnings: checkpoint declares 6D state, but live and saved-normalizer state is 4D; upstream uses a default job name and emits a `torch_dtype` deprecation notice. These are recorded, not suppressed; full per-episode logs are in `evidence/episodes/`. Runtime execution errors: 0.

### button-press-topdown-v3

| Seed | Success | Return | Steps | Video |
|---:|:---:|---:|---:|---|
| 1000 | Success | 151.414 | 73 | [Watch](videos/button-press-topdown-v3-1000.mp4) |
| 1001 | Success | 124.851 | 61 | [Watch](videos/button-press-topdown-v3-1001.mp4) |
| 1002 | Success | 129.953 | 65 | [Watch](videos/button-press-topdown-v3-1002.mp4) |
| 1003 | Success | 154.418 | 71 | [Watch](videos/button-press-topdown-v3-1003.mp4) |
| 1004 | Success | 146.594 | 70 | [Watch](videos/button-press-topdown-v3-1004.mp4) |
| 1005 | Success | 134.869 | 69 | [Watch](videos/button-press-topdown-v3-1005.mp4) |
| 1006 | Success | 158.994 | 75 | [Watch](videos/button-press-topdown-v3-1006.mp4) |
| 1007 | Success | 147.098 | 69 | [Watch](videos/button-press-topdown-v3-1007.mp4) |
| 1008 | Success | 178.392 | 76 | [Watch](videos/button-press-topdown-v3-1008.mp4) |
| 1009 | Success | 171.122 | 74 | [Watch](videos/button-press-topdown-v3-1009.mp4) |

Warnings: checkpoint declares 6D state, but live and saved-normalizer state is 4D; upstream uses a default job name and emits a `torch_dtype` deprecation notice. These are recorded, not suppressed; full per-episode logs are in `evidence/episodes/`. Runtime execution errors: 0.

### door-open-v3

| Seed | Success | Return | Steps | Video |
|---:|:---:|---:|---:|---|
| 1000 | Failure | 2592.742 | 500 | [Watch](videos/door-open-v3-1000.mp4) |
| 1001 | Success | 287.181 | 78 | [Watch](videos/door-open-v3-1001.mp4) |
| 1002 | Success | 264.397 | 72 | [Watch](videos/door-open-v3-1002.mp4) |
| 1003 | Success | 269.266 | 80 | [Watch](videos/door-open-v3-1003.mp4) |
| 1004 | Success | 258.960 | 73 | [Watch](videos/door-open-v3-1004.mp4) |
| 1005 | Success | 267.528 | 78 | [Watch](videos/door-open-v3-1005.mp4) |
| 1006 | Success | 255.987 | 71 | [Watch](videos/door-open-v3-1006.mp4) |
| 1007 | Failure | 1571.467 | 500 | [Watch](videos/door-open-v3-1007.mp4) |
| 1008 | Success | 261.043 | 79 | [Watch](videos/door-open-v3-1008.mp4) |
| 1009 | Success | 256.930 | 73 | [Watch](videos/door-open-v3-1009.mp4) |

Warnings: checkpoint declares 6D state, but live and saved-normalizer state is 4D; upstream uses a default job name and emits a `torch_dtype` deprecation notice. These are recorded, not suppressed; full per-episode logs are in `evidence/episodes/`. Runtime execution errors: 0.

### window-open-v3

| Seed | Success | Return | Steps | Video |
|---:|:---:|---:|---:|---|
| 1000 | Success | 113.138 | 91 | [Watch](videos/window-open-v3-1000.mp4) |
| 1001 | Success | 59.666 | 85 | [Watch](videos/window-open-v3-1001.mp4) |
| 1002 | Success | 74.023 | 91 | [Watch](videos/window-open-v3-1002.mp4) |
| 1003 | Success | 78.354 | 107 | [Watch](videos/window-open-v3-1003.mp4) |
| 1004 | Failure | 129.142 | 500 | [Watch](videos/window-open-v3-1004.mp4) |
| 1005 | Success | 99.093 | 111 | [Watch](videos/window-open-v3-1005.mp4) |
| 1006 | Success | 76.650 | 89 | [Watch](videos/window-open-v3-1006.mp4) |
| 1007 | Success | 89.578 | 94 | [Watch](videos/window-open-v3-1007.mp4) |
| 1008 | Success | 100.003 | 120 | [Watch](videos/window-open-v3-1008.mp4) |
| 1009 | Failure | 141.587 | 500 | [Watch](videos/window-open-v3-1009.mp4) |

Warnings: checkpoint declares 6D state, but live and saved-normalizer state is 4D; upstream uses a default job name and emits a `torch_dtype` deprecation notice. These are recorded, not suppressed; full per-episode logs are in `evidence/episodes/`. Runtime execution errors: 0.

## Reproduction

From the validated worktree:

```bash
PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python scripts/screen_metaworld_tasks.py --run-id YOUR_NEW_RUN_ID
```

The runner verifies input hashes before and after evaluation, saves literal subprocess commands/environment, and checks that the existing push report/evidence files are byte-for-byte unchanged. Full raw logs live under `artifacts/metaworld/task-screening/20261003Ttask-screen01/`.
