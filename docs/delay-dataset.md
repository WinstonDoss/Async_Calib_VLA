# Delay-estimator dataset

At each simulator step, estimate the age of the camera image that was just delivered. The estimator may use that image, the arm positions up to now, and the actions already sent. The label is the age of that image in simulator steps. The delay schedule is the label. The arm position at that step is current and has no age label. Estimator architecture comes later.

The age in this dataset is the delay a real camera pipeline produces: about 50–200 ms already on the frame when it arrives, plus the wait until the next frame, and rarely one skipped frame. The maximum is 300 ms. A broken or remote feed is outside this dataset.

One simulator step is 12.5 ms (MuJoCo timestep 0.0025 s, `frame_skip` 5). Frozen SmolVLA (`lerobot/smolvla_metaworld` at `cd6778d2cfa724c1bf5fc637490548e54d81dc4c`) was trained with a new image every step. The slower camera below is an extra mismatch. This dataset is for the age estimator.

The full collection is not started by this document. Task names are filled from the screen below.

## Image delay

The maximum image age is 300 ms, which is 24 simulator steps. No stored label is larger than that. The five baselines sit under that ceiling. 300 ms is the clamp, not a sixth baseline.

Two clocks:

- Pipeline baseline, already present when a frame arrives: 0, 4, 8, 12, or 16 steps (0, 50, 100, 150, 200 ms). Each episode draws one baseline and starts there. There is no ramp from 0.
- Camera hold. A new frame is scheduled every 3 steps (37.5 ms, about 27 Hz), on steps 0, 3, 6, and so on. That is the closest integer fit to 30 Hz on an 80 Hz simulator. Until the next arrival the same image is held and the age grows by one step. On an on-time arrival the age returns to the baseline.

A scheduled arrival is dropped with probability 1/500, drawn independently. A drop skips only that arrival. The next one is on time. On a 500-step episode (about 167 arrivals) roughly three episodes in four have no drop, and a bad one has one or two.

The pixels are that old. Before step 0, the simulator is stepped for the baseline with action `[0, 0, 0, 0]`, which is no Cartesian motion. The first delivered frame is the render from that many steps earlier. Later, the frame delivered at an arrival was rendered `baseline` steps before that arrival. Warmup steps are not written into the episode.

The stored age is `min(true age, 24 steps)`. A 200 ms baseline held across one dropped frame reaches 262.5 ms. Two dropped frames in a row reach 300 ms. Anything older is stored as 300 ms, and the pixels stay the older capture. With this drop rate, three skips in a row almost never happen, so the clamp is the ceiling rather than a common label.

The image is `corner2` with camera position `[0.75, 0.075, 0.7]`, flipped on both axes the way `.external/lerobot/src/lerobot/envs/metaworld.py` feeds the policy, then bilinear-resized to 128×128. The policy itself still sees the 480 frame resized to 512. Proprioception is the current 4-vector (`raw_obs[:4]`, end-effector xyz and gripper), unnormalized.

## Control loop

Three layers, and only the outer two are in this dataset.

- Inner servo. On a real arm this is about 1 kHz and tracks the latest target. In MetaWorld it is the 5 physics steps inside one env step. The dataset does not vary it. One stored action is the 4-vector applied for that 12.5 ms step.
- Action chunk. The policy outputs 50 actions and then executes `k` of them before it looks again. `k` is 16, 24, and 32 (200, 300, and 400 ms). The lower end is set by a 3090-class GPU, which takes about 200 ms per chunk, so `k` of 8 would leave that machine idle. This 5080 takes about 72 ms and has margin at all three. The upper end is how long the task can run open-loop. Contact and slip get worse as `k` grows. `k` of 50 would spend the whole chunk open-loop and is not used.
- Camera. New pixels arrive every 3 steps. A look between arrivals sees the same image and a newer arm position, so proprioception can close faster than vision. The useful visual loop is limited by the camera period and by `k`.

The same scenes are collected at all three `k` because the arm’s motion depends on `k` and on the delayed image. The age label does not depend on `k`. Every env step is stored, so the 0, +1, +2 hold is in the file even when `k` is 24 and every policy query lands on an arrival.

## Task screen

Three fresh-camera episodes are too few to freeze the task list. A preview at `k` of 50 with a new image every step split 50 tasks into 18 at 3/3, 11 at 2/3, 12 at 1/3, and 9 at 0/3. A task the policy solves about half the time can land in any of those bins.

Before the full collection, run 10 episodes of every MT50 task:

```bash
/home/mrsd/miniforge3/envs/idl-vla-metaworld/bin/python scripts/screen_smolvla_tasks.py
```

The screen uses the dataset camera (a frame every 3 steps, baseline 0, no drops) and `k` of 24. Seeds are 30000 through 30009, the same ten for every task, and they do not overlap 20000–20019. `MetaWorld.reset` ignores the seed argument, so the script calls `env.seed` before `reset`. An episode stops on success or at 500 steps. The script writes success or failure only, to `artifacts/task_screen/results.jsonl`. It does not write videos or images.

A task is kept when it succeeds on at least 5 of the 10. That replaces the 3/3 rule.

### Kept tasks

The screen finished all 500 episodes. Thirty-four tasks succeeded on at least 5 of 10 and are the collection set:

`assembly-v3` (8), `bin-picking-v3` (8), `button-press-topdown-v3` (10), `button-press-topdown-wall-v3` (10), `button-press-v3` (10), `button-press-wall-v3` (10), `coffee-button-v3` (10), `coffee-pull-v3` (5), `disassemble-v3` (5), `door-close-v3` (10), `door-lock-v3` (7), `door-open-v3` (8), `door-unlock-v3` (10), `drawer-close-v3` (10), `drawer-open-v3` (7), `faucet-close-v3` (7), `faucet-open-v3` (8), `hammer-v3` (8), `handle-press-side-v3` (10), `handle-press-v3` (10), `peg-insert-side-v3` (5), `peg-unplug-side-v3` (5), `pick-place-v3` (6), `plate-slide-back-side-v3` (10), `plate-slide-back-v3` (5), `plate-slide-side-v3` (10), `plate-slide-v3` (10), `push-v3` (5), `push-wall-v3` (9), `reach-wall-v3` (9), `sweep-into-v3` (6), `sweep-v3` (8), `window-close-v3` (10), `window-open-v3` (7).

Sixteen tasks stayed out: `basketball-v3` (1), `box-close-v3` (4), `coffee-push-v3` (4), `dial-turn-v3` (2), `hand-insert-v3` (2), `handle-pull-side-v3` (0), `handle-pull-v3` (4), `lever-pull-v3` (2), `pick-out-of-hole-v3` (0), `pick-place-wall-v3` (4), `push-back-v3` (2), `reach-v3` (4), `shelf-place-v3` (4), `soccer-v3` (0), `stick-pull-v3` (2), `stick-push-v3` (1).

## What to collect

Tasks are the 34 the screen kept. The rest of the design does not depend on the names.

Each baseline is a separate live rollout. During the episode, SmolVLA is given the delayed image and the current arm position, and the action it returns is executed and stored. The same position seed is reused across baselines and values of `k`, so the object starts in the same place. The motion afterward differs, because the policy saw a different image and looked again on a different cadence.

A fresh recording is not saved and then reindexed into the other baselines. The previous estimator did that: it recorded a synchronized episode and applied the delay when the file was read. Those actions were chosen while the image was current, so they are not the behavior of the arm under a late camera.

- 20 starting positions per task. Position `i` uses seed `20000 + i` on every task. Those seeds sit above the existing 10000–10159 block.
- Split by position index, the same way on every task: 0–11 train, 12–15 development, 16–19 test. Each split has every kept task, all 3 values of `k`, and all 5 baselines.
- For each position, 5 baselines and 3 values of `k`. That is 15 live rollouts, one for each pair.
- Per kept task: 20 × 5 × 3 = 300 episodes. The 34 kept tasks are 10,200 episodes.
- Keep failures. The age label is still valid. Store a success flag. The episode ends on success or at 500 steps.
- Rollouts are frozen SmolVLA, not the scripted expert. The policy sees the delayed image and the current proprioception.

Each step stores the delivered 128×128 image, the current 4-vector, the 4-vector that was executed, and `age[t]`. The episode file also stores task, position index, seed, `k`, baseline, success, and the dropped arrival steps. One compressed `.npz` per episode, under `artifacts/delay_dataset/{train,dev,test}/{task}/pos{ii}_k{k}_b{ms}.npz`. `artifacts/` is gitignored.

## Disk

About 305 GB was free when this spec was written. One step is about 49 KB at 128×128 RGB. The 34 kept tasks are 10,200 episodes. If every episode ran to 500 steps and the images were stored uncompressed, that would be about 251 GB. `savez_compressed` collapses the repeated held frames, so the expected size is about 40–95 GB. 256×256 would be about four times larger and would not leave a safe margin. Collection must stop if free space falls below 120 GB.

## Trained model

The age estimator is trained on this dataset. The submission is the [report](../results/age_estimator/report.md), and the checkpoint used there is [checkpoints/age-estimator/1731.pt](../checkpoints/age-estimator/1731.pt).
