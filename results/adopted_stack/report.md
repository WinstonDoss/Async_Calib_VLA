# Age estimation for a late camera

## Problem

The frozen policy commits to an action chunk from the latest image. A late image makes that chunk the plan from an earlier moment, and entering it now runs the wrong part. The setting is a local camera pipeline. A dead or remote feed is outside this claim. The question is how often an Age estimate saves an episode that the True age would have saved.

## Task

This combination had not been trained before. The pieces were chosen from earlier ablations: a frozen ResNet-18 image feature, the facts-state history encoder, and a self-attention matcher. The pose head is off. The loss is cross-entropy on the Age.

The dataset is the existing 10,200 live episodes of frozen SmolVLA. Positions 0–11 are train, 12–15 are development, and 16–19 are test, on every task. Every split contains all five baselines and all three cadences, so the test is new starts under the same delay process. The history encoder sees the 4-vector state after the training mean and standard deviation are applied. The image is a frozen ResNet feature.

A local camera has a fairly steady transport lag, holds the last frame until the next one, and occasionally drops a single frame. The arm reading arrives faster than the image. A forward pass takes longer than one 12.5 ms step, so the policy executes a chunk before it looks again. The collection follows that. Each episode has one baseline of 0, 50, 100, 150, or 200 ms, already present on the first frame, with no ramp from zero. The camera refreshes every 3 steps, about 30 Hz. The Age grows while that frame is held and returns to the baseline on an on-time arrival. A scheduled arrival is dropped with probability 1/500, and the next arrival is on time. The Age is capped at 24 steps, 300 ms. The stored image is that held frame. The stored arm reading is the current 4-vector. Each episode is a live rollout under that late image. Cadences are 200, 300, and 400 ms. The success number uses cadence 16, which is 200 ms.

These frames are test position 16 of door-close, baseline 200 ms, cadence 16. The number is the Age of that frame.

![Step 0, Age 16](figures/door-close-pos16-step0-age16.png)
![Step 10, Age 17](figures/door-close-pos16-step10-age17.png)
![Step 40, Age 17](figures/door-close-pos16-step40-age17.png)

## Methods

The late image is a frozen 8192-d ResNet-18 feature, projected to 128 dimensions. The history encoder reads the recent standardized 4-vector state and writes one 128-d vector for each of the 25 candidate ages, from 0 through 24 steps. Those candidates attend to each other, and the Age is the top score.

```mermaid
flowchart LR
  image[Late image] --> resnet[Frozen ResNet-18]
  resnet --> picture[128-d image vector]
  state[Current state tail] --> encoder[History encoder]
  encoder --> slots[25 age slots]
  picture --> matcher[Self-attention matcher]
  slots --> matcher
  matcher --> age[Age]
```

Training runs 30 epochs for seeds 1729, 1730, and 1731. There is no early stopping. The checkpoint is the epoch with the lowest development MAE. At rollout the chunk is entered at `min(step, age)`. Uncorrected is the stored episode. True age uses the same entry rule with the schedule's Age. The claim is Estimate saves / Recoverable: episodes Uncorrected fails and True age succeeds, and how many of those the Estimate also succeeds on.

## Results

Development MAE fell for all three seeds and was still moving at the end of the budget. The lowest development MAE is seed 1731, epoch 29, 3.485 steps (43.6 ms).

![Training loss](figures/train-loss.svg)

![Development MAE](figures/dev-mae.svg)

Test Age error, averaged over every valid query:

| Seed | Development MAE | Test MAE |
| --- | --- | --- |
| 1729 | 3.628 steps (45.4 ms) | 3.665 steps (45.8 ms) |
| 1730 | 3.513 steps (43.9 ms) | 3.695 steps (46.2 ms) |
| 1731 | 3.485 steps (43.6 ms) | 3.444 steps (43.1 ms) |

The closed loop uses seed 1731. It covers 34 tasks, test positions 16–19, baselines 0, 50, 100, 150, and 200 ms, and cadence 16: 680 episode pairs, and no episode was capped.

Estimate saves / Recoverable is 103/112 (92%).

| Baseline | Estimate saves / Recoverable |
| --- | --- |
| 0 ms | 3/3 (100%) |
| 50 ms | 5/6 (83%) |
| 100 ms | 23/26 (88%) |
| 150 ms | 32/34 (94%) |
| 200 ms | 40/43 (93%) |

![Estimate saves over Recoverable by baseline](figures/save-rate.svg)

Baseline 0 is a check. Its Recoverable count is 3, because the image is already current. The claim is the delayed baselines. At 200 ms the Estimate saved 40/43 (93%).

Of the 680 pairs, 381 already succeeded with Uncorrected, 136 failed for both Uncorrected and True age, and True age lost 51 that Uncorrected had solved. The save rate covers the remaining 112.

The checkpoint was chosen by Age error on the development starts. The save rate is a different question, and it describes only the Recoverable episodes.

## Conclusions

On the held-out starts, the Estimate saved 103 of the 112 episodes that the True age could save, 92%. At a 200 ms baseline that share is 40/43 (93%). The test Age error of the chosen seed is 3.444 steps (43.1 ms), and the other two seeds land within 0.3 steps of it.
