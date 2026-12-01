# Estimating the age of a late camera image

A frozen SmolVLA policy commits to a chunk of actions from the latest image. When that image is late, the chunk is the plan from an earlier moment, and entering it at the current step runs the wrong part. This submission trains one age estimator on the 10,200-episode delay dataset and measures how often that estimate saves an episode the true age could have saved.

On held-out starts, the estimate saved 103 of 112 such episodes (92%). At a 200 ms baseline the share is 40/43 (93%). The selected checkpoint has a test age error of 3.444 steps (43.1 ms). The weights are in [checkpoints/age-estimator](../../checkpoints/age-estimator).

## Problem

The policy looks again every 200 ms and then executes the next piece of its action chunk. The image it conditions on is not the image of the current moment. It arrives with a transport lag, and the same frame is held until the camera refreshes. Using that frame as if it were current applies the plan at the wrong time.

The delay considered here is a local camera. A frame arrives with a steady lag of 0 to 200 ms, is held until the next frame about 30 ms later, and occasionally one arrival is dropped. A dead or remote feed is outside this claim. The arm reading arrives with the current step. The question is not whether every episode succeeds. It is how often an age estimate saves an episode that the true age would have saved.

## Data

The dataset is 10,200 live episodes of frozen SmolVLA on 34 Meta-World tasks. Each episode is one rollout under the late image. The delay is not applied after the fact to a recording in which the policy saw a current image.

Twenty starts are used for each task. Positions 0–11 train the model, positions 12–15 choose the checkpoint, and positions 16–19 are the test. Every split contains all five baselines (0, 50, 100, 150, and 200 ms) and all three cadences (200, 300, and 400 ms), so the test is new object and goal starts under the same delay process.

Each episode keeps one baseline for its whole length. The baseline is already present on the first frame. The camera refreshes every 3 simulator steps, about 30 Hz. One step is 12.5 ms. While a frame is held, the age grows by one step, and an on-time arrival returns the age to the baseline. A scheduled arrival is dropped with probability 1/500, and the next arrival is on time. The age is capped at 24 steps, which is 300 ms. The stored image is the held frame. The stored arm reading is the current end-effector position and gripper value.

Figure 1 is that camera on a held-out episode: test position 16 of door-close, baseline 200 ms, cadence 200 ms. The policy closes the door. The label under the frame is the age of the image being shown, and it ticks up while the same pixels are held.

<figure>
<img src="figures/door-close.gif" alt="The robot closing a door, with the age of the delayed frame written under the image.">
<figcaption>Figure 1. Uncorrected rollout of door-close at test position 16, baseline 200 ms. The camera is the delayed view stored with the episode.</figcaption>
</figure>

Before the history encoder sees the arm reading, each of its four numbers is shifted by the training-set mean and divided by the training-set standard deviation. Those statistics are stored in the checkpoint and reused at test time. The image is passed through a frozen ImageNet ResNet-18. The ResNet weights are not trained.

## Method

The estimator has three pieces, chosen from earlier ablations and trained together here for the first time. The loss is cross-entropy on the age. There is no pose head.

The late image becomes one 128-dimensional vector. The history encoder reads the recent arm state and writes one 128-dimensional vector for each candidate age from 0 through 24 steps. Those 25 candidates attend to each other. The age is the candidate with the highest score. Figure 2 shows the path from the image and the state tail to that age.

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

*Figure 2. The age estimator. The ResNet weights stay frozen. The history encoder and the matcher are trained.*

Three seeds, 1729, 1730, and 1731, are trained for 30 epochs. Training does not stop early. For each seed the saved checkpoint is the epoch with the lowest development error. The closed-loop result uses the seed with the lowest development error of the three, which is seed 1731 at epoch 29.

At rollout the policy's chunk is entered at the minimum of the current step and the age. At step 0 that entry is 0, because the arm was held still during the warmup that produced the first late frame. Uncorrected always enters at the start of the chunk. The true age uses the same entry rule with the age from the collection schedule.

## Evaluation

Age error is the mean absolute difference between the estimated age and the scheduled age, in simulator steps, averaged over every valid test query. One step is 12.5 ms. This number chooses the checkpoint. It is reported for all three seeds.

The success claim is a fraction. An episode is recoverable when the uncorrected policy fails and the true age succeeds. Estimate saves counts how many of those recoverable episodes the estimate also succeeds on. Episodes both policies fail, episodes both succeed, and episodes the true age loses are left out of the fraction. The grid is 34 tasks, test positions 16–19, the five baselines, and a cadence of 200 ms. That is 680 episode pairs. The uncorrected outcome is the success flag stored with the episode. The estimate and the true age are rolled out. No episode in this grid reached the cap on how far the chunk can be shifted.

## Results

The training loss fell for all three seeds, as Figure 3 shows. Development error also fell, and Figure 4 shows that the best epoch was near the end of the 30-epoch budget.

<figure>
<img src="figures/train-loss.svg" alt="Training loss over 30 epochs for seeds 1729, 1730, and 1731.">
<figcaption>Figure 3. Training loss at each epoch. Each curve is one seed.</figcaption>
</figure>

<figure>
<img src="figures/dev-mae.svg" alt="Development age error over 30 epochs for seeds 1729, 1730, and 1731.">
<figcaption>Figure 4. Development age error at each epoch. The saved checkpoint for a seed is the lowest point on its curve.</figcaption>
</figure>

Table 1 reports the selected epoch and the test error. Seed 1731 has the lowest development error, 3.485 steps, and its test error is 3.444 steps. The other two seeds are within 0.3 steps of that test error.

| Seed | Best epoch | Development error | Test error |
| --- | --- | --- | --- |
| 1729 | 27 | 3.628 steps (45.4 ms) | 3.665 steps (45.8 ms) |
| 1730 | 27 | 3.513 steps (43.9 ms) | 3.695 steps (46.2 ms) |
| 1731 | 29 | 3.485 steps (43.6 ms) | 3.444 steps (43.1 ms) |

*Table 1. Age error for the three seeds. Development error selects the epoch. Test error is the mean over every valid query on positions 16–19.*

The estimate saved 103 of 112 recoverable episodes (92%). Table 2 breaks that fraction out by baseline, and Figure 5 plots it.

| Baseline | Estimate saves / Recoverable |
| --- | --- |
| 0 ms | 3/3 (100%) |
| 50 ms | 5/6 (83%) |
| 100 ms | 23/26 (88%) |
| 150 ms | 32/34 (94%) |
| 200 ms | 40/43 (93%) |

*Table 2. Estimate saves divided by recoverable episodes, for cadence 200 ms. The 0 ms row has three recoverable episodes.*

<figure>
<img src="figures/save-rate.svg" alt="Bar chart of estimate saves over recoverable episodes at each baseline.">
<figcaption>Figure 5. Estimate saves / Recoverable at each baseline. The count above a bar is the fraction in Table 2.</figcaption>
</figure>

Figure 6 returns to the door-close episode in Figure 1 and adds the two traces from the dataset viewer: the age of the held frame, and the estimate against the true age at each time the policy looks.

<figure>
<img src="figures/age-trace.gif" alt="The door-close camera playing beside the age of the frame and the estimate versus the true age.">
<figcaption>Figure 6. Door-close, test position 16, baseline 200 ms. The upper trace is the age of the camera frame. The lower trace is the estimate in orange and the true age in blue. The white line is the current step.</figcaption>
</figure>

The 0 ms row of Table 2 is a check. The image is already current, and only 3 episodes were recoverable. The claim is the delayed baselines. At 200 ms the estimate saved 40 of 43 recoverable episodes (93%).

The 112 recoverable episodes are the ones in which knowing the age can change the outcome. Of the other 568 pairs, 381 already succeeded with no correction, 136 failed for both the uncorrected policy and the true age, and the true age lost 51 episodes the uncorrected policy had solved.

## Limitation

The checkpoint was chosen by age error on the development starts. The reported claim is the save rate on the test starts. Those are related questions, and a lower age error is not itself the save rate. The save rate also describes only the recoverable episodes, which are 112 of the 680 pairs.

## Conclusion

On new starts of the same 34 tasks, with the same delay process used in training, the estimate saved 92% of the episodes the true age could save. At the 200 ms baseline that a local camera produces, the share is 40/43 (93%). The test age error of the released checkpoint is 3.444 steps, and the two other seeds agree within 0.3 steps.

## Running the released checkpoint

The file to load is [checkpoints/age-estimator/1731.pt](../../checkpoints/age-estimator/1731.pt). Seeds 1729 and 1730 are in the same directory. Each file contains the weights, the config, and the state statistics. From the repository root, with the `idl-vla-metaworld` environment active:

```bash
export PYTHONPATH="$PWD/src"
python scripts/eval_delay_control.py --grid \
  --checkpoint checkpoints/age-estimator/1731.pt \
  --control-out artifacts/delay_control/age-estimator \
  --cadence 16
```

This reruns the 680 estimate episodes and the 680 true-age episodes. The uncorrected outcomes are read from the stored dataset. A finished episode is skipped if the run is restarted.
