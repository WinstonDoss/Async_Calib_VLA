# Estimating the age of a late camera image

A frozen vision-language policy in Meta-World plans a sequence of 50 actions from the camera image, then plays that sequence until it looks again. The image is late. Playing the sequence from the beginning runs an action that belonged to the moment the picture was taken.

This report trains a model that estimates how old the image is, and the policy plays the sequence from that point. The weights are [checkpoints/age-estimator/1731.pt](../../checkpoints/age-estimator/1731.pt).

> [!IMPORTANT]
> On held-out starts, the estimate recovered <strong style="color:#166534">103 of 112</strong> episodes (<strong style="color:#166534">92%</strong>). At the 200 ms lag a local camera produces, it recovered <strong style="color:#166534">40 of 43</strong> (<strong style="color:#166534">93%</strong>). The age error on the test starts is <strong>3.444 steps</strong>, about 43 ms.

> [!WARNING]
> <strong style="color:#991b1b">92% is not the success rate of the robot.</strong> It is 103 divided by 112, the episodes that fail when the delay is ignored and succeed when the delay is known exactly. It is not 103 divided by 680.

---

## Problem

SmolVLA was trained with a fresh image at every step. Here the camera is slower and the frame arrives already late. The policy still treats the pixels it receives as the present. The plan it writes down is a plan for the past, and the arm executes the start of that plan now.

The fix is to enter the sequence at the **age** of the image. If the picture is 18 steps old, the action that belongs to the present is the 18th action in the plan, not the first.

Three clocks are easy to mix up.

| Name | Meaning | Values in this report |
| --- | --- | --- |
| **Baseline** | Lag already on the frame when it arrives. Fixed for the whole episode. | 0, 50, 100, 150, 200 ms |
| **Age** | How old the held frame is right now. It starts at the baseline and grows until the next frame. | 0–24 steps (0–300 ms) |
| **Cadence** | How often the policy looks again and starts a new sequence. | 200, 300, and 400 ms |

One step is 12.5 ms. A new frame is scheduled every 3 steps, which is 37.5 ms, the closest this 80 Hz simulator comes to a 30 Hz camera. While a frame is held, the age grows by one step, and an on-time arrival returns it to the baseline. One scheduled arrival in 500 is dropped, and the next arrival is on time. The age is capped at 24 steps.

The claim covers a *local* camera with that lag. A dead camera or a remote feed is outside it. The arm reading arrives with the current step. The policy weights are frozen. Nothing in this report retrains SmolVLA.

Figures 1 and 2 are the **uncorrected** policy, the same test start at all five baselines. The picture is the live camera. The label is how old the image is that the policy is treating as the present.

> [!NOTE]
> A green panel succeeded. A red panel does not succeed within the 500-step limit; the clip shows the first 150 steps. SmolVLA samples noise when it plans, so another rollout of the same cell can differ. Every panel below has the same outcome as that cell in the recorded grid.

Figure 1 is *button-press against a wall*, test position 16. At 0 ms the button is pressed. From 50 ms on, it is not.

<p align="center">
<img src="figures/problem-button.gif" alt="Uncorrected button-press at five baselines. Only the 0 ms panel succeeds." width="900">
</p>

**Figure 1.** *Uncorrected button-press, test position 16, cadence 200 ms. The task survives a current image and fails once the camera is late.*

Figure 2 is the same comparison on a different task, *opening a window*, test position 17. The window opens at 0 ms and at 50 ms. From 100 ms on, it does not. The failure point is not the same on every task. What is the same is that a late image is enough to lose a task the policy can do.

<p align="center">
<img src="figures/problem-window.gif" alt="Uncorrected window-open at five baselines. The 0 ms and 50 ms panels succeed." width="900">
</p>

**Figure 2.** *Uncorrected window-open, test position 17, cadence 200 ms.*

---

## What is compared

Every test episode is run three ways.

- **Uncorrected.** The image is treated as current. The sequence is entered at the start.
- **True age.** The sequence is entered at the age from the collection schedule. This is the result of knowing the delay exactly.
- **Estimate.** The sequence is entered at the age the model predicts.

The entry is the minimum of the current step and the age. At step 0 the entry is 0. During the warmup that produced the first late frame, the arm was held still, so the start of that first plan is the action for the start of the episode.

<details>
<summary><strong>One door-close look, worked in detail</strong></summary>

<p>Figure 3 is one look inside a <em>door-close</em> episode, test position 16, baseline 200 ms, with the estimate in control. At step 32 the true age is 18 steps, so the picture was taken at step 14.</p>

<ul>
<li><strong>Uncorrected</strong> plays action 0 of that plan, the action for step 14.</li>
<li><strong>True age</strong> plays action 18, the action for step 32.</li>
<li>The <strong>estimate</strong> says the picture is 14 steps old and plays action 14, four steps early.</li>
</ul>

<p>The episode still succeeds, in 71 steps. Across the five times the policy looks, the estimate is within four steps of the true age, and it matches exactly at steps 48 and 64.</p>

<p align="center">
<img src="figures/age-trace.gif" alt="The door-close camera beside the age of the frame and the estimate versus the true age." width="560">
</p>

<p><strong>Figure 3.</strong> <em>Door-close, test position 16, baseline 200 ms, with the estimate in control. The upper trace is the age of the camera frame. The lower trace is the estimate in orange and the true age in blue. The white line is the current step. This episode succeeds with and without the estimate. It shows where the sequence is entered, not a recovery.</em></p>

</details>

---

## Estimator

The picture shows the arm where it was when the frame was captured. The recent positions of the arm say which past moment that was. The model scores every age from 0 through 24 steps and takes the highest score.

Figure 4 shows the pieces. The camera image becomes a frozen ImageNet ResNet-18 feature, reduced to 128 dimensions. The history encoder reads the recent end-effector position and gripper value, after subtracting the training-set mean and dividing by the training-set standard deviation. Those statistics are stored in the checkpoint and reused at test time. It writes one 128-dimensional vector for each of the 25 candidate ages. The candidates attend to each other, together with the image vector. The object pose is *not* an input. The loss is cross-entropy on the age.

<p align="center">
<img src="figures/estimator.png" alt="Diagram from the late image and the arm state to an age." width="720">
</p>

**Figure 4.** *The age estimator. The ResNet weights stay frozen. The history encoder and the matcher are trained.*

This is the first training of this combination. The history encoder and the matcher were chosen in earlier comparisons, and those comparisons are not repeated here. Three runs, seeds 1729, 1730, and 1731, train for 30 epochs with no early stopping. The saved checkpoint of a run is the epoch with the lowest development age error. The closed-loop result uses the best of the three, **seed 1731 at epoch 29**.

---

## Data

The dataset is **10,200** live episodes of frozen SmolVLA on **34** Meta-World tasks. Each episode is one rollout under the late image. The delay is *not* applied afterwards to a recording in which the policy saw a current image. Failures are kept. The collection is specified in [the dataset note](../../docs/delay-dataset.md).

Twenty starts are used for each task. Table 1 gives the split. Every split contains all five baselines and all three cadences, so the test is new object and goal starts under the same delay process. It is *not* a test on unseen tasks.

| Split | Positions | Episodes | Role |
| --- | ---: | ---: | --- |
| Train | 0–11 | 6,120 | Fit the estimator |
| Development | 12–15 | 2,040 | Choose the checkpoint |
| Test | 16–19 | 2,040 | Report age error and the save rate |

**Table 1.** *Starts for each of the 34 tasks. Each start is collected at 5 baselines and 3 cadences, which is 15 episodes.*

---

## Evaluation

**Age error** is the mean absolute difference between the estimated age and the scheduled age, in steps, over every test query. There are **416,213** such queries, covering all three cadences. One step is 12.5 ms. This number chooses the checkpoint. It is reported for all three runs.

The success claim uses a narrower grid: 34 tasks, test positions 16–19, five baselines, and a cadence of 200 ms. That is **680** episode pairs. The uncorrected outcome is the success flag stored with the episode. The estimate and the true age are rolled out. The chunk holds 50 actions, and the entry is not allowed to run past the end of it. At a 200 ms cadence the largest age still fits, and no episode in this grid hit that limit.

An episode is **recoverable** when the uncorrected policy fails and the true age succeeds. **Estimate saves** counts how many of those the estimate also succeeds on. The other outcomes stay out of the fraction.

| Outcome | Episodes | Counted in the save rate |
| --- | ---: | --- |
| Recoverable, and the estimate succeeds | <strong style="color:#166534">103</strong> | Numerator and denominator |
| Recoverable, and the estimate fails | <strong style="color:#991b1b">9</strong> | Denominator only |
| Both succeed | 381 | No |
| Both fail | 136 | No |
| True age loses | 51 | No |
| **Total** | **680** | **103 / 112** |

**Table 2.** *All 680 test pairs at a cadence of 200 ms. Both succeed means the uncorrected policy and the true age succeed. Both fail means both fail. True age loses means the uncorrected policy succeeded and the true age did not.*

> [!WARNING]
> The **92%** is 103 divided by 112. It is not 103 divided by 680.

---

## Results

<details>
<summary><strong>How seed 1731 was chosen</strong></summary>

<p>The training loss fell for all three runs, as Figure 5 shows. Development error also fell. Figure 6 shows that the best epoch was near the end of the 30-epoch budget, so stopping early would have kept a worse checkpoint.</p>

<p align="center">
<img src="figures/train-loss.png" alt="Training loss over 30 epochs for seeds 1729, 1730, and 1731." width="720">
</p>

<p><strong>Figure 5.</strong> <em>Training loss at each epoch. Each curve is one run.</em></p>

<p align="center">
<img src="figures/dev-mae.png" alt="Development age error over 30 epochs for seeds 1729, 1730, and 1731." width="720">
</p>

<p><strong>Figure 6.</strong> <em>Development age error at each epoch. The saved checkpoint of a run is the lowest point on its curve.</em></p>

<p>Table 3 reports the selected epoch and the test error. Seed <strong>1731</strong> has the lowest development error, 3.485 steps, and its test error is <strong>3.444 steps</strong>. The other two runs are within 0.3 steps of that test error.</p>

<table>
<thead>
<tr><th align="right">Seed</th><th align="right">Best epoch</th><th>Development error</th><th>Test error</th></tr>
</thead>
<tbody>
<tr><td align="right">1729</td><td align="right">27</td><td>3.628 steps (45.4 ms)</td><td>3.665 steps (45.8 ms)</td></tr>
<tr><td align="right">1730</td><td align="right">27</td><td>3.513 steps (43.9 ms)</td><td>3.695 steps (46.2 ms)</td></tr>
<tr><td align="right"><strong>1731</strong></td><td align="right"><strong>29</strong></td><td><strong>3.485 steps (43.6 ms)</strong></td><td><strong>3.444 steps (43.1 ms)</strong></td></tr>
</tbody>
</table>

<p><strong>Table 3.</strong> <em>Age error for the three runs. Development error selects the epoch. Test error is the mean over 416,213 queries on positions 16–19, across all three cadences.</em></p>

</details>

The estimate saved <strong style="color:#166534">103 of 112</strong> recoverable episodes (<strong style="color:#166534">92%</strong>). Table 4 breaks that fraction out by baseline, and Figure 9 plots it. Figures 7 and 8 are the same kind of strip as Figures 1 and 2, now with the **estimate** in control.

Figure 7 returns to the button in Figure 1. The uncorrected policy failed at every baseline except 0 ms. The estimate presses the button at all five, including the four late baselines. Those four are recoveries: the uncorrected policy failed, the true age succeeded, and the estimate succeeded.

<p align="center">
<img src="figures/result-button.gif" alt="The estimate pressing the button at all five baselines." width="900">
</p>

**Figure 7.** *Estimate, button-press, test position 16, cadence 200 ms. Compare with Figure 1.*

Figure 8 is a task the estimate does *not* always save. The task is to sweep a puck off the table, test position 19.

- At **0 ms** the uncorrected policy already succeeds, and so does the estimate.
- At **50 ms** the uncorrected policy succeeds and this estimate rollout fails. That episode is not recoverable, so it is outside the save rate.
- At **100 ms** and **150 ms** the uncorrected policy fails, the true age succeeds, and the estimate <span style="color:#166534">recovers</span> the episode.
- At **200 ms** the uncorrected policy fails, the true age succeeds, and the estimate <span style="color:#991b1b">does not recover</span> it.

<p align="center">
<img src="figures/result-sweep.gif" alt="The estimate sweeping a puck at five baselines. The 50 ms and 200 ms panels fail." width="900">
</p>

**Figure 8.** *Estimate, sweep a puck off the table, test position 19, cadence 200 ms. The 100 ms and 150 ms panels are recoveries. The 200 ms panel is a recoverable episode the estimate does not save.*

| Baseline | Estimate saves | Recoverable | Share |
| ---: | ---: | ---: | ---: |
| 0 ms | 3 | 3 | 100% |
| 50 ms | 5 | 6 | 83% |
| 100 ms | 23 | 26 | 88% |
| 150 ms | 32 | 34 | 94% |
| **200 ms** | **40** | **43** | **<span style="color:#166534">93%</span>** |

**Table 4.** *Estimate saves divided by recoverable episodes, at a cadence of 200 ms. The 200 ms row is the local-camera claim. The 0 ms row is a check.*

<p align="center">
<img src="figures/save-rate.png" alt="Bar chart of estimate saves over recoverable episodes at each baseline." width="720">
</p>

**Figure 9.** *Estimate saves / Recoverable at each baseline. The count on a bar is the fraction in Table 4. The 0 ms bar is three episodes. Figures 7 and 8 are two cells inside these bars, not the bars themselves.*

> [!NOTE]
> The **0 ms** row is a check. The image is already current, and only three episodes were recoverable, so the 100% bar is not the result. The claim is the delayed baselines. At 200 ms the estimate saved **40 of 43** recoverable episodes (93%). The share stays above 83% at every delayed baseline.

Most of the 680 pairs were never recoverable: **381** already succeeded with no correction, **136** failed for both the uncorrected policy and the true age, and the true age lost **51** episodes the uncorrected policy had solved.

---

## What this does not show

> [!WARNING]
> The checkpoint was chosen by **age error** on the development starts. The reported claim is the **save rate** on the test starts. A lower age error is not itself the save rate.

The save rate covers the **112** recoverable episodes, not the other 568 pairs. An age error of 3.4 steps means the entry can be about 43 ms off even when the episode is saved.

The test starts are new object and goal positions of tasks the model has already seen. The save rate is measured at a **200 ms** cadence only. The age error includes the 300 ms and 400 ms cadences.

---

## Conclusion

On new starts of the same 34 tasks, and under the same delay process used in training, the estimate saved <strong style="color:#166534">92%</strong> of the episodes the true age could save. At the 200 ms baseline of a local camera, the share is <strong style="color:#166534">40/43 (93%)</strong>. The test age error of the released checkpoint is 3.444 steps, and the two other runs agree within 0.3 steps.

---

<details>
<summary><strong>Run the released checkpoint</strong></summary>

<p>Load <a href="../../checkpoints/age-estimator/1731.pt">checkpoints/age-estimator/1731.pt</a>. Seeds 1729 and 1730 are in the same directory. Each file contains the weights, the config, and the state statistics. From the repository root, with the <code>idl-vla-metaworld</code> environment active:</p>

<pre><code>export PYTHONPATH="$PWD/src"
python scripts/eval_delay_control.py --grid \
  --checkpoint checkpoints/age-estimator/1731.pt \
  --control-out artifacts/delay_control/age-estimator \
  --cadence 16</code></pre>

<p>This reruns the 680 estimate episodes and the 680 true-age episodes. The uncorrected outcomes are read from the stored dataset. A finished episode is skipped if the run is restarted.</p>

</details>
