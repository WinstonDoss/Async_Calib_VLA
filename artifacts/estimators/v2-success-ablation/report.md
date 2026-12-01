# Closed-loop task success of the ablated delay estimators

Any learned delay estimator raised task success from 62.7% with no correction to 86.0–87.0%. The three learned estimators differed by at most 1.0 percentage point on average. Their offline error ranking (original stack, then bidirectional history, then candidate self-attention) did not translate into a clear success ranking. Only the held-out task families showed a small, consistent gain for the M6 matcher over M0 (+2.0 points, 95% interval +0.7 to +3.7).

## Success rate

Six controllers drove frozen SmolVLA with the same delayed camera, start state and policy noise. Each cell is the success rate over 20 new seeds and 5 baseline delays (100 paired episodes).

| Task | Group | No correction | Fixed 100 ms | True-age oracle | Original stack | Bidirectional + M0 | Bidirectional + M6 |
|---|---|---:|---:|---:|---:|---:|---:|
| button-press-wall | seen | 42% | 79% | 75% | 95% | 99% | 96% |
| button-press-topdown | seen | 65% | 97% | 75% | 100% | 99% | 99% |
| push | seen | 74% | 38% | 36% | 57% | 60% | 61% |
| window-open | held out | 55% | 54% | 56% | 77% | 77% | 79% |
| window-close | held out | 72% | 100% | 97% | 100% | 100% | 100% |
| door-open | held out | 68% | 28% | 29% | 87% | 83% | 87% |
| Mean, seen tasks | | 60.3% | 71.3% | 62.0% | 84.0% | 86.0% | 85.3% |
| Mean, held-out tasks | | 65.0% | 60.7% | 60.7% | 88.0% | 86.7% | 88.7% |
| Mean, all six tasks | | 62.7% | 66.0% | 61.3% | 86.0% | 86.3% | 87.0% |

On the held-out door and window tasks, every learned estimator was trained without the door and window families. The original stack used a new held-out-arm checkpoint trained for this study. Its offline post-startup MAE on those six unseen tasks is 88.82 ms, against 69.63 ms for M0 and 59.60 ms for M6.

## Paired differences

Differences are in percentage points. The interval resamples the 20 seeds 20,000 times and keeps every task, baseline and controller of a seed together. "Only A" counts paired episodes that only the first controller solved.

| Comparison | All six tasks | Seen tasks | Held-out tasks | Only A / only B (all) |
|---|---|---|---|---:|
| M6 − M0 | +0.7 [−0.2, +1.7] | −0.7 [−2.0, +0.7] | +2.0 [+0.7, +3.7] | 10 / 6 |
| M6 − original stack | +1.0 [−0.3, +2.5] | +1.3 [−1.0, +4.0] | +0.7 [0.0, +1.7] | 12 / 6 |
| M0 − original stack | +0.3 [−1.2, +1.8] | +2.0 [−0.3, +4.3] | −1.3 [−3.3, +0.7] | 13 / 11 |
| M6 − no correction | +24.3 [+18.5, +30.0] | +25.0 [+17.3, +33.3] | +23.7 [+16.0, +31.0] | 182 / 36 |
| M6 − fixed 100 ms | +21.0 [+15.7, +26.0] | +14.0 [+7.3, +20.0] | +28.0 [+23.0, +33.3] | 137 / 11 |
| Oracle − M6 | −25.7 [−30.0, −20.8] | −23.3 [−28.3, −18.0] | −28.0 [−34.3, −21.7] | 5 / 159 |

## Success by delay

| Baseline delay | No correction | Fixed 100 ms | True-age oracle | Original stack | Bidirectional + M0 | Bidirectional + M6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 ms | 92.5% | 84.2% | 93.3% | 91.7% | 92.5% | 95.0% |
| 50 ms | 90.8% | 79.2% | 80.0% | 87.5% | 89.2% | 90.0% |
| 100 ms | 62.5% | 63.3% | 60.8% | 90.0% | 88.3% | 88.3% |
| 150 ms | 37.5% | 59.2% | 49.2% | 83.3% | 81.7% | 83.3% |
| 200 ms | 30.0% | 44.2% | 23.3% | 77.5% | 80.0% | 78.3% |

Values average the six tasks. Without correction, success fell from 92.5% to 30.0% as the delay grew. The learned estimators held 77.5–80.0% at 200 ms.

## Why the true-age oracle is not an upper bound

The oracle matched the learned estimators at 0 ms but fell behind as the delay grew. The difference sits in the first decision. The simulator idles for the baseline delay before step 0, as in data collection. The first frame is therefore old, but it shows the current pose. The oracle still shifts by the full age (12 steps at 150 ms) and skips the start of the first plan. The learned estimators can only answer 0 at step 0, because their history starts at recorded step 0. From the second decision on, all learned estimators tracked the true age within about half a step on average. The faucet closed-loop follow-up showed the same effect (matcher 123/150, oracle 78/150).

Mean camera-age error during control was 111.4 ms with no correction and 57.2 ms with the fixed shift. It was 49.3 ms for the original stack, 42.8 ms for M0 and 40.6 ms for M6. The offline ranking holds during control. It did not separate success because all three estimators already land within a few steps of the true age after startup.

## Experiment design

- Tasks were chosen where recorded success fell with delay. Window-open, window-close and door-open come from the held-out door and window families. Button-press-wall, button-press-topdown and push were seen in training.
- Seeds 47100–47119 were checked against every earlier protocol and are new. Each seed ran all five baselines (0, 50, 100, 150, 200 ms) and all six controllers from one restored start. The camera model is the v2 collection model: arrivals every 3 steps and seeded 1/500 drops. An episode succeeds at the first simulator success within 500 steps.
- Each learned estimator used the training seed with the lowest development MAE in its task group. The fixed controller always shifts by 8 steps (100 ms), the middle of the five baselines.
- The rollout script reproduced recorded v2 episodes. With no correction at 0 and 100 ms, four window-open test positions gave pixel-identical first frames and the recorded outcomes. Step counts matched within one step.
- Each process ran exactly one task. While testing, replacing one MetaWorld environment with another inside a process froze the new camera after the first frame. Every controller then failed. The script now refuses a second environment per process and counts repeated frames. One episode of 3,600 had one repeated frame out of 32 decisions, which is a motionless scene and not a frozen camera. It is kept.
- GPU rendering differs slightly between processes, so an episode does not replay bit for bit in a new process. All controllers of one seed run in one process and share each rendered frame, so the pairing holds.
- These results cover six tasks and one policy. The estimators were scored once per seed, without retraining across seeds.

Files:

- [Rollout script](experiment.py), [summary](summarize.py) and [held-out original-stack training](train_original.py)
- [Protocol](protocol.json), [seed audit](seed-audit.json) and [three-seed summary](summary.json)
- [Per-episode outcomes](paired-rollouts.csv) and [per-decision records](episode-records.jsonl.gz)
- [Diagnostics used to find the frozen-camera bug](diagnostics/)

The 3,600 episode files and logs are on dtc-3090 under `~/Academics/Fall_2026/IDL_code/Project/Async_Calib_VLA/artifacts/estimators/v2-success-ablation/`. To reproduce in the idl-vla-metaworld environment, run the following from that directory, one process per task.

```bash
export PYTHONPATH=../../../src:../../../scripts
python experiment.py prepare
python experiment.py run --task window-open-v3
python summarize.py
```
