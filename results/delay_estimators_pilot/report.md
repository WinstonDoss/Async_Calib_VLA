# Hidden camera-delay pilot on button-press-topdown-v3

Frozen SmolVLA cd6778d, corner2 camera, 80 Hz, 16 actions per query.
The 160 synchronized episodes contain 11,337 observations. 160/160 episodes succeeded.
Seeds 10000–10119 trained the heads, 10120–10139 selected checkpoints and fitted temperature, and 10140–10159 supplied the offline test. Each valid query time is scored at all 35 requested delays.

| Estimator | Post-startup MAE (steps) | MAE (ms) | Signed error at 200 ms (steps) | At 400 ms |
|---|---:|---:|---:|---:|
| position | 0.33 | 4.1 | +0.00 | -0.03 |
| matcher | 0.14 | 1.7 | +0.06 | +0.03 |

Signed error is estimate minus effective delay. Post-startup queries have a full delay buffer. The matcher's 90% prediction set covers 96.9% of test labels with a mean size of 1.4 candidate delays and NLL 0.340.

| Pilot condition | 200 ms successes | 400 ms successes |
|---|---:|---:|
| naive | 1/5 | 1/5 |
| position | 5/5 | 5/5 |
| matcher | 5/5 | 5/5 |
| oracle | 5/5 | 5/5 |

Synchronized reference: 5/5. All conditions used seeds 10200–10204. Each seed was evaluated once per condition. The simulator pauses during inference.

* Median position estimator latency including RGB preprocessing: 3.6 ms.
* Median matcher estimator latency including RGB preprocessing: 4.0 ms.

This five-seed pilot covers fixed delays on one task. Test windows come from synchronized rollouts with offline image shifts. See offline.json for startup results. Running the pilot writes per-query records to its local pilot/ directory.
