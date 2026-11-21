# Does faucet opening need an online camera-delay estimate?

A fixed 200 ms correction opened the faucet on 51 of 60 switched-delay trials. The button-press matcher opened it on 47 and the true-delay oracle on 54. Switching the delay produced no success advantage for the matcher over the fixed controller on this test. The seeds and action comparisons help explain why.

## Opening the faucet

All three controllers saw the delayed camera image. Each retrieved the robot state from the time it assigned to that image, asked frozen SmolVLA for a sequence of commands, skipped ahead by the assigned delay, then executed 16 commands. Only the choice of delay differed. The oracle received the simulator's true image age at every query.

| Camera delay | Fixed 200 ms | Learned matcher | Oracle |
|---|---:|---:|---:|
| Constant 200 ms | 27/30 | 21/30 | 27/30 |
| Constant 400 ms | 23/30 | 26/30 | 27/30 |
| 200 → 400 ms | 27/30 | 21/30 | 26/30 |
| 400 → 200 ms | 24/30 | 26/30 | 28/30 |

On increasing-delay trials, six seeds succeeded only with fixed correction and none only with the matcher. On decreasing-delay trials, five succeeded only with the matcher and three only with fixed correction. The matcher's success or failure on each seed was identical to its outcome when the starting delay continued. Switching changed one fixed-controller outcome, from failure to success. The fixed controller finished three openings behind the oracle across both directions. The paired 95% seed-bootstrap interval for fixed minus oracle was −13.3 to +3.3 percentage points, so these data leave room for a meaningful oracle advantage. For matcher minus fixed, the estimate was −6.7 points and the interval was −20 to +5.

Some faucets opened before a controller had another chance to act. Among the 20 seeds in each direction where **all three** reached the first post-switch query, fixed, matcher and oracle opened 17, 11 and 16 faucets on increases and 15, 16 and 18 on decreases. This subset describes episodes long enough for the switch to affect all three controllers. The table above includes every scheduled seed.

## How fast did the matcher follow the change?

One simulator step is 12.5 ms. SmolVLA requests a new chunk every 16 steps, or 200 ms. A switch can therefore happen partway through a chunk. We measured time from the physical switch to the first policy query whose estimate fell within 4 steps (50 ms) of the new delay.

| Matcher in its own rollout | 200 → 400 ms | 400 → 200 ms |
|---|---:|---:|
| Reached a post-switch query | 20/30 | 21/30 |
| Within 50 ms at the first query | 20/20 | 2/21 |
| First-query mean absolute error | 23.8 ms | 185.1 ms |
| Ever within 50 ms before termination | 20/20 | 5/21 |
| Median time to first hit, among hits | 87.5 ms | 212.5 ms |
| Still within 50 ms at the next query, when available | 8/11 | 0/5 |

The increasing-delay result alone looks like rapid tracking. On the paired constant-200-ms runs, however, the matcher was **already predicting within 50 ms of 400 ms on 17 of those same 20 first decisions**. A correct estimate immediately after the switch can arise from the stage of the robot's motion. On decreases, none of the 21 matched constant-400-ms decisions was within 50 ms of 200 ms. Switching brought two into that range on the first query. The decreasing-delay median covers only the five episodes that ever reached the range. Sixteen of 21 ended without a hit. The oracle was exact on all 40 of its eligible first queries.

## Did a different first action change the outcome?

For each direction, 20 oracle-controlled episodes reached the first decision after the switch. At that decision we held the image, robot state and action histories, policy queues, and policy noise fixed. We computed all three commands, executed just one of them, kept the rest of the oracle chunk, and returned to oracle control at each subsequent decision. This gives the other actions a chance to recover from the one-command intervention.

| Pair compared on the same decision | Commands differed, 200 → 400 | Commands differed, 400 → 200 | Final success changed |
|---|---:|---:|---:|
| Matcher and fixed | 20/20 | 19/20 | 0/40 |
| Matcher and oracle | 15/20 | 19/20 | 0/40 |
| Fixed and oracle | 20/20 | 0/20 | 0/40 |

A difference means at least one of the four command components differed by more than 0.05 after clipping to the declared action range of −1 to +1. On decreases, the fixed offset equals the new true delay. Of the 40 eligible episodes, each of the three first-command choices opened exactly the same 34 faucets. Persistent controller choices can still change outcomes, as the full-rollout table shows.

For example, seed 12102 switched from 200 to 400 ms exactly at query step 48. Fixed, learned and oracle chose 16, 34 and 32 steps. Their respective vertical commands were +0.436, −0.340 and −0.498. All three branches subsequently opened the faucet. The raw four-component commands and image and history hashes are saved in the [episode record](examples/12102-16-32-oracle.json).

## Design and verification

Eight held-out faucet validation seeds (12000–12007) selected one shift from 0, 8, 16, 20, 24, 28, 32 or 34 steps. Sixteen steps won, with 7/8 openings at each delay. The 30 fresh test seeds (12100–12129) each received both constant delays and one switch in each direction. The switch time was drawn uniformly from steps 32–55 and reused across directions and controllers for each seed. The offset and schedules were locked before test scoring. At startup each controller could retrieve only the history available. The simulator paused during inference. SmolVLA and the transferred matcher were frozen and their checkpoint hashes were verified.

The final dataset includes 128 validation episodes, 480 paired test episodes and 60 independent constant-oracle cross-check episodes run through the original evaluator. A preliminary harness recreated the EGL renderer and produced blank frames. Its results were discarded. The corrected harness keeps one renderer per worker, restores the same simulator state across arms, and reuses a frame only at the same step with identical scene transforms within a seed. Every policy input passed the pixel-content check. The minimum subsampled pixel standard deviation across episodes was 40.9 on the 0–255 scale. Constant-delay oracle outcomes matched the original evaluator on all 60 seed-delay pairs. First-decision image, history, command and chunk hashes matched on the paired intervention branches.

The intervals use 20,000 paired bootstrap resamples of the 30 seeds, retaining both switch directions together. The experiment covers one switch early in each episode, one faucet task and delays of 200 and 400 ms.

[Protocol](protocol.json) · [Validation selection](selection.json) · [Seed audit](seed-audit.json) · [Full results and per-seed commands](summary.json)
