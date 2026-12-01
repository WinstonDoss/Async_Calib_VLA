# Matcher ablation on v2

Letting the 35 candidate ages exchange information before scoring produced the largest improvement. The contextual matcher (M6) reduced post-startup policy-query MAE from 42.11 to 37.83 ms on the 34 training tasks. On six task families that it never saw in training, M6 reduced the error from 69.63 to 59.60 ms. Spatial cross-attention (M5) was second on both. Cosine and bilinear matching did not beat the current four-way MLP on seen tasks.

All seven matchers share the bidirectional CNN history encoder from the [history ablation](../v2-history-ablation/report.md). They also share the frozen ResNet-18 features, the 8192→128 visual projection and the XYZ auxiliary head. Only the fusion and scoring layers change.

## Seen tasks

The matchers trained on all 34 tasks. The test set uses held-out start positions of those same tasks.

| Matcher | Head parameters | Validation MAE (ms) | Test MAE, post-startup queries (ms) | Test MAE, all queries (ms) | Test MAE, all steps (ms) | Within ±1 step | Within ±2 steps | NLL | ECE | Median latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 Current four-way MLP | 65,793 | 41.19 | 42.11 | 49.84 | 38.20 | 44.6% | 59.1% | 2.581 | 0.038 | 0.67 |
| M1 Concatenation MLP | 33,025 | 45.06 | 44.82 | 52.13 | 40.88 | 43.3% | 57.2% | 2.577 | 0.024 | 0.64 |
| M2 Deeper MLP | 164,353 | 40.51 | 40.92 | 49.42 | 37.96 | 47.4% | 61.3% | 2.534 | 0.033 | 0.71 |
| M3 Cosine | 33,025 | 45.70 | 46.35 | 53.00 | 41.86 | 37.8% | 54.8% | 2.617 | 0.027 | 0.75 |
| M4 Bilinear | 16,385 | 41.66 | 42.53 | 50.23 | 39.03 | 44.1% | 57.9% | 2.605 | 0.038 | 0.64 |
| M5 Spatial cross-attention | 200,065 | 38.27 | 39.75 | 48.42 | 36.90 | 50.0% | 61.1% | 2.539 | 0.035 | 0.92 |
| M6 Candidate self-attention | 186,305 | 36.43 | 37.83 | 47.78 | 36.30 | 50.2% | 63.3% | 2.380 | 0.025 | 0.95 |

Each MAE averages episodes within a task, gives each task equal weight, and then averages three training seeds. Accuracy within ±1 and ±2 steps uses the same weighting on post-startup queries. NLL (mean negative log-likelihood of the true age) and ECE (15-bin expected calibration error of the top probability) pool all post-startup queries. The test set has 20,899 policy queries from 2,040 episodes and 34 tasks. The post-startup subset has 16,202 queries from 32 tasks.

Paired by seed, M6 lowered post-startup MAE relative to M0 by 5.24, 1.67 and 5.96 ms. M5 lowered it by 1.11, 2.72 and 3.27 ms. After seed averaging, M6 improved 28 of 32 tasks and M5 improved 25. M2 changed the error by +2.92, −0.34 and +1.00 ms and improved 21 tasks. M1 and M3 were worse than M0 on every seed.

## Unseen tasks

A second arm held out the door family (close, lock, open, unlock) and the window family (close, open). These six tasks were excluded from training, normalization and checkpoint selection. The table compares the same 360 test episodes (2,702 policy queries) under the two arms.

| Matcher | Post-startup MAE, tasks seen in training (ms) | Post-startup MAE, tasks held out (ms) | Increase (ms) | Paired gain over M0 by seed (ms) | Within ±1 step | Within ±2 steps | NLL | ECE |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| M0 Current four-way MLP | 37.86 | 69.63 | 31.77 | | 26.7% | 37.1% | 4.081 | 0.200 |
| M1 Concatenation MLP | 41.75 | 65.91 | 24.16 | 4.15, 0.68, 6.34 | 26.3% | 37.4% | 3.013 | 0.124 |
| M2 Deeper MLP | 36.66 | 71.68 | 35.02 | 0.23, −13.16, 6.77 | 26.5% | 37.2% | 4.171 | 0.205 |
| M3 Cosine | 40.45 | 64.84 | 24.39 | 5.21, 3.53, 5.62 | 26.0% | 35.2% | 3.444 | 0.097 |
| M4 Bilinear | 39.44 | 71.81 | 32.37 | 0.01, −4.13, −2.43 | 24.2% | 34.3% | 4.851 | 0.217 |
| M5 Spatial cross-attention | 37.40 | 63.86 | 26.46 | 7.16, −2.43, 12.58 | 29.9% | 40.5% | 3.929 | 0.150 |
| M6 Candidate self-attention | 34.60 | 59.60 | 25.00 | 8.24, 10.58, 11.26 | 27.4% | 40.7% | 3.493 | 0.147 |

Holding the families out increased every matcher's error by 24 to 35 ms. That gap is larger than any difference between matchers on seen tasks. M6 was the only variant that beat M0 on all three seeds by more than 5 ms. M3 beat M0 on all three seeds by a smaller margin, although it was the worst matcher on seen tasks. The deeper MLP had the lowest seen-task error after M6 but the largest increase on unseen tasks. M0, M2 and M4 also had the worst calibration on unseen tasks (ECE 0.20 to 0.22).

## Error by motion

The table pools post-startup queries on the 34 seen tasks and averages the pooled MAE over seeds. Pooling gives long episodes more weight, so these values are higher than the task-weighted MAE above.

| Matcher | Slow (ms) | Medium (ms) | Fast (ms) | Revisit (ms) | No revisit (ms) |
|---|---:|---:|---:|---:|---:|
| M0 Current four-way MLP | 70.4 | 70.1 | 39.7 | 81.9 | 59.7 |
| M1 Concatenation MLP | 75.4 | 75.9 | 42.1 | 78.5 | 64.2 |
| M2 Deeper MLP | 72.2 | 70.6 | 37.1 | 77.2 | 59.7 |
| M3 Cosine | 74.9 | 74.9 | 44.4 | 82.2 | 64.4 |
| M4 Bilinear | 69.2 | 71.0 | 40.1 | 84.6 | 59.7 |
| M5 Spatial cross-attention | 68.7 | 69.6 | 36.3 | 80.0 | 57.9 |
| M6 Candidate self-attention | 70.8 | 67.7 | 33.6 | 75.9 | 57.0 |

Speed is the gripper displacement between the true capture step and the step before it. The tertile cuts are 0.56 and 2.65 mm per step, with 5,400 queries in each bin. A revisit query has a candidate at least 3 steps from the true age within 5 mm of the capture position. The path between the two must also move more than 1 cm away. Only 271 queries (1.7%) are revisits, so that column is noisy. The matchers differed most on fast motion (33.6 to 44.4 ms). Slow motion stayed near 70 ms for every matcher. For a gripper that barely moves, a single frame probably does not contain enough information.

## Experiment design

- Training followed the archived v2 protocol: 1,920 AdamW updates, batch size 128 and learning rate 0.0003. The loss is cross-entropy on age plus 0.1 times the smooth-L1 XYZ loss. Checkpoint selection used post-startup development MAE every 320 updates. Start positions 0–11 trained the models, 12–15 selected checkpoints, and 16–19 tested them. Each seed used the same sampled episodes and query times across matchers.
- M0 on the 34-task arm reuses the three bidirectional checkpoints of the history ablation. Its test CSVs, regenerated by the new script, are byte-identical to the archived ones. M0 on the held-out arm was trained new.
- M1 concatenates the visual and candidate embeddings (256→128→1). M2 uses the four-way input with a 512→256→128→1 MLP. M3 projects each side with its own 128×128 layer and multiplies the cosine by a learned temperature, initialized at 10 and capped at 100. Without the temperature, logits stay between −1 and 1 and the softmax over 35 ages stays nearly flat. M4 uses `nn.Bilinear(128, 128, 1)`.
- M5 reshapes the cached 512×4×4 ResNet map into 16 tokens, projects them to 128 dimensions and adds learned position embeddings. Each candidate state queries the tokens through 4-head cross-attention, and the attended vector replaces the global visual vector in the four-way MLP. The XYZ head still reads the global visual vector.
- M6 projects each four-way pair to 128 dimensions and adds a learned embedding for each candidate age. One pre-norm Transformer layer (4 heads, 192-wide feed-forward) then runs across the 35 candidates. Invalid candidates are masked as keys. The age embedding lets M6 learn a delay prior. Part of its gain can therefore come from a prior and not from better image-state correspondence.
- Latency is the median of 200 interleaved, synchronized batch-one forward passes after 20 warm-ups. It used the seed 1729 checkpoints, cached features and one RTX 3090 Ti. Head parameters exclude the shared history encoder, visual projection and XYZ head (1,248,131 parameters in every model).
- These results measure age estimation on recorded trajectories. A closed-loop run is necessary to measure how lower error changes policy success.

Files:

- [Training wrapper](run_matchers.py), [summary script](summarize.py) and [timing script](diagnostics.py)
- [Per-episode scores and validation histories](scores/)
- [Three-seed summary](summary.json) and [timing and parameters](diagnostics.json)
- [History ablation](../v2-history-ablation/report.md) and [pinned v2 dataset](https://huggingface.co/datasets/pmishra3/async-calib-vla-delay/tree/21c0fb475bcb5938b0b0400373022d6fbf027315)

The 39 new checkpoints and the per-query logits (95 MB) are on dtc-3090 under `~/Academics/Fall_2026/IDL_code/Project/Async_Calib_VLA/artifacts/estimators/v2-matcher-ablation/scores/`. To reproduce a seed in the idl-vla-metaworld environment, run the following from the v2-matcher-ablation directory.

```bash
PYTHONPATH=../../../src python run_matchers.py ../v2-multitask scores 1729
python summarize.py scores
PYTHONPATH=../../../src python diagnostics.py ../v2-multitask scores
```
