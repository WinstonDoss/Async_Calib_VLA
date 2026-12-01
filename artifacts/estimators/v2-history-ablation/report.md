# History encoder ablation on v2

Allowing each historical candidate to use motion observed between that candidate and the current query produced the largest improvement. The bidirectional CNN reduced post-startup policy-query MAE from 58.47 to 42.11 ms. Its causal counterpart had the same parameter count and nominal receptive-field width and scored 58.42 ms. The Transformer performed similarly to the bidirectional CNN.

| History encoder | Validation MAE (ms) | Test MAE, post-startup queries (ms) | Test MAE, all queries (ms) | Test MAE, all steps (ms) | Median matcher latency (ms) |
|---|---:|---:|---:|---:|---:|
| State-only MLP | 57.37 | 60.12 | 60.91 | 48.67 | 0.35 |
| Original two-layer causal CNN | 56.86 | 58.47 | 60.82 | 48.26 | 0.46 |
| Dilated causal CNN | 58.27 | 58.42 | 61.35 | 49.75 | 0.63 |
| Bidirectional CNN | 41.19 | 42.11 | 49.84 | 38.20 | 0.63 |
| Small Transformer | 41.59 | 42.44 | 49.80 | 38.76 | 0.55 |

Each MAE averages episodes within tasks, gives each eligible task equal weight, and then averages three training seeds. The 20,899 held-out policy queries span 2,040 episodes and 34 tasks. The post-startup subset contains 16,202 queries from 1,644 episodes across 32 tasks, starting at step 34. Across all queries, the bidirectional CNN beat the original CNN by 9.15, 12.44 and 11.37 ms on the three paired seeds, and improved 27 of 34 tasks after seed averaging. The Transformer improved 29 of 34 tasks. Timing used seed 1729 on one RTX 3090 Ti with cached visual features, batch size one, 20 warm-ups and 200 synchronized, interleaved measurements per matcher.

## Where the gains came from

The v2 label caps camera age at 24 steps (300 ms). The scorer allows 34 steps (425 ms). The experiment therefore evaluates a capped target. The following diagnostic pools individual post-startup queries from seed 1729. Different task and episode lengths give it different weights from the main table.

| Labeled age | Queries | Original CNN | Dilated causal | Bidirectional | Transformer |
|---|---:|---:|---:|---:|---:|
| 0–100 ms | 6,717 | 84.19 | 80.41 | 84.80 | 80.40 |
| 112.5–200 ms | 7,450 | 96.59 | 106.71 | 44.13 | 52.17 |
| 212.5–300 ms | 2,035 | 106.79 | 116.31 | 45.57 | 39.20 |

Values are MAE in milliseconds. The bidirectional CNN's advantage was concentrated above 100 ms on this seed. The oldest bin includes samples with capped labels. The diagnostic replay used batches of 256. Its pooled dilated-CNN MAE differed from the archived batch-512 evaluation by 0.0031 ms. The other four pooled totals matched.

## Experiment design

- The frozen ResNet-18, image projection, candidate scoring head, pose loss, history normalization, and data split followed the archived 34-task v2 protocol. Each seed used the same sampled episodes and query times across architectures, with 1,920 AdamW updates, batch size 128, and learning rate 0.0003. Checkpoint selection minimized post-startup development MAE at 320-update intervals. Start positions 0–11 trained the models, 12–15 selected checkpoints, and 16–19 tested them. The original CNN uses its existing three checkpoints. The archived per-episode baseline CSVs and training script matched the training host by SHA-256.
- The state-only head applies two residual pointwise layers separately to each candidate. Every branch retains the existing record of state, incoming state delta and previous action. The two deeper CNNs use four width-three residual convolutions at dilations 1, 3, 6 and 9. Both span 39 samples. The causal model can use 38 preceding intervals (475 ms). The centered model can use 19 intervals (237.5 ms) on either side, bounded by the available window. The original spans five samples and four preceding intervals (50 ms).
- The Transformer uses one 128-wide layer with four heads, a 192-wide feed-forward layer, learned positions and a padding mask. All models receive up to 128 rows ending at the query. As an input-boundary check, we changed every subsequent state row in a held-out episode for queries at steps 0, 34 and 150. The image features, history, validity flags and candidate masks were bit-identical.
- These results measure age estimation on recorded trajectories. A closed-loop run would be needed to measure how much the lower error helps policy success.

[Training wrapper](run_ablation.py) · [Per-episode scores and validation histories](scores/) · [Three-seed summary](summary.json) · [Timing and age diagnostics](diagnostics.json) · [Baseline protocol](../v2-multitask/run.py) · [Pinned v2 dataset](https://huggingface.co/datasets/pmishra3/async-calib-vla-delay/tree/21c0fb475bcb5938b0b0400373022d6fbf027315)

The twelve new checkpoints are on dtc-3090 under `~/Academics/Fall_2026/IDL_code/Project/Async_Calib_VLA/artifacts/estimators/v2-history-ablation/scores/`. To reproduce a seed in the existing idl-vla-metaworld environment, run the following from the v2-history-ablation directory.

```bash
PYTHONPATH=../../../src python run_ablation.py ../v2-multitask scores 1729
```
