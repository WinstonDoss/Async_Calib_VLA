# ResNet-18 and SmolVLA SigLIP on the collected v2 delay dataset

**Keep frozen ResNet-18 for the v2 delay matcher.** On all 34 tasks, ResNet's mean absolute camera-age error was 0.94 ms lower across all policy decisions, and its median inference time was 2.24 ms versus 7.06 ms for SigLIP on the RTX 3090 Ti. The accuracy difference was small compared with one 12.5 ms simulator step. This experiment measures delay estimation on recorded trajectories. Closed-loop task success and performance with a full-resolution camera remain open.

## Held-out results

Lower is better. Errors are averaged over decisions within each episode, then across eligible episodes within each task, tasks, and three training seeds. A decision scored by all three checkpoints counts once in the decision column.

| Training and evaluation condition | Held-out decisions | ResNet MAE | SigLIP MAE |
|---|---:|---:|---:|
| Multitask matcher, all 34 tasks including startup | 20,899 | 60.82 ms | 61.76 ms |
| Multitask matcher, eligible decisions after startup | 16,202 | 58.47 ms | 59.57 ms |
| Button specialist, button press including startup | 709 | 54.19 ms | 53.45 ms |
| Button specialist, button press after startup | 569 | 46.17 ms | 46.01 ms |

Including startup, ResNet had lower error in all three multitask training runs and on 23 of 34 tasks when averaged over seeds. SigLIP's largest improvement was on sweep (5.32 ms), while ResNet's largest improvement was on peg-unplug-side (6.27 ms). After startup, 32 tasks and 1,644 episodes had eligible queries. Coffee-button and handle-press had none.

| Actions between decisions | Button specialist ResNet | Button specialist SigLIP | Multitask ResNet | Multitask SigLIP |
|---|---:|---:|---:|---:|
| 16 | 53.21 ms | 46.98 ms | 57.82 ms | 61.16 ms |
| 24 | 40.26 ms | 41.45 ms | 52.86 ms | 52.66 ms |
| 32 | 44.97 ms | 49.78 ms | 65.65 ms | 67.22 ms |

The cadence table uses decisions after startup. On the button specialist, two training seeds favored SigLIP and one favored ResNet. The 0.16 ms average advantage for SigLIP is small relative to that variation. [Button results by seed](summary-button.json) · [Multitask results by task, cadence, and seed](summary-all.json) · [Per-task figure](task-differences.png)

## Dataset and training

The input was the existing v2 dataset at revision `21c0fb475bcb5938b0b0400373022d6fbf027315`. The run used its recorded delivered pixels, executed actions, state history, and recorded age labels, including failed rollouts. The full benchmark split 10,200 episodes into 6,120 training, 2,040 development, and 2,040 test episodes by initial position. Six training episodes had no eligible capture in recorded history. The button specialist used the corresponding 180/60/60 episodes. Each task had four held-out initial positions. [Pinned dataset](https://huggingface.co/datasets/pmishra3/async-calib-vla-delay/tree/21c0fb475bcb5938b0b0400373022d6fbf027315)

Both models received the same stored 128×128 RGB observations. For SigLIP, an experiment-local adapter accepted that resolution, scaled pixels on CPU, and used Tanaya's bilinear resize to 512×512. It retained the frozen fine-tuned Meta-World policy weights, bf16 vision transformer, 4×4 pooling, and fp16 feature cache. ResNet used its original frozen ImageNet weights. The trainable input projection accommodates 12,288 SigLIP features or 8,192 ResNet features. Upsampling preserves the source resolution limit. [Adapter](protocol/v2_siglip.py) · [Tanaya's architecture](https://github.com/WinstonDoss/Async_Calib_VLA/blob/da523b3cd4455d4aaa19f90bcdd84403e985692b/docs/camera-path-siglip.md)

SigLIP used the existing v2 matcher training protocol, including three initializations (1729–1731), the same sampled episodes and steps, 1,920 AdamW updates, batch size 128, and learning rate 0.0003. Checkpoints were selected every 320 updates using development-set post-startup decision MAE. ResNet used the previously trained v2 checkpoints. Post-startup scoring begins at step 34, when all 35 candidate ages have a full state history. [Training code](protocol/run.py) · [Per-episode aggregation](summarize.py)

## Inference time

We timed one image at a time on the 3090 Ti using each multitask matcher's seed-1729 checkpoint. The benchmark alternated encoders on the same v2 frames and histories, discarded 20 warm-up calls per encoder, and timed 120 calls each. The measurement includes image transfer, preprocessing, the frozen encoder, the matcher, and retrieving the predicted age. History preparation and the downstream SmolVLA policy are outside the timed region. ResNet median/p95 was 2.24/2.40 ms, and SigLIP median/p95 was 7.06/7.44 ms. [Benchmark code](protocol/latency.py) · [Timing results](protocol/latency.json)

## Saved runs

The development histories and held-out per-episode scores of the six SigLIP checkpoints are in [siglip-mw](siglip-mw/). The checkpoints are not in git. The matched baseline scores are in [resnet18](resnet18/). Training and feature caches on `dtc-3090` are under `/home/dtc/Academics/Fall_2026/IDL_code/Project/encoder-comparison-da523b3/artifacts/{v2-button-comparison,v2-full-comparison}`. The earlier raw-frame run stopped when the comparison switched to the collected v2 data. All numbers above come from v2.

The cache audit matched both encoders' state/action histories, age labels, and delivered-frame indices for all 2,213,060 recorded steps. It checked finite SigLIP features for 739,655 delivered frames. Replaying the original three ResNet multitask checkpoints reproduced all 6,120 per-episode result rows byte-for-byte. [Cache audit](protocol/verify_pair.py) · [Verified counts](protocol/audit.json)
