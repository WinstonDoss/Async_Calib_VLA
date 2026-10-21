# Single-camera SmolVLA on Meta-World

## Outcome

The released `lerobot/smolvla_metaworld` checkpoint runs unchanged on `metaworld-push-v3` with both the official two-placeholder configuration and genuine one-camera inference. In 10 paired synchronized episodes, the official padded configuration succeeded in **7/10 (70%)** and no-padding succeeded in **8/10 (80%)**. This establishes technical compatibility, not a statistically reliable performance advantage: the sample is small and the Wilson intervals are wide.

No checkpoint weight, model architecture, temporal delay, or LIBERO experiment was modified. Meta-World ran in a separate `idl-vla-metaworld` environment. Every scored episode ran in its own process with frozen weights, offline Hub access, and recorded CUDA model/input evidence.

## Reproducible setup

| Component | Pin / version |
| --- | --- |
| LeRobot source | `5aa74557f84c54d4b458f8b9643c5aa2982acfed` (`0.6.2`) |
| SmolVLA checkpoint | `lerobot/smolvla_metaworld@cd6778d2cfa724c1bf5fc637490548e54d81dc4c` |
| SmolVLM dependency | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct@7b375e1b73b11138ff12fe22c8f2822d8fe03467` |
| Dataset metadata, provenance only | `lerobot/metaworld_mt50@b46a1c185a2368660650a82ac5a5083a56722f48` |
| Simulation | Meta-World `3.0.0`, MuJoCo `3.8.1`, Gymnasium `1.3.0` |
| Runtime | Python `3.12.13`, PyTorch `2.11.0+cu128`, CUDA runtime `12.8` |
| Hardware | NVIDIA GeForce RTX 3090 Ti, driver `580.178.04` |

The checkpoint's `train_config.json` identifies `lerobot/metaworld_mt50` but records `dataset.revision: null`. The current dataset metadata revision above is therefore **not claimed as the checkpoint's training revision**.

The pinned LeRobot workflow's official integration test uses the same checkpoint and these arguments: one episode, batch size 1, synchronous environments, `metaworld-push-v3`, CUDA, `observation.image -> observation.images.camera1`, and `policy.empty_cameras=2`. The reproduced one-episode smoke process completed without an execution or audit error and saved a video. Its rollout did not solve the task; the upstream job is an execution integration test, not a success threshold.

Exact setup and execution instructions are in [reproduce.md](reproduce.md). Literal subprocesses and statuses from run `20261003Tsinglecam04` are in [commands.sh](commands.sh) and [exit-codes.tsv](exit-codes.tsv). The captured dependency and GPU records are under [environment](environment/).

## Configuration investigation

### Camera mapping and padding

The environment emits one `observation.image`; the rename processor maps it to `observation.images.camera1`. Although checkpoint metadata declares three camera feature names, `SmolVLAPolicy.prepare_images` processes only image keys present in the batch and adds the configured number of missing-camera placeholders.

Runtime hooks inspected every tensor and mask at the model boundary:

- `padded_2`: one real `[1, 3, 512, 512]` image with mask `true`, plus two all-`-1` tensors with masks `false`.
- `no_padding`: exactly one real `[1, 3, 512, 512]` image with mask `true`; no synthetic view enters the model.
- In both conditions, the real 480×480 render is resized to 512×512 and mapped from `[0, 1]` to `[-1, 1]`.

All selected model calls satisfy their camera contract. The placeholders are masked synthetic tensors, not real black images, and `empty_cameras=0` is genuine one-image inference.

### Four, six, and 32 state dimensions

The live state has four values: end-effector Cartesian x/y/z and gripper finger separation normalized to `[0, 1]`. LeRobot derives it from `raw_obs[:4]`.

The checkpoint config declares a 6D `observation.state`, but the saved normalization tensors and training environment config are 4D. At runtime, the saved 4D mean/std normalizer accepts the live state and SmolVLA then zero-pads it to `max_state_dim=32`. Hooks observed `[1, 4]` before `prepare_state` and `[1, 32]` afterward in both conditions. The 6D declaration is stale metadata, not a live observation or a 4-to-6 transform.

### Task conditioning

The evaluator obtains `"Push the puck to a goal"` from `task_description`, tokenizes it, and passes language tokens and an attention mask to the model. No numeric `task_id` is present in the model batch.

A separate fixed-observation, fixed-diffusion-noise diagnostic changed only the prompt. Relative to the correct instruction, a blank prompt changed the 50-step action chunk by up to `1.13525`; `"Open the drawer"` changed it by up to `0.90567`. Observation hashes and noise were identical. Language therefore affects actions, though this single-task check does not establish broad semantic instruction following.

## Experimental protocol

- Task: `metaworld-push-v3`; prompt: `Push the puck to a goal`.
- Seeds: exactly 1000–1009.
- One synchronous, batch-size-1 process per condition and seed.
- The only scored configuration difference: `policy.empty_cameras=2` versus `0`.
- A separate seeded-reset diagnostic was recorded before scoring for every seed. The first attempt matching its image and state SHA-256 hashes was selected, with at most five attempts; outcome and return were not selection inputs.
- Two cells required a second attempt because of a noncanonical initial render: padded seeds 1006 and 1009. Every attempt is disclosed in [selection.json](selection.json).
- Every selected padded/no-padding pair has identical initial image and 4D-state hashes.
- Scoring was offline after exact-revision download and verification.
- Latency is CUDA-synchronized wall time around action-chunk generation, excluding model loading and queued-action pops. Cold first calls and steady-state calls are reported separately.
- Ten episodes are an initial smoke benchmark; no significance claim is made.

The machine-readable protocol is [protocol.json](protocol.json).

## Results

| Metric | Two padded cameras | No padding |
| --- | ---: | ---: |
| Inference executes successfully | Yes, 10/10 | Yes, 10/10 |
| Actual visual inputs | 1 real + 2 masked placeholders | 1 real only |
| Task success rate | 70.0% | 80.0% |
| Wilson 95% interval | 39.7%–89.2% | 49.0%–94.3% |
| Successful episodes / total | 7/10 | 8/10 |
| Mean episode return | 205.667 | 200.054 |
| Mean latency, all chunk calls | 311.009 ms | 342.209 ms |
| Mean cold first-call latency | 644.425 ms | 687.948 ms |
| Mean steady-state latency | 212.945 ms | 209.233 ms |
| Runtime errors | None | None |
| Warning | Declared 6D state is stale; live/normalizer state is 4D | Same |

No-padding minus padded is `+10` percentage points in success, `-5.613` mean return, `+31.200 ms` across all calls, `+43.523 ms` for per-episode cold calls, and `-3.712 ms` at steady state. The all-call figure is outcome-confounded because failed episodes generate more chunks, and cold-start variation dominates its difference. The small steady-state difference is descriptive, not evidence of a speedup.

| Seed | Padded success | Padded return | No-padding success | No-padding return | Initial hashes match |
| ---: | :---: | ---: | :---: | ---: | :---: |
| 1000 | No | 231.725 | No | 260.496 | Yes |
| 1001 | No | 303.066 | No | 260.204 | Yes |
| 1002 | Yes | 195.637 | Yes | 213.126 | Yes |
| 1003 | Yes | 136.057 | Yes | 137.405 | Yes |
| 1004 | Yes | 196.585 | Yes | 196.195 | Yes |
| 1005 | Yes | 196.222 | Yes | 206.677 | Yes |
| 1006 | Yes | 202.234 | Yes | 202.875 | Yes |
| 1007 | Yes | 248.413 | Yes | 250.283 | Yes |
| 1008 | No | 106.902 | Yes | 32.078 | Yes |
| 1009 | Yes | 239.831 | Yes | 241.199 | Yes |

The complete aggregate is [comparison-selected.json](comparison-selected.json). The 20 selected manifests, raw audits, and replayable manifest sources are in [selected-manifests](selected-manifests/), [selected-audits](selected-audits/), and [selected-sources](selected-sources/).

## Rollout review

All 20 selected videos were inspected at five evenly spaced frames, including the first and last. Seeds 1002–1007 and 1009 succeed in both conditions with visually similar direct pushes and terminate within 0–1 recorded frames of their pair. Seeds 1000 and 1001 fail in both conditions at the 500-step horizon. Seed 1008 is the only outcome disagreement: padded runs for 500 frames without registering success, while no-padding reaches the goal in 57 frames.

There is no obvious systematic degradation from removing placeholders. One favorable discordance in ten pairs is insufficient to claim that no-padding is generally better. Detailed observations are in [video-review.md](video-review.md). Raw logs, videos, and contact sheets remain locally under `artifacts/metaworld/runs/20261003Tsinglecam04/` and are intentionally ignored by Git; selected manifests record each video's path, size, and SHA-256 digest.

## Issues and resolutions

1. The upstream lock uses multiple package indexes and was not safely reproducible as a flat requirements export. The isolated bootstrap uses upstream `uv sync --frozen` with the exact evaluation, Meta-World, SmolVLA, and test extras.
2. Checkpoint state metadata says 6D while the training environment, saved normalizer, live observation, and successful runtime are 4D before model-internal padding to 32D. This is reported as a warning and was not patched.
3. Meta-World occasionally emitted a different initial render for the same seed during separate process construction. The orchestrator now records a canonical reset before scoring and automatically selects the first exact image/state match, without consulting outcome. Padded seeds 1006 and 1009 required one retry each.
4. Scored execution now fails before reset if CUDA is unavailable. Every selected episode records the RTX 3090 Ti runtime plus `cuda:0` policy-parameter and model-input devices; no CPU rollout can enter a successful manifest.
5. Failed runs, including failures before reset, can now produce a manifest with unavailable metrics and the exact traceback. Aggregate metrics become unavailable rather than silently averaging a partial condition.

Post-run verification found the checkpoint, VLM, and dataset-metadata snapshots unchanged. The independent audit rebuilt all 20 raw manifests from preserved audits and upstream results, checked 80 model calls, verified 20 nonempty videos and 10 hash-matched pairs, exactly recomputed the full comparison, and passed with no errors in [evidence-audit.json](evidence-audit.json).

## Suitability for temporal-misalignment research

1. **Does the official checkpoint reliably complete the synchronized task?** It is functional, but high reliability is not established. The padded baseline achieved 7/10 with a 39.7%–89.2% Wilson interval. This is suitable for a technical baseline, not a strong reliability claim.
2. **Does genuine one-camera, no-padding inference work?** Yes. All 10 processes ran with exactly one real image, no placeholders, and verified CUDA execution; 8/10 succeeded without retraining or architecture changes.
3. **Does removing padding meaningfully change behavior?** It does not introduce a general failure mode. Seven pairs succeed in both, two fail in both, and seed 1008 changes from padded failure to no-padding success. That individual change is real, but this sample does not establish a systematic advantage.
4. **What is the state, and can it be aligned with images?** It is current end-effector xyz plus normalized gripper separation. LeRobot builds the image and 4D vector from the same environment step, so they can be timestamped at the observation boundary. The stale 6D declaration must not define the temporal signal.
5. **Does the checkpoint genuinely use language?** Language tokens are supplied, no task ID is supplied, and controlled prompt changes alter actions under fixed visual/state input and fixed diffusion noise. Language is an active conditioning input, though the experiment does not prove exclusive or robust language reliance.
6. **Can controlled camera–proprioception offsets be introduced without changing the policy?** Yes. A wrapper can buffer only the image, or explicitly only the state for the converse intervention, before the unchanged rename/normalization/model pipeline. Delays should be defined in environment steps and recorded at every model query. Because the policy emits 50-step action chunks, future work must distinguish observation-step offset from chunk-generation frequency.

## Final assessment

The checkpoint is technically suitable as this project's isolated single-camera Meta-World baseline. Genuine one-camera inference works, the synchronized image/state and language paths are auditable, and camera–proprioception offsets can later be injected upstream without changing the frozen policy. More preregistered paired seeds are required before treating the observed success difference as a research result. Temporal-delay injection was deliberately not implemented in this task.
