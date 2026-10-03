# Single-camera SmolVLA on Meta-World

## Outcome

The released `lerobot/smolvla_metaworld` checkpoint runs unchanged on `metaworld-push-v3` with both the official two-placeholder configuration and genuine one-camera inference. In 10 strictly paired synchronized episodes, the official padded configuration succeeded in **7/10 (70%)** and no-padding succeeded in **9/10 (90%)**. This validates technical compatibility, not a statistically reliable performance advantage: the sample is small, the Wilson intervals are wide, and selected retries were required to enforce exact initial-image pairing.

No checkpoint weight, model architecture, or LIBERO experiment was modified. Meta-World ran in a separate `idl-vla-metaworld` environment, and each scored episode ran in its own process with frozen weights and offline Hub access.

## Reproducible setup

| Component | Pin / version |
| --- | --- |
| LeRobot source | `5aa74557f84c54d4b458f8b9643c5aa2982acfed` (`0.6.2`) |
| SmolVLA checkpoint | `lerobot/smolvla_metaworld@cd6778d2cfa724c1bf5fc637490548e54d81dc4c` |
| SmolVLM dependency | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct@7b375e1b73b11138ff12fe22c8f2822d8fe03467` |
| Dataset metadata, provenance only | `lerobot/metaworld_mt50@b46a1c185a2368660650a82ac5a5083a56722f48` |
| Simulation | Meta-World `3.0.0`, MuJoCo `3.8.1`, Gymnasium `1.3.0` |
| Runtime | Python `3.12.13`, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128` |
| Hardware | NVIDIA GeForce RTX 3090 Ti, driver `580.178.04`, 24,564 MiB |

The checkpoint's `train_config.json` identifies `lerobot/metaworld_mt50` but records `dataset.revision: null`. The current dataset metadata revision above is therefore **not claimed as the checkpoint's training revision**.

The pinned LeRobot workflow's official Meta-World integration test uses the same checkpoint and these arguments: one episode, batch size 1, synchronous environments, `metaworld-push-v3`, CUDA, `observation.image -> observation.images.camera1`, and `policy.empty_cameras=2`. The reproduced smoke process completed without a runtime error and saved a video; its single rollout did not solve the task, which is not itself a contradiction because the upstream job is an execution integration test.

Exact bootstrap, evaluation, retry, comparison, and audit commands are in [reproduce.md](reproduce.md). The literal primary-run subprocesses are in [initial-commands.sh](initial-commands.sh), and the full dependency lock observed at runtime is in [environment/pip-freeze.txt](environment/pip-freeze.txt).

## Configuration investigation

### Camera mapping and missing-camera padding

The environment emits one `observation.image`. The rename processor maps it to `observation.images.camera1`. The checkpoint metadata declares three camera feature names, but `SmolVLAPolicy.prepare_images` only processes keys actually present in the batch and optionally synthesizes missing inputs according to `empty_cameras`.

Runtime hooks inspected the tensors and masks at the model boundary:

- `padded_2`: one real `[1, 3, 512, 512]` image with mask `true`, plus two all-`-1` tensors with masks `false`. These are masked placeholders, not real black camera frames.
- `no_padding`: exactly one real `[1, 3, 512, 512]` image with mask `true`; no synthetic image enters the model.
- In both conditions, the real 480×480 render is resized to 512×512 and mapped from `[0, 1]` to `[-1, 1]`.

All 20 selected manifests satisfy the appropriate camera contract. Thus `empty_cameras=0` is genuine one-image inference rather than a configuration-only claim.

### Four, six, and 32 state dimensions

The live state is four-dimensional. LeRobot takes `raw_obs[:4]` from Meta-World:

1. end-effector Cartesian x,
2. end-effector Cartesian y,
3. end-effector Cartesian z,
4. gripper finger separation, normalized to `[0, 1]`.

The checkpoint config declares a 6D `observation.state`, but its saved normalization tensors and training environment config are 4D. At runtime the 4D state is successfully mean/std normalized using those saved 4D tensors and then zero-padded by SmolVLA to `max_state_dim=32`. Hooks observed `[1, 4]` before `prepare_state` and `[1, 32]` after it in both camera conditions. The declared 6D feature is stale metadata, not a live six-value observation and not a 4-to-6 preprocessing operation.

### Task conditioning

The evaluator obtains `"Push the puck to a goal"` from the environment's `task_description`, tokenizes it, and passes language tokens and an attention mask to the model. No numeric `task_id` is present in the model batch.

A separate fixed-observation, fixed-diffusion-noise diagnostic changed only the prompt. Compared with the correct instruction, a blank prompt changed the 50-step action chunk by up to `1.13525`, and the wrong prompt `"Open the drawer"` changed it by up to `0.90567`. Observation hashes and diffusion noise were identical across the three calls. This establishes that language affects actions; it does not prove that language is the policy's exclusive source of task information or quantify semantic instruction following across tasks.

## Experimental protocol

- Task: `metaworld-push-v3`; prompt: `Push the puck to a goal`.
- Seeds: exactly 1000–1009.
- One independent, synchronous, batch-size-1 process per condition and seed.
- The only scored configuration difference was `policy.empty_cameras=2` versus `0`.
- Every pair required exact SHA-256 equality for its initial image and 4D state.
- Scored evaluation was offline after exact-revision download and verification.
- Latency is CUDA-synchronized wall time around actual action-chunk generation. It excludes model loading and queued-action pops and is aggregated across measured model calls.
- Ten episodes are treated as an initial smoke benchmark; no statistical-significance claim is made.

The full machine-readable protocol is [protocol.json](protocol.json).

## Results

| Metric | Two padded cameras | No padding |
| --- | ---: | ---: |
| Inference executes successfully | Yes, 10/10 processes | Yes, 10/10 processes |
| Actual visual inputs | 1 real + 2 masked placeholders | 1 real only |
| Task success rate | 70.0% | 90.0% |
| Wilson 95% interval | 39.7%–89.2% | 59.6%–98.2% |
| Successful episodes / total | 7/10 | 9/10 |
| Mean episode return | 201.746 | 200.028 |
| Mean inference latency | 315.985 ms | 328.910 ms |
| Runtime errors | None | None |
| Warning | Declared 6D state is stale; live/normalizer state is 4D | Same |

No-padding minus padded is `+20` percentage points in success, `-1.717` mean return, and `+12.925 ms` mean action-chunk latency. The return difference should not be interpreted as contradicting the success difference: Meta-World terminates successful episodes early, so an early success can accumulate less reward than a 500-step failure. The latency difference is also only descriptive; episodes generated different numbers of chunks, and the sample is too small for a performance claim.

| Seed | Padded success | Padded return | No-padding success | No-padding return | Initial hashes match |
| ---: | :---: | ---: | :---: | ---: | :---: |
| 1000 | No | 198.256 | Yes | 260.175 | Yes |
| 1001 | No | 298.371 | No | 260.204 | Yes |
| 1002 | Yes | 195.627 | Yes | 213.203 | Yes |
| 1003 | Yes | 136.057 | Yes | 137.405 | Yes |
| 1004 | Yes | 196.585 | Yes | 196.195 | Yes |
| 1005 | Yes | 196.221 | Yes | 206.694 | Yes |
| 1006 | Yes | 202.195 | Yes | 202.875 | Yes |
| 1007 | Yes | 248.410 | Yes | 250.285 | Yes |
| 1008 | No | 105.887 | Yes | 32.079 | Yes |
| 1009 | Yes | 239.847 | Yes | 241.168 | Yes |

The complete aggregate is [comparison.json](comparison.json), and the 20 strict episode records are in [manifests](manifests/).

## Rollout review

All 20 selected rollout videos were inspected. Seeds 1002–1007 and 1009 succeeded in both conditions with visually similar direct pushes; paired video lengths differ by at most one frame. Seed 1001 failed in both conditions after 500 frames. The clear divergences are seeds 1000 and 1008: no-padding reaches the goal while padded runs exhaust the horizon. Seed 1000's no-padding success takes 423 frames, far slower than the usual 53–70-frame successes, indicating brittle behavior near the success boundary.

There is no obvious systematic degradation from removing placeholders. There are meaningful per-seed differences, but two favorable discordances in 10 pairs are not enough to claim that no-padding is generally better. Detailed observations and video lengths are in [video-review.md](video-review.md). Raw logs and videos remain locally under `artifacts/metaworld/runs/20261003Tsinglecam03/` and are intentionally ignored by Git.

## Issues and deviations

1. **Frozen environment export was not installable as a flat requirements file.** The upstream lock uses multiple package indexes. The bootstrap now uses upstream `uv sync --frozen` with the exact evaluation, Meta-World, SmolVLA, and test extras, preserving lock source information.
2. **A diagnostic initially tried to hash non-tensor observation metadata.** The diagnostic was narrowed to `observation.state` and `observation.images.*`; a regression test covers metadata in the observation dictionary.
3. **Checkpoint state metadata is inconsistent.** The config says 6D, while the training environment, saved normalizer, live observation, and successful runtime path are 4D before model-internal padding to 32D. The discrepancy is recorded as a warning rather than patched.
4. **The first 20-run aggregate correctly failed its strict pairing gate.** Initial image hashes differed for seeds 1000, 1004, and 1009. No hashes were ignored. Direct seeded reset diagnostics identified canonical images, original attempts were retained, and only rejected cells were rerun until each selected pair matched the canonical image and state exactly. Because retries were selected after hash observation, this introduces possible procedural selection bias. Every attempt and outcome is in [retry-selection.json](retry-selection.json).
5. **One retry launch lacked sandbox GPU access and fell back to CPU.** It was stopped before producing a scored manifest, recorded as non-scored, and rerun with verified CUDA access. No CPU rollout enters the comparison.

The post-run hash check found the checkpoint, VLM, and dataset-metadata snapshot unchanged. The independent evidence audit recomputed the aggregate and verified 20 manifests, 20 nonempty videos, 10 exact hash pairs, the official smoke run, CUDA capture, diagnostics, and immutable pins; it passed with no errors in [evidence-audit.json](evidence-audit.json).

## Suitability for temporal-misalignment research

1. **Does the official checkpoint reliably complete the synchronized task?** It is functional but high reliability is not established. The official padded condition achieved 7/10, with a 39.7%–89.2% Wilson interval. That is adequate for a technical baseline but too brittle and too small a sample for a strong reliability claim.
2. **Does genuine one-camera, no-padding inference work?** Yes. All 10 processes executed with exactly one real image and no placeholders; 9/10 succeeded without retraining or architecture changes.
3. **Does removing padding meaningfully change behavior?** It does not cause a general failure mode. Seven pairs succeed in both with near-identical timing, one fails in both, and two switch from padded failure to no-padding success. Those individual changes are real, but the study does not establish a systematic advantage.
4. **What is the state, and can it be aligned with images?** It is current end-effector xyz plus normalized gripper separation. LeRobot builds the image and this 4D vector from the same environment step, so they can be timestamped and aligned at the observation boundary. The 6D declaration should not be used as the temporal signal definition.
5. **Does the checkpoint genuinely use language?** Language tokens are supplied, no task ID is supplied, and controlled prompt changes alter actions under fixed visual/state input and fixed noise. Language is therefore an active conditioning input, though single-task evidence cannot show how semantically robust it is.
6. **Can controlled camera–proprioception offsets be introduced without changing the policy?** Yes. A wrapper can buffer only the image (or explicitly buffer the state for the converse intervention) before the unchanged rename/normalization/model pipeline. Delays should be defined in environment steps and recorded at each model query. Because the policy emits 50-step action chunks, the experiment must distinguish observation-step offset from the lower frequency at which new chunks are generated.

## Final assessment

This checkpoint is technically suitable as the project's isolated single-camera Meta-World baseline. Genuine one-camera inference works, the state and language pathways are auditable, and camera–proprioception offsets can be injected upstream without altering the frozen policy. Before using success-rate changes as research evidence, run more preregistered paired seeds and eliminate post-hash retry selection—ideally by diagnosing or controlling the intermittent noncanonical initial render at environment construction.
