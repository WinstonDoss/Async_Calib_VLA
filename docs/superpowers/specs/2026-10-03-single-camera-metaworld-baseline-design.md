# Single-Camera SmolVLA Meta-World Baseline Design

## Goal

Establish a reproducible synchronized Meta-World baseline for the released
`lerobot/smolvla_metaworld` checkpoint, compare its official two-placeholder
camera configuration with genuine one-camera inference, and preserve enough
runtime evidence to assess whether it is suitable for later temporal-alignment
research.

## Runtime and isolation

Use a separate `idl-vla-metaworld` Conda environment and a project-local
LeRobot checkout. Do not install Meta-World into `idl-vla`, change the existing
LIBERO plugin, or modify pretrained weights. Pin LeRobot
`5aa74557f84c54d4b458f8b9643c5aa2982acfed`, checkpoint
`cd6778d2cfa724c1bf5fc637490548e54d81dc4c`, SmolVLM
`7b375e1b73b11138ff12fe22c8f2822d8fe03467`, Meta-World `3.0.0`, and dataset
metadata `b46a1c185a2368660650a82ac5a5083a56722f48`. The dataset revision is
provenance-only because the checkpoint's training configuration records no
dataset revision.

## Evaluation design

Reproduce the literal official one-episode padded-camera integration test
first. Then run seeds 1000 through 1009 as independent one-episode upstream
evaluations for each condition. Each process gets the same environment seed
and global policy seed, preventing one episode's early termination from
changing later episodes' diffusion noise. The only condition-dependent policy
argument is `empty_cameras`: 2 for `padded_2`, 0 for `no_padding`.

A project-owned audited entry point wraps upstream construction and runtime
methods without changing returned observations, actions, rewards, or reset
behavior. It records explicit reset seeds and initial observation hashes,
processed state and camera shapes, actual image masks/ranges passed into the
model, prompt metadata, action-chunk generation latency, and warnings/errors.
Latency uses synchronized wall time around real `_get_action_chunk` calls and
excludes action-queue pops.

The padded condition must contain one real image plus two masked `-1` image
tensors. The no-padding condition must contain exactly one real image and no
synthetic view. Live Meta-World state and saved normalizer statistics must be
4D; SmolVLA then pads that state to 32D internally. The checkpoint's declared
6D state is reported as stale metadata.

## Evidence and failure behavior

Raw runs live under `artifacts/metaworld/runs/<timestamp>`. Compact protocol,
source/input provenance, exact commands, episode manifests, comparison JSON,
and a final report live under `results/single_camera_metaworld/`. Checkpoints,
caches, full logs, contact sheets, and videos remain ignored local artifacts.

If no-padding fails, preserve the exact audited error and mark unsupported
metrics unavailable; do not change the model to force success. Paired initial
image and state hashes must match or the comparison is invalid. Report success,
return, latency, paired per-seed results, Wilson intervals, and qualitative
video observations without statistical-significance claims at ten episodes.

Run a separate fixed-observation, fixed-noise diagnostic with correct, blank,
and wrong prompts. This establishes whether language changes actions without
contaminating scored rollouts. The final report answers all requested
suitability questions and distinguishes technical compatibility from
statistical reliability.
