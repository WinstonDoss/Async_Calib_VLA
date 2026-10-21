#!/usr/bin/env python3
"""Run opt-in live MetaWorld and fixed-noise SmolVLA diagnostics."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from lerobot_metaworld_baseline.audit import hash_array
from lerobot_metaworld_baseline.diagnostics import fixed_noise_language_diagnostic


def _reset_and_step(seed: int):
    from lerobot.envs.metaworld import MetaworldEnv

    env = MetaworldEnv("metaworld-push-v3", obs_type="pixels_agent_pos")
    observation, reset_info = env.reset(seed=seed)
    next_observation, reward, terminated, truncated, step_info = env.step(
        np.zeros(4, dtype=np.float32)
    )
    evidence = {
        "seed": seed,
        "task_description": env.task_description,
        "effective_horizon": env._max_episode_steps,
        "initial_image_sha256": hash_array(observation["pixels"]),
        "initial_state_sha256": hash_array(observation["agent_pos"]),
        "initial_image_shape": list(observation["pixels"].shape),
        "initial_state_shape": list(observation["agent_pos"].shape),
        "next_state_shape": list(next_observation["agent_pos"].shape),
        "zero_action_step": {
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "reset_info": reset_info,
            "step_info": step_info,
        },
    }
    env.close()
    return evidence, observation


def _model_diagnostic(
    checkpoint: Path, device: str, empty_cameras: int, seed: int
) -> dict:
    import torch
    from lerobot.envs import preprocess_observation
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    env_evidence, observation = _reset_and_step(seed)
    policy = SmolVLAPolicy.from_pretrained(
        checkpoint, local_files_only=True
    )
    policy.config.empty_cameras = empty_cameras
    policy.to(device)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {
                "rename_map": {
                    "observation.image": "observation.images.camera1"
                }
            },
        },
    )

    prompts = {
        "correct": "Push the puck to a goal",
        "blank": "",
        "wrong": "Open the drawer",
    }
    batches = {}
    for name, prompt in prompts.items():
        raw = {
            key: np.expand_dims(copy.deepcopy(value), axis=0)
            for key, value in observation.items()
        }
        processed = preprocess_observation(raw)
        processed["task"] = [prompt]
        batches[name] = preprocessor(processed)

    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(
        (1, policy.config.chunk_size, policy.config.max_action_dim),
        generator=generator,
        device=device,
    )
    return {
        "environment": env_evidence,
        "condition_empty_cameras": empty_cameras,
        "prompts": prompts,
        "language_sensitivity": fixed_noise_language_diagnostic(
            policy, batches, noise
        ),
        "declared_state_shape": list(policy.config.robot_state_feature.shape),
        "max_state_dim": policy.config.max_state_dim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("env", "model"), required=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--empty-cameras", type=int, choices=(0, 2), default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "env":
        result, _ = _reset_and_step(args.seed)
    else:
        if args.checkpoint is None:
            parser.error("--checkpoint is required in model mode")
        result = _model_diagnostic(
            args.checkpoint, args.device, args.empty_cameras, args.seed
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
