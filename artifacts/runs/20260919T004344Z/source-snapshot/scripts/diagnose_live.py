#!/usr/bin/env python3
"""Validate one live EGL observation through the released model and processors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import make_env_pre_post_processors, preprocess_observation
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION
from lerobot_env_fixed_lag.config import FixedLagLiberoEnvConfig
from lerobot_env_fixed_lag.diagnostics import validate_processed_tensors
from lerobot_env_fixed_lag.protocol import RENAME_MAP


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_text())
    checkpoint = Path(inputs["checkpoint"]["path"])

    checkpoint_config = json.loads((checkpoint / "config.json").read_text())
    if checkpoint_config.get("n_action_steps") != 50:
        raise RuntimeError("released checkpoint n_action_steps is not the required default 50")
    policy_metadata = {
        key: tuple(value["shape"])
        for key, value in checkpoint_config["input_features"].items()
    }
    normalizer_state = load_file(
        checkpoint / "policy_preprocessor_step_5_normalizer_processor.safetensors"
    )["observation.state.mean"]

    env_config = FixedLagLiberoEnvConfig(
        task="libero_spatial",
        task_ids=[0],
        visual_lag_steps=0,
        fps=20,
        episode_length=280,
        hard_reset=True,
        init_states=True,
        control_mode="relative",
        observation_height=360,
        observation_width=360,
    )
    vector_env = env_config.create_envs(n_envs=1, use_async_envs=False)["libero_spatial"][0]
    try:
        raw_observation, raw_info = vector_env.reset(seed=[1000])
        processed = preprocess_observation(raw_observation)
        processed["task"] = list(vector_env.call("task_description"))
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_config,
            policy_cfg=PreTrainedConfig.from_pretrained(checkpoint),
        )
        processed = env_preprocessor(processed)
        report = validate_processed_tensors(
            processed,
            policy_input_metadata=policy_metadata,
            normalizer_state_shape=tuple(normalizer_state.shape),
        )

        policy_config = PreTrainedConfig.from_pretrained(checkpoint)
        policy_config.pretrained_path = checkpoint
        policy = make_policy(cfg=policy_config, env_cfg=env_config, rename_map=RENAME_MAP)
        policy.eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_config,
            pretrained_path=checkpoint,
            preprocessor_overrides={
                "device_processor": {"device": str(policy.config.device)},
                "rename_observations_processor": {"rename_map": RENAME_MAP},
            },
        )
        model_input = preprocessor(processed)
        with torch.inference_mode():
            action = policy.select_action(model_input)
        action = postprocessor(action)
        action = env_postprocessor({ACTION: action})[ACTION]
        if tuple(action.shape) != (1, 7):
            raise RuntimeError(f"released policy produced unexpected action shape {tuple(action.shape)}")

        report.update(
            {
                "policy_class": type(policy).__name__,
                "policy_device": str(policy.config.device),
                "policy_action_shape": list(action.shape),
                "policy_preprocessor_accepted_actual_state": True,
                "raw_wrapper_info": {
                    key: value.tolist() if hasattr(value, "tolist") else value
                    for key, value in raw_info.items()
                    if key.startswith("visual_") or key.startswith("proprio_")
                },
                "checkpoint_revision": inputs["checkpoint"]["resolved_revision"],
                "base_model_revision": inputs["base_model"]["resolved_revision"],
                "weights_modified": False,
            }
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        vector_env.close()


if __name__ == "__main__":
    main()
