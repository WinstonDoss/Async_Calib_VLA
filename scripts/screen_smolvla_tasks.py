"""Ten-episode SmolVLA screen for the delay-estimator task list.

Each MT50 task is rolled out at seeds 30000–30009 with k=24, a camera frame
every 3 steps, baseline 0, and no drops. Because 24 is a multiple of 3, every
policy query lands on a camera arrival, so the delivered image is the render
at that step. Episodes stop on success or at 500 steps. Only success is stored.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ["HF_HOME"] = "/home/mrsd/Async_Calib_VLA/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import metaworld
import numpy as np
import torch
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

ROOT = Path("/home/mrsd/Async_Calib_VLA")
CONFIG = ROOT / ".external/lerobot/src/lerobot/envs/metaworld_config.json"
CHECKPOINT = (
    ROOT
    / ".cache/huggingface/hub/models--lerobot--smolvla_metaworld"
    / "snapshots/cd6778d2cfa724c1bf5fc637490548e54d81dc4c"
)
OUT = ROOT / "artifacts/task_screen/results.jsonl"
K = 24
CAMERA_PERIOD = 3
HORIZON = 500
SEEDS = list(range(30000, 30010))
KEEP_AT = 5


def load_policy():
    policy = SmolVLAPolicy.from_pretrained(CHECKPOINT, local_files_only=True)
    policy.config.empty_cameras = 0
    policy.eval().requires_grad_(False).to("cuda")
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(CHECKPOINT),
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {
                "rename_map": {"observation.image": "observation.images.camera1"}
            },
        },
    )
    return policy, pre, post


def chunk(policy, pre, post, image, state, task):
    obs = preprocess_observation({"pixels": image, "agent_pos": np.asarray(state[:4])})
    obs["task"] = [task]
    native = policy.predict_action_chunk(pre(obs))
    actions = post(native[0, :K])
    if isinstance(actions, torch.Tensor):
        actions = actions.detach().cpu().numpy()
    return np.asarray(actions)


def make_env(name: str):
    mt1 = metaworld.MT1(name, seed=SEEDS[0])
    env = mt1.train_classes[name](render_mode="rgb_array", camera_name="corner2")
    env.set_task(mt1.train_tasks[0])
    env._freeze_rand_vec = False
    env.seeded_rand_vec = True
    env.model.cam_pos[2] = [0.75, 0.075, 0.7]
    return env


def rollout(policy, pre, post, env, task: str, seed: int) -> tuple[bool, int]:
    env.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    obs, _info = env.reset()
    policy.reset()
    success = False
    steps = 0
    actions = None
    with torch.inference_mode():
        for step in range(HORIZON):
            if step % K == 0:
                if step % CAMERA_PERIOD != 0:
                    raise RuntimeError(f"query at step {step} is not a camera arrival")
                image = np.flip(env.render(), (0, 1)).copy()
                actions = chunk(policy, pre, post, image, obs, task)
            action = np.asarray(actions[step % K], dtype=np.float32)
            obs, _reward, _terminated, truncated, info = env.step(action)
            steps = step + 1
            success = bool(info.get("success", 0))
            if success or truncated:
                break
    return success, steps


def load_done(path: Path) -> set[tuple[str, int]]:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done.add((row["task"], row["seed"]))
    return done


def main() -> None:
    if K % CAMERA_PERIOD != 0:
        raise RuntimeError("k must land on camera arrivals when the baseline is 0")
    descriptions = json.loads(CONFIG.read_text())["TASK_DESCRIPTIONS"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(OUT)
    policy, pre, post = load_policy()
    for name, task in descriptions.items():
        env = make_env(name)
        try:
            for seed in SEEDS:
                if (name, seed) in done:
                    print(f"{name} seed={seed} exists", flush=True)
                    continue
                success, steps = rollout(policy, pre, post, env, task, seed)
                row = {"task": name, "seed": seed, "steps": steps, "success": success}
                with OUT.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                print(f"{name} seed={seed} steps={steps} success={success}", flush=True)
        finally:
            env.close()
    kept = summarize(descriptions)
    print("kept", len(kept), flush=True)
    for name in kept:
        print(name, flush=True)


def summarize(descriptions: dict[str, str]) -> list[str]:
    scores: dict[str, int] = {name: 0 for name in descriptions}
    counts: dict[str, int] = {name: 0 for name in descriptions}
    for line in OUT.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        scores[row["task"]] += int(row["success"])
        counts[row["task"]] += 1
    missing = [name for name, count in counts.items() if count != len(SEEDS)]
    if missing:
        raise RuntimeError(f"incomplete screen: {missing}")
    return [name for name, score in scores.items() if score >= KEEP_AT]


if __name__ == "__main__":
    main()
