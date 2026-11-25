"""Live delayed SmolVLA episodes for the delay-estimator dataset.

Each baseline is its own rollout. The policy sees the delayed corner2 image
and the current arm position, and the action it returns is executed. A fresh
recording is not reindexed into other baselines.

Spec: docs/delay-dataset.md. Finished episodes are replaced into place, so a
restart continues from the files already written. The process stops when free
space on this filesystem falls below 120 GB.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ["HF_HOME"] = "/home/mrsd/Async_Calib_VLA/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import torch
from PIL import Image

ROOT = Path("/home/mrsd/Async_Calib_VLA")
CONFIG = ROOT / ".external/lerobot/src/lerobot/envs/metaworld_config.json"
CHECKPOINT = (
    ROOT
    / ".cache/huggingface/hub/models--lerobot--smolvla_metaworld"
    / "snapshots/cd6778d2cfa724c1bf5fc637490548e54d81dc4c"
)
OUT = ROOT / "artifacts/delay_dataset"
TASKS = (
    "assembly-v3",
    "bin-picking-v3",
    "button-press-topdown-v3",
    "button-press-topdown-wall-v3",
    "button-press-v3",
    "button-press-wall-v3",
    "coffee-button-v3",
    "coffee-pull-v3",
    "disassemble-v3",
    "door-close-v3",
    "door-lock-v3",
    "door-open-v3",
    "door-unlock-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-close-v3",
    "faucet-open-v3",
    "hammer-v3",
    "handle-press-side-v3",
    "handle-press-v3",
    "peg-insert-side-v3",
    "peg-unplug-side-v3",
    "pick-place-v3",
    "plate-slide-back-side-v3",
    "plate-slide-back-v3",
    "plate-slide-side-v3",
    "plate-slide-v3",
    "push-v3",
    "push-wall-v3",
    "reach-wall-v3",
    "sweep-into-v3",
    "sweep-v3",
    "window-close-v3",
    "window-open-v3",
)
BASELINES_MS = (0, 50, 100, 150, 200)
KS = (16, 24, 32)
POSITIONS = range(20)
SEED0 = 20000
CAMERA_PERIOD = 3
HORIZON = 500
MAX_AGE = 24
DROP_P = 1 / 500
MIN_FREE = 120 * (1024**3)
STEP_MS = 12.5
ZERO = np.zeros(4, np.float32)


def baseline_steps(ms: int) -> int:
    steps = ms / STEP_MS
    if steps != int(steps):
        raise ValueError(f"{ms} ms is not a whole number of 12.5 ms steps")
    return int(steps)


def split_for(position: int) -> str:
    if position <= 11:
        return "train"
    if position <= 15:
        return "dev"
    return "test"


def episode_path(task: str, position: int, k: int, ms: int) -> Path:
    return (
        OUT
        / split_for(position)
        / task
        / f"pos{position:02d}_k{k}_b{ms}.npz"
    )


def build_schedule(baseline: int, dropped: set[int]) -> tuple[list[int], list[int]]:
    """Capture time and stored age at each episode step.

    Arrival 0 is delivered. Later arrivals on steps 0, 3, 6, ... are skipped
    when they are in ``dropped``. Age grows by one step while a frame is held
    and returns to the baseline on an on-time arrival. The stored age is
    capped at 24 steps. The pixels stay the last delivered capture.
    """
    if 0 in dropped:
        raise ValueError("the opening frame is the baseline and is not dropped")
    captures: list[int] = []
    ages: list[int] = []
    last = 0
    for step in range(HORIZON):
        if step % CAMERA_PERIOD == 0 and step not in dropped:
            last = step
        captures.append(last - baseline)
        ages.append(min(baseline + (step - last), MAX_AGE))
    return captures, ages


def draw_drops(task: str, seed: int, k: int, baseline: int) -> set[int]:
    import zlib

    rng = np.random.default_rng(
        np.random.SeedSequence([zlib.crc32(task.encode()), seed, k, baseline])
    )
    dropped = set()
    for step in range(CAMERA_PERIOD, HORIZON, CAMERA_PERIOD):
        if rng.random() < DROP_P:
            dropped.add(step)
    return dropped


def check_schedule() -> None:
    dropped = {3}
    _captures, ages = build_schedule(16, dropped)
    if max(ages[:6]) != 21 or ages[6] != 16:
        raise RuntimeError(f"one drop did not reach 262.5 ms: {ages[:7]}")
    _captures, ages = build_schedule(16, {3, 6})
    if max(ages[:9]) != 24 or ages[9] != 16:
        raise RuntimeError(f"two drops did not reach 300 ms: {ages[:10]}")
    _captures, ages = build_schedule(0, set())
    if ages[:6] != [0, 1, 2, 0, 1, 2]:
        raise RuntimeError(f"baseline 0 hold is wrong: {ages[:6]}")


def free_bytes() -> int:
    return shutil.disk_usage(OUT).free


def resize(image: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((128, 128), Image.Resampling.BILINEAR))


def load_descriptions() -> dict[str, str]:
    import json

    descriptions = json.loads(CONFIG.read_text())["TASK_DESCRIPTIONS"]
    missing = [task for task in TASKS if task not in descriptions]
    if missing:
        raise RuntimeError(f"missing task text: {missing}")
    return {task: descriptions[task] for task in TASKS}


def load_policy():
    import metaworld  # noqa: F401  (import order after env vars)
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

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


def chunk(policy, pre, post, image, state, task: str, k: int) -> np.ndarray:
    from lerobot.envs.utils import preprocess_observation

    obs = preprocess_observation({"pixels": image, "agent_pos": np.asarray(state[:4])})
    obs["task"] = [task]
    native = policy.predict_action_chunk(pre(obs))
    actions = post(native[0, :k])
    if isinstance(actions, torch.Tensor):
        actions = actions.detach().cpu().numpy()
    return np.asarray(actions, dtype=np.float32)


def make_env(name: str):
    import metaworld

    mt1 = metaworld.MT1(name, seed=SEED0)
    env = mt1.train_classes[name](render_mode="rgb_array", camera_name="corner2")
    env.set_task(mt1.train_tasks[0])
    env.model.cam_pos[2] = [0.75, 0.075, 0.7]
    return env


def grab(env, renders: dict[int, np.ndarray], time: int, needed: set[int]) -> None:
    if time not in needed or time in renders:
        return
    frame = np.flip(env.render(), (0, 1)).copy()
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    renders[time] = np.ascontiguousarray(frame)


def rollout(policy, pre, post, env, task: str, text: str, position: int, k: int, ms: int):
    baseline = baseline_steps(ms)
    seed = SEED0 + position
    dropped = draw_drops(task, seed, k, baseline)
    captures, ages = build_schedule(baseline, dropped)
    needed = set(captures)

    env._freeze_rand_vec = False
    env.seeded_rand_vec = True
    env.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    obs, _info = env.reset()
    policy.reset()
    renders: dict[int, np.ndarray] = {}
    grab(env, renders, -baseline, needed)
    for time in range(-baseline, 0):
        obs, _reward, _terminated, _truncated, _info = env.step(ZERO)
        grab(env, renders, time + 1, needed)
    env.curr_path_length = 0

    images: list[np.ndarray] = []
    states: list[np.ndarray] = []
    actions_out: list[np.ndarray] = []
    age_out: list[int] = []
    success = False
    planned: np.ndarray | None = None
    with torch.inference_mode():
        for step in range(HORIZON):
            grab(env, renders, step, needed)
            delivered = renders[captures[step]]
            state = np.asarray(obs[:4], dtype=np.float32)
            if step % k == 0:
                planned = chunk(policy, pre, post, delivered, state, text, k)
            action = np.asarray(planned[step % k], dtype=np.float32)
            images.append(resize(delivered))
            states.append(state)
            actions_out.append(action)
            age_out.append(ages[step])
            obs, _reward, _terminated, truncated, info = env.step(action)
            success = bool(info.get("success", 0))
            if step + 1 < HORIZON:
                grab(env, renders, step + 1, needed)
            if success or truncated:
                break
    return {
        "image": np.stack(images).astype(np.uint8),
        "state": np.stack(states).astype(np.float32),
        "action": np.stack(actions_out).astype(np.float32),
        "age": np.asarray(age_out, dtype=np.int16),
        "success": np.bool_(success),
        "task": np.str_(task),
        "position": np.int16(position),
        "seed": np.int32(seed),
        "k": np.int16(k),
        "baseline_ms": np.int16(ms),
        "baseline_steps": np.int16(baseline),
        "dropped_arrivals": np.asarray(sorted(dropped), dtype=np.int16),
    }


def save_episode(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(partial, **record)
    os.replace(partial, path)


def main() -> None:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="write one missing episode and exit")
    parser.add_argument("--check", action="store_true", help="check the age schedule and exit")
    args = parser.parse_args()
    check_schedule()
    if args.check:
        print("schedule ok", flush=True)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "collect.pid").write_text(str(os.getpid()))
    texts = load_descriptions()
    policy, pre, post = load_policy()
    written = 0
    for task in TASKS:
        env = make_env(task)
        try:
            for position in POSITIONS:
                for k in KS:
                    for ms in BASELINES_MS:
                        path = episode_path(task, position, k, ms)
                        if path.exists() and path.stat().st_size > 0:
                            continue
                        if free_bytes() < MIN_FREE:
                            print(
                                f"stop free={free_bytes() / 1024**3:.1f}GiB below 120GiB",
                                flush=True,
                            )
                            return
                        record = rollout(
                            policy, pre, post, env, task, texts[task], position, k, ms
                        )
                        save_episode(path, record)
                        written += 1
                        print(
                            f"{task} pos={position:02d} k={k} b={ms} "
                            f"steps={len(record['age'])} success={bool(record['success'])}",
                            flush=True,
                        )
                        if args.once:
                            return
        finally:
            env.close()
    print(f"done wrote={written}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
