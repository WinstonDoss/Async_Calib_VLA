"""Collect, train, score and pilot hidden camera-delay estimators."""

import argparse
import fcntl
import json
import os
import random
import shutil
from collections import deque
from pathlib import Path

import numpy as np

from lerobot_metaworld_baseline.runner import build_runtime_environment
from lerobot_metaworld_delay.estimator_data import (
    ENCODERS,
    MAX_DELAY,
    PROTOCOLS,
    REVISION,
    SPLITS,
    TASK,
    WEIGHTS,
    K,
    digest,
    resize,
    save_atomic,
    save_json,
)

ROOT = Path(__file__).resolve().parents[1]


class Controller:
    def __init__(self, checkpoint, task=TASK, raw_frames=False):
        # raw_frames: record full-resolution frames when collecting (schema 2).
        self.raw_frames = raw_frames
        from lerobot.envs.metaworld import MetaworldEnv
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.weights = checkpoint / "model.safetensors"
        if digest(self.weights) != WEIGHTS:
            raise ValueError("unexpected SmolVLA checkpoint")
        self.env = MetaworldEnv(task, obs_type="pixels_agent_pos")
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, local_files_only=True)
        self.policy.config.empty_cameras = 0
        self.policy.config.n_action_steps = K
        self.policy.eval().requires_grad_(False).to("cuda")
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": "cuda"},
                "rename_observations_processor": {
                    "rename_map": {"observation.image": "observation.images.camera1"}
                },
            },
        )
        assert not self.policy.training and not any(
            p.requires_grad for p in self.policy.parameters()
        )

    def chunk(self, image, state, shift):
        from lerobot.envs import preprocess_observation

        from lerobot_metaworld_delay.shift import shift_chunk

        obs = preprocess_observation({"pixels": image[None], "agent_pos": state[None]})
        obs["task"] = [self.env.task_description]
        native = self.policy.predict_action_chunk(self.pre(obs))
        assert (
            native.shape == (1, 50, 4) and not native.requires_grad and shift + K <= 50
        )
        aligned = shift_chunk(native, shift)[0, :K]
        assert aligned.equal(native[0, shift : shift + K])
        return self.post(aligned).cpu().numpy()

    def record(self, image):
        return image.copy() if self.raw_frames else resize(image)

    def episode(self, seed, delay=0, condition="sync", estimate=None, collect=False):
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        obs, _ = self.env.reset(seed=seed)
        self.policy.reset()
        images = deque(maxlen=MAX_DELAY + 1)
        frames, states, actions, queries = [], [], [], []
        with torch.inference_mode():
            for t in range(500):
                states.append(obs["agent_pos"].copy())
                images.append(obs["pixels"])
                if collect:
                    frames.append(self.record(images[-1]))
                if t % K == 0:
                    age = min(t, delay)
                    received = images[-1 - age]
                    shift = age if condition == "oracle" else 0
                    audit = {}
                    if estimate is not None:
                        shift, audit = estimate(received, states, actions)
                    assert 0 <= shift <= min(MAX_DELAY, t)
                    source = t - shift
                    chunk = self.chunk(received, states[source], shift)
                    queries.append(
                        dict(
                            step=t,
                            age=age,
                            shift=shift,
                            state_index=source,
                            chunk_start=shift,
                            **audit,
                        )
                    )
                action = chunk[t % K].copy()
                actions.append(action.copy())
                obs, _, term, trunc, info = self.env.step(action)
                if term or trunc:
                    break
        states.append(obs["agent_pos"].copy())
        if collect:
            frames.append(self.record(obs["pixels"]))
        result = {
            "seed": seed,
            "steps": len(actions),
            "success": bool(info["is_success"]),
            "condition": condition,
            "delay": delay,
            "queries": queries,
        }
        return result, (np.asarray(frames), np.array(states), np.array(actions))


def collect(controller, out, limit, frames="128"):
    protocol = PROTOCOLS[frames]
    manifest_path = out / "dataset.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"protocol": protocol, "episodes": {}}
    )
    if manifest["protocol"] != protocol:
        raise ValueError("dataset protocol mismatch")
    for split, seeds in SPLITS.items():
        for seed in seeds:
            path = out / "episodes" / f"{seed}.npz"
            if str(seed) in manifest["episodes"]:
                if digest(path) != manifest["episodes"][str(seed)]["sha256"]:
                    raise ValueError(f"shard integrity failure: {path}")
                continue
            if limit and len(manifest["episodes"]) >= limit:
                return
            row, (rgb, state, action) = controller.episode(seed, collect=True)
            assert len(rgb) == len(state) == len(action) + 1
            save_atomic(
                path,
                lambda f, rgb=rgb, state=state, action=action: np.savez_compressed(
                    f, rgb=rgb, state=state, action=action
                ),
            )
            row.pop("queries")
            manifest["episodes"][str(seed)] = dict(
                **row, split=split, sha256=digest(path)
            )
            save_json(manifest_path, manifest)
            if len(manifest["episodes"]) == 1:
                projected = path.stat().st_size / len(rgb) * 501 * 160
                free = shutil.disk_usage(out).free
                print(
                    f"Projected compressed shard storage at horizon: {projected / 2**30:.2f} GiB; free {free / 2**30:.2f} GiB"
                )
                if projected + 5 * 2**30 > free:
                    raise RuntimeError(
                        "insufficient storage for projected dataset and feature cache"
                    )
            print(split, seed, row["steps"], row["success"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "train", "evaluate", "pilot"])
    parser.add_argument(
        "--out",
        type=Path,
        help="dataset and checkpoint directory; default artifacts/estimators/v1, or "
        "artifacts/estimators/v2-raw with --frames raw or a raw-frame encoder",
    )
    parser.add_argument(
        "--encoder",
        choices=list(ENCODERS),
        default="resnet18",
        help="image encoder for train, evaluate and pilot (siglip-mw needs raw frames)",
    )
    parser.add_argument(
        "--frames",
        choices=list(PROTOCOLS),
        default="128",
        help="collect: store 128 x 128 frames (schema 1) or raw 480 x 480 (schema 2)",
    )
    parser.add_argument(
        "--runtime-root", type=Path, default=ROOT / ".worktrees/metaworld-single-camera"
    )
    parser.add_argument(
        "--limit", type=int, help="stop collection after this many total shards"
    )
    args = parser.parse_args()
    if args.out is None:
        raw = args.frames == "raw" or ENCODERS[args.encoder]["raw_frames"]
        args.out = ROOT / "artifacts/estimators" / ("v2-raw" if raw else "v1")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another stage is running in {args.out}") from exc
        run(args)


def run(args):
    os.environ.update(build_runtime_environment(args.runtime_root, offline=True))
    import torch

    torch.set_num_threads(2)
    if args.command in ("train", "evaluate"):
        from lerobot_metaworld_delay.estimator_training import evaluate, train

        (train if args.command == "train" else evaluate)(args.out, args.encoder)
        return
    checkpoint = (
        Path(os.environ["HF_HOME"])
        / "hub/models--lerobot--smolvla_metaworld/snapshots"
        / REVISION
    )
    controller = Controller(checkpoint, raw_frames=args.frames == "raw")
    try:
        if args.command == "collect":
            collect(controller, args.out, args.limit, args.frames)
        else:
            from lerobot_metaworld_delay.estimator_training import pilot

            pilot(controller, args.out, args.encoder)
    finally:
        controller.env.close()
        assert digest(controller.weights) == WEIGHTS


if __name__ == "__main__":
    main()
