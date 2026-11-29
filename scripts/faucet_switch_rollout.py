"""Matched schedule rollouts and single-command interventions."""

import random
from collections import deque
from copy import deepcopy

import mujoco
import numpy as np
import torch
from faucet_switch import ENCODER, OUT, SOURCE, SWITCHES, TEST, read

from lerobot_metaworld_baseline.audit import hash_array
from lerobot_metaworld_delay.estimator_data import MAX_DELAY, K, save_json
from lerobot_metaworld_delay.estimator_training import (
    OnlineEstimator,
    load_model,
    visual_encoder,
)


def alternatives(ctl, image, states, shifts):
    # Counterfactual calls start from the same queue and RNG state as the actual query.
    original = ctl.policy._queues
    chunks = {}
    try:
        for name, shift in shifts.items():
            ctl.policy._queues = deepcopy(original)
            with torch.random.fork_rng(devices=[0]):
                chunks[name] = ctl.chunk(image, states[-1 - shift], shift).copy()
    finally:
        ctl.policy._queues = original
    return chunks


class FaucetStart:
    """Restore the same MuJoCo integration state, task geometry and camera for each arm."""

    def __init__(self, ctl, seed):
        random.seed(seed)
        np.random.seed(seed)
        # Keep one EGL context active for the full worker lifetime.
        obs, _ = ctl.env.reset(seed=seed)
        self.env = ctl.env
        env = self.env._env
        self.agent_pos = obs["agent_pos"].copy()
        self.data = mujoco.MjData(env.model)
        mujoco.mj_copyData(self.data, env.model, env.data)
        self.body_pos = env.model.body_pos.copy()
        self.site_pos = env.model.site_pos.copy()
        # Meta-World mutates these fields when stepping and automatically resetting.
        self.fields = {
            name: deepcopy(getattr(env, name))
            for name in (
                "curr_path_length",
                "_prev_obs",
                "_last_stable_obs",
                "_last_rand_vec",
                "_target_pos",
                "obj_init_pos",
                "init_tcp",
                "reachCompleted",
                "maxPullDist",
                "_did_see_sim_exception",
                "np_random",
            )
        }
        self.pixels = obs["pixels"].copy()
        self.frames = {}

    def restore(self):
        env = self.env._env
        env.model.body_pos[:] = self.body_pos
        env.model.site_pos[:] = self.site_pos
        for name, value in self.fields.items():
            setattr(env, name, deepcopy(value))
        mujoco.mj_copyData(env.data, env.model, self.data)
        return {"pixels": self.pixels.copy(), "agent_pos": self.agent_pos.copy()}

    def paired_frame(self, step, pixels):
        # The GPU renderer can vary pixels on repeat draws of the same physical pose.
        # Reuse its first draw only for an exact match of time and scene transforms.
        data = self.env._env.data
        pose = np.concatenate(
            [
                x.ravel()
                for x in (
                    data.geom_xpos,
                    data.geom_xmat,
                    data.site_xpos,
                    data.site_xmat,
                    data.cam_xpos,
                    data.cam_xmat,
                    data.light_xpos,
                    data.light_xdir,
                )
            ]
        )
        return self.frames.setdefault((step, pose.tobytes()), pixels)


@torch.inference_mode()
def rollout(ctl, estimate, fixed, seed, before, after, arm, start):
    switch = None if before == after else SWITCHES[str(seed)]
    first = None if switch is None else ((switch + K - 1) // K) * K
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs = start.restore()
    ctl.policy.reset()
    images = deque(maxlen=MAX_DELAY + 1)
    states, actions, queries = [], [], []
    probe = None
    initial_hash = hash_array(obs["pixels"])
    min_camera_std = float("inf")
    for t in range(500):
        # Both scheduled ages and the query cadence are multiples of K.
        frame = obs["pixels"]
        if t % K == 0:
            frame = start.paired_frame(t, frame)
        images.append(frame)
        states.append(obs["agent_pos"].copy())
        if t % K == 0:
            age = min(t, after if switch is not None and t >= switch else before)
            image = images[-1 - age]
            camera_std = float(image[::8, ::8].std())
            if camera_std < 10:
                raise RuntimeError(
                    f"Invalid faucet camera frame at seed {seed}, step {t}: std {camera_std}"
                )
            min_camera_std = min(min_camera_std, camera_std)
            shift = age
            if arm == "matcher":
                shift, _ = estimate(image, states, actions)
            elif arm == "fixed":
                shift = min(t, fixed)
            branches = None
            if t == first and (arm == "oracle" or arm.startswith("probe-")):
                learned, _ = estimate(image, states, actions)
                shifts = {"fixed": min(t, fixed), "matcher": learned, "oracle": age}
                branches = alternatives(ctl, image, states, shifts)
                probe = {
                    "step": t,
                    "image_hash": hash_array(image),
                    "states_hash": hash_array(states),
                    "actions_hash": hash_array(actions),
                    "shifts": shifts,
                    "first_commands": {
                        key: value[0].tolist() for key, value in branches.items()
                    },
                    "chunk_hashes": {
                        key: hash_array(value) for key, value in branches.items()
                    },
                }
            chunk = ctl.chunk(image, states[-1 - shift], shift)
            if branches is not None:
                np.testing.assert_array_equal(chunk, branches["oracle"])
                if arm.startswith("probe-"):
                    chunk[0] = branches[arm.removeprefix("probe-")][0]
            assert 0 <= shift <= min(t, MAX_DELAY)
            queries.append({"step": t, "age": age, "shift": shift})
        action = chunk[t % K].copy()
        actions.append(action)
        obs, _, term, trunc, info = ctl.env.step(action)
        if term or trunc:
            break
    return {
        "seed": seed,
        "before": before,
        "after": after,
        "switch": switch,
        "arm": arm,
        "fixed": fixed,
        "initial_hash": initial_hash,
        "min_camera_std": min_camera_std,
        "steps": len(actions),
        "queries": queries,
        "probe": probe,
        "success": bool(info["is_success"]),
    }


def test_worker(ctl, worker):
    fixed = read(OUT / "selection.json")["offset"]
    estimate = OnlineEstimator(
        visual_encoder(ENCODER), *load_model(SOURCE, "matcher", ENCODER)
    )
    for seed in list(TEST)[worker::3]:
        start = FaucetStart(ctl, seed)
        for before, after in ((16, 16), (32, 32), (16, 32), (32, 16)):
            arms = ["oracle", "fixed", "matcher"]
            if before != after:
                arms += ["probe-fixed", "probe-matcher"]
            for arm in arms:
                path = OUT / "test" / f"{seed}-{before}-{after}-{arm}.json"
                if path.exists():
                    row = read(path)
                    assert (seed, before, after, arm, fixed) == tuple(
                        row[k] for k in ("seed", "before", "after", "arm", "fixed")
                    )
                else:
                    row = rollout(ctl, estimate, fixed, seed, before, after, arm, start)
                    save_json(path, row)
                    print(
                        seed,
                        before,
                        after,
                        arm,
                        row["success"],
                        row["steps"],
                        flush=True,
                    )
                if arm == "oracle":
                    reference = row
                else:
                    assert row["initial_hash"] == reference["initial_hash"]
                if arm.startswith("probe-"):
                    assert row["probe"] == reference["probe"], (
                        "prefix or policy noise mismatch"
                    )
                    if row["probe"] is None:
                        assert (row["success"], row["steps"]) == (
                            reference["success"],
                            reference["steps"],
                        )
