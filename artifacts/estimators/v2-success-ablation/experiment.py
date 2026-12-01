"""Paired closed-loop task success for the ablated delay estimators on six delay-sensitive tasks.

Six controllers drive frozen SmolVLA with the same delayed camera, start state and policy noise:
no correction, a fixed 100 ms shift, the true-age oracle, and three learned estimators (original
stack, bidirectional history + M0, bidirectional history + M6). Door and window tasks use models
trained without the door and window families.

Run from v2-success-ablation with PYTHONPATH=../../../src:../../../scripts:
    python experiment.py prepare
    python experiment.py smoke --task TASK     (one task per process)
    python experiment.py run --task TASK       (one task per process)
Each process creates exactly one environment. Replacing a MetaWorld environment inside a process
can leave the new renderer returning one frozen frame (found while testing this harness).
"""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import zlib

import numpy as np
from delay_estimators import ROOT, Controller
from lerobot_metaworld_baseline.runner import build_runtime_environment
from lerobot_metaworld_delay.estimator_data import HISTORY, K, MAX_DELAY, REVISION, WEIGHTS, digest, save_json
from lerobot_metaworld_delay.protocol import seed_preflight

BASE = Path(__file__).resolve().parent
EST = ROOT / "artifacts/estimators"
V2DIR = EST / "v2-multitask"
SEEN = ["button-press-wall-v3", "button-press-topdown-v3", "push-v3"]
HELDOUT = ["window-open-v3", "window-close-v3", "door-open-v3"]
TASKS = SEEN + HELDOUT
SEEDS = list(range(47100, 47120))
BASELINES = [0, 50, 100, 150, 200]
ARMS = ["none", "fixed", "oracle", "original", "bidir-m0", "bidir-m6"]
LEARNED = {
    # arm: (checkpoint folder for all-task models, folder for held-out-family models, model kind)
    "original": (V2DIR / "scores", EST / "v2-matcher-ablation/scores/O-original", "original"),
    "bidir-m0": (EST / "v2-history-ablation/scores/bidirectional",
                 EST / "v2-matcher-ablation/scores/M0-current", "M0-current"),
    "bidir-m6": (EST / "v2-matcher-ablation/scores/M6-contextual",
                 EST / "v2-matcher-ablation/scores/M6-contextual", "M6-contextual"),
}
FIXED = 8  # 100 ms, the middle of the five collection baselines
HORIZON = 500
EXCLUDED_ATTRS = {"model", "data", "mujoco_renderer", "renderer", "viewer", "_viewers", "spec",
                  "observation_space", "action_space", "_obs_obj_max_len", "hand_init_pos"}


def read(path):
    return json.loads(Path(path).read_text())


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def schedule(task, seed, baseline_ms):
    """Same camera model as v2 collection: arrivals every 3 steps, seeded 1/500 drops."""
    baseline = baseline_ms * 2 // 25
    t = np.arange(HORIZON)
    rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(task.encode()), seed, K, baseline]))
    drop = [i for i in range(3, HORIZON, 3) if rng.random() < 1 / 500]
    arrival = (t % 3 == 0) & ~np.isin(t, drop)
    source = np.maximum.accumulate(np.where(arrival, t, 0)) - baseline
    assert max(t - source) <= MAX_DELAY
    return source, baseline, drop


def import_models():
    """run_ablation reads the v2 protocol folder from argv at import time."""
    saved = sys.argv[:]
    sys.argv[1:] = [str(V2DIR), "unused", "0"]
    sys.path.insert(0, str(EST / "v2-matcher-ablation"))
    sys.path.insert(0, str(EST / "v2-history-ablation"))
    try:
        import run_matchers
    finally:
        sys.argv = saved
    return run_matchers


def best_checkpoint(folder, arm):
    runs = []
    for seed in (1729, 1730, 1731):
        history = read(folder / f"{arm}-{seed}.json")["history"]
        runs.append((min(r["dev_mae_ms"] for r in history), seed))
    dev, seed = min(runs)
    path = folder / f"{arm}-{seed}.pt"
    return dict(path=str(path), sha256=digest(path), seed=seed, dev_mae_ms=dev)


def prepare():
    checkpoints = {arm: {"seen": best_checkpoint(all_dir, "all"), "heldout": best_checkpoint(held_dir, "heldout")}
                   for arm, (all_dir, held_dir, _) in LEARNED.items()}
    audit = seed_preflight([ROOT / "results", ROOT / "artifacts"], SEEDS, exclude=BASE)
    audit.pop("protocols_checked", None)
    spec = dict(
        tasks=dict(seen=SEEN, heldout=HELDOUT), seeds=SEEDS, baselines_ms=BASELINES, arms=ARMS,
        fixed_steps=FIXED, checkpoints=checkpoints, kinds={a: v[2] for a, v in LEARNED.items()},
        selection="Per estimator and task group, the training seed with the lowest development MAE.",
        smolvla_revision=REVISION, smolvla_sha256=WEIGHTS, hz=80, k=K, horizon=HORIZON,
        camera="v2 collection model: idle for the baseline steps, arrivals every 3 steps, seeded 1/500 drops. "
               "Learned estimators see history from recorded step zero. The oracle uses the true frame age.",
        endpoint="First simulator success within 500 steps. Every seed counts for every baseline.",
        analysis="Success averaged over seeds and baselines per task. Paired seed bootstrap, 20000 replicates.")
    if (BASE / "protocol.json").exists():
        assert read(BASE / "protocol.json") == spec, "protocol changed after it was fixed"
    save_json(BASE / "protocol.json", spec)
    save_json(BASE / "seed-audit.json", audit)
    print(json.dumps(checkpoints, indent=1))


class Start:
    """Snapshot one reset and restore it exactly for every controller (generic FaucetStart)."""

    def __init__(self, ctl, seed):
        import mujoco
        self.mujoco = mujoco
        random.seed(seed)
        np.random.seed(seed)
        obs, _ = ctl.env.reset(seed=seed)
        self.env = ctl.env
        env = self.env._env
        self.agent_pos = obs["agent_pos"].copy()
        self.data = mujoco.MjData(env.model)
        mujoco.mj_copyData(self.data, env.model, env.data)
        self.body_pos = env.model.body_pos.copy()
        self.site_pos = env.model.site_pos.copy()
        self.fields = {}
        for name, value in vars(env).items():
            if name in EXCLUDED_ATTRS or callable(value):
                continue
            try:
                self.fields[name] = deepcopy(value)
            except Exception:
                pass
        self.pixels = obs["pixels"].copy()
        self.frames = {}

    def restore(self):
        env = self.env._env
        env.model.body_pos[:] = self.body_pos
        env.model.site_pos[:] = self.site_pos
        for name, value in self.fields.items():
            setattr(env, name, deepcopy(value))
        self.mujoco.mj_copyData(env.data, env.model, self.data)
        return {"pixels": self.pixels.copy(), "agent_pos": self.agent_pos.copy()}

    def paired_frame(self, step, pixels):
        # Reuse the first GPU draw of an exact (time, pose) so every controller sees identical pixels.
        data = self.env._env.data
        pose = np.concatenate([x.ravel() for x in (data.geom_xpos, data.geom_xmat, data.site_xpos, data.site_xmat,
                                                   data.cam_xpos, data.cam_xmat)])
        return self.frames.setdefault((step, pose.tobytes()), pixels)


class Online:
    """OnlineEstimator with the (history, valid) input of the ablation models."""

    def __init__(self, encoder, model, ck, packed):
        self.encoder, self.model, self.ck, self.packed = encoder, model, ck, packed

    def __call__(self, image, states, actions):
        import torch
        from lerobot_metaworld_delay.estimator_data import records, resize, window
        t = len(states) - 1
        first = max(0, t - HISTORY)
        rows = records(np.asarray(states[first:]), np.asarray(actions[first:]).reshape(-1, 4))
        h, mask = window(rows, len(rows) - 1)
        hist = (torch.from_numpy(h).cuda() - self.ck["mean"]) / self.ck["std"]
        hist[: max(HISTORY - t - 1, 0)] = 0
        x = self.encoder(torch.from_numpy(resize(image)[None]).cuda()).half().float()
        valid = (torch.arange(1 - HISTORY, 1, device="cuda") + t >= 0)[None]
        packed = (hist[None], valid) if self.packed else hist[None]
        scores, _ = self.model(x, packed, torch.from_numpy(mask[None]).cuda())
        return int(scores.argmax(1))


def load_estimators(spec):
    import torch
    from lerobot_metaworld_delay.estimator_models import DelayMatcher
    from lerobot_metaworld_delay.estimator_training import visual_encoder
    rm = import_models()
    encoder = visual_encoder()
    out = {}
    for arm, groups in spec["checkpoints"].items():
        kind = spec["kinds"][arm]
        for group, info in groups.items():
            assert digest(info["path"]) == info["sha256"]
            ck = torch.load(info["path"], weights_only=True)
            model = DelayMatcher() if kind == "original" else rm.build(kind)
            model.load_state_dict(ck["model"])
            model.cuda().eval().requires_grad_(False)
            out[arm, group] = Online(encoder, model, ck, packed=kind != "original")
    return out


def rollout(ctl, est, start, task, seed, baseline_ms, arm):
    import torch
    src, warm, drops = schedule(task, seed, baseline_ms)
    needed = set(int(s) for s in src[::K])
    obs = start.restore()
    env = ctl.env._env
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ctl.policy.reset()
    state = obs["agent_pos"].copy()
    states, actions, frames = [], [], {}
    zero = np.zeros(4, np.float32)

    def render(t):
        pixels = obs["pixels"] if t == -warm else ctl.env.render().copy()
        return start.paired_frame(t, pixels)

    for t in range(-warm, 0):
        states.append(state.copy())
        actions.append(zero)
        if t in needed:
            frames[t] = render(t)
        raw, _, done, truncated, info = env.step(zero)
        assert not (done or truncated or info.get("success", False))
        state = raw[:4].copy()
    env.curr_path_length = 0
    scene = array_hash(np.r_[env.data.qpos, env.data.qvel, env.model.body_pos.flatten(), env.model.site_pos.flatten()])
    queries, chunks, success = [], [], False
    repeated, previous = 0, None  # a new capture time that returns byte-identical pixels
    began = time.perf_counter()
    with torch.inference_mode():
        for t in range(HORIZON):
            states.append(state.copy())
            if t in needed:
                frames[t] = render(t)
            if t % K == 0:
                frame = frames.pop(int(src[t])) if t + K >= HORIZON or src[t + K] != src[t] else frames[int(src[t])]
                age = int(t - src[t])
                if arm == "none":
                    shift = 0
                elif arm == "fixed":
                    shift = min(len(actions), FIXED)
                elif arm == "oracle":
                    shift = age
                else:
                    shift = est(frame, states[warm:], actions[warm:])
                assert 0 <= shift <= min(MAX_DELAY, len(actions))
                chunk = ctl.chunk(frame, states[-1 - shift], shift)
                current = (int(src[t]), array_hash(frame))
                if previous is not None and previous[0] != current[0] and previous[1] == current[1]:
                    repeated += 1
                previous = current
                queries.append([t, age, shift])
                chunks.append(array_hash(chunk))
            action = chunk[t % K].copy()
            actions.append(action)
            raw, _, done, truncated, info = env.step(action)
            state = raw[:4].copy()
            success = bool(info.get("success", False))
            if success or done or truncated:
                break
    return dict(task=task, seed=seed, baseline_ms=baseline_ms, arm=arm, success=success, steps=t + 1,
                initial_scene=scene, drops=drops, queries=queries, repeated_frames=repeated,
                chunks_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest(),
                seconds=round(time.perf_counter() - began, 2))


_CONTROLLERS = []


def make_controller(task):
    assert not _CONTROLLERS, "one environment per process: start a new process for each task"
    _CONTROLLERS.append(task)
    policy = Path(os.environ["HF_HOME"]) / "hub/models--lerobot--smolvla_metaworld/snapshots" / REVISION
    return Controller(policy, task)


def setup():
    os.environ.update(build_runtime_environment(ROOT / ".worktrees/metaworld-single-camera", offline=True))
    import torch
    torch.set_num_threads(2)
    spec = read(BASE / "protocol.json")
    return spec, load_estimators(spec)


def smoke(task):
    """Oracle twice must match exactly, all arms must share one start, and no frame may freeze."""
    spec, estimators = setup()
    seed = SEEDS[0]
    group = "heldout" if task in HELDOUT else "seen"
    ctl = make_controller(task)
    try:
        start = Start(ctl, seed)
        first = rollout(ctl, None, start, task, seed, 100, "oracle")
        again = rollout(ctl, None, start, task, seed, 100, "oracle")
        keys = ("success", "steps", "initial_scene", "queries", "chunks_sha256")
        assert all(first[k] == again[k] for k in keys), (task, {k: (first[k], again[k]) for k in keys if first[k] != again[k]})
        rows = [first] + [rollout(ctl, estimators.get((arm, group)), start, task, seed, 100, arm)
                          for arm in ARMS if arm != "oracle"]
        assert len({r["initial_scene"] for r in rows}) == 1, task
        assert all(r["repeated_frames"] == 0 for r in rows), {r["arm"]: r["repeated_frames"] for r in rows}
        print(task, {r["arm"]: (r["success"], r["steps"], r["seconds"]) for r in rows}, flush=True)
    finally:
        ctl.env.close()


def run(task):
    spec, estimators = setup()
    stamp = digest(BASE / "protocol.json")
    group = "heldout" if task in HELDOUT else "seen"
    out = BASE / "episodes"
    out.mkdir(exist_ok=True)
    ctl = make_controller(task)
    try:
        for seed in SEEDS:
            start = Start(ctl, seed)
            for baseline in BASELINES:
                start.frames.clear()
                for arm in ARMS:
                    path = out / f"{task}-{seed}-{baseline}-{arm}.json"
                    if path.exists():
                        assert read(path)["protocol_sha256"] == stamp
                        continue
                    row = rollout(ctl, estimators.get((arm, group)), start, task, seed, baseline, arm)
                    save_json(path, dict(**row, protocol_sha256=stamp))
            print("finished", task, seed, flush=True)
    finally:
        ctl.env.close()
        for arm, groups in spec["checkpoints"].items():
            for info in groups.values():
                assert digest(info["path"]) == info["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "smoke", "run"])
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "smoke":
        smoke(args.task)
    else:
        with (BASE / f"run-{args.task}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.task)
