#!/usr/bin/env python3
"""Closed-loop success of the age estimate against the uncorrected camera and the true age.

The camera, warmup, seeds, and cadence match scripts/collect_delay_dataset.py.
Warmup arm readings are kept, so a 200 ms baseline can fetch a state from
before step 0. Finished episodes are appended to the jsonl and skipped on
restart.
"""

from __future__ import annotations

import argparse
import json
import os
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

ROOT = Path("/home/mrsd/Async_Calib_VLA")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

import collect_delay_dataset as collect
from lerobot_metaworld_delay.control_rollout import (
    BASELINE_MS,
    CONTROLLERS,
    K,
    TASKS,
    TEST_POSITIONS,
    WIRING_POSITION,
    WIRING_TASK,
    applied_entry,
    decide,
    state_index,
    summarize_grid,
)
from lerobot_metaworld_delay.estimator_models import VisualFeatures
from lerobot_metaworld_delay.history_rows import build_tail
from lerobot_metaworld_delay.history_training import (
    WEIGHTS,
    _age_scores,
    cache_features,
    load_checkpoint,
    load_split,
    load_trained,
    signed_age_error,
)

OUT = ROOT / "artifacts/delay_control"
WINNER = ROOT / "artifacts/history_encoder/winner/model.pt"
CACHE = ROOT / "artifacts/history_encoder/features"
DATASET = ROOT / "artifacts/delay_dataset"


def signed_error() -> dict:
    model, config, stats = load_trained(WINNER)
    cache_features(DATASET, "test", CACHE, allow_test=True)
    data = load_split(DATASET, "test", CACHE)
    report = signed_age_error(model, data, stats, config)
    report["split"] = "test"
    report["note"] = "predicted minus true; negative means the guess is too young"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signed_error.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"signed {report['signed_steps']:+.3f} steps ({report['signed_ms']:+.1f} ms) "
        f"too young by >50 ms {report['too_young_50ms']}/{report['count']} "
        f"({report['too_young_50ms_rate']:.3f})",
        flush=True,
    )
    return report


def _fresh_log(baseline: int, reset_state: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    state = np.asarray(reset_state[:4], dtype=np.float32)
    return [state], [np.zeros(4, dtype=np.float32)]


def _append_transition(states: list[np.ndarray], actions: list[np.ndarray], action: np.ndarray, nxt: np.ndarray) -> None:
    actions[-1] = np.asarray(action, dtype=np.float32)
    states.append(np.asarray(nxt[:4], dtype=np.float32))
    actions.append(np.zeros(4, dtype=np.float32))


def predict_age(model, visual, stats, config, image: np.ndarray, states: list[np.ndarray], actions: list[np.ndarray]) -> int:
    state = np.stack(states)
    action = np.stack(actions)
    rows, mask = build_tail(
        state, action, stats, len(state) - 1, config.context, config.facts, config.relative
    )
    frame = torch.from_numpy(np.ascontiguousarray(image)[None]).to("cuda")
    with torch.inference_mode():
        features = visual(frame).float()
        scores = _age_scores(model(
            features,
            torch.from_numpy(rows)[None].to("cuda"),
            torch.from_numpy(mask)[None].to("cuda"),
        ))
    return int(scores.argmax(1).item())


def chunk_from(policy, pre, post, image, state, text: str, step: int, age: int, k: int):
    from lerobot.envs.utils import preprocess_observation

    shift, capped = applied_entry(step, age, k)
    obs = preprocess_observation({"pixels": image, "agent_pos": np.asarray(state[:4])})
    obs["task"] = [text]
    native = policy.predict_action_chunk(pre(obs))
    actions = post(native[0, shift : shift + k])
    if isinstance(actions, torch.Tensor):
        actions = actions.detach().cpu().numpy()
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape[0] != k:
        raise RuntimeError(f"expected {k} actions, got {actions.shape}")
    return actions, shift, capped


def rollout(policy, pre, post, env, model, visual, stats, config, task: str, text: str, position: int, controller: str, k: int = K, baseline_ms: int = BASELINE_MS) -> dict:
    baseline = collect.baseline_steps(baseline_ms)
    seed = collect.SEED0 + position
    dropped = collect.draw_drops(task, seed, k, baseline)
    captures, ages = collect.build_schedule(baseline, dropped)
    needed = set(captures)

    env._freeze_rand_vec = False
    env.seeded_rand_vec = True
    env.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    obs, _info = env.reset()
    policy.reset()
    renders: dict[int, np.ndarray] = {}
    collect.grab(env, renders, -baseline, needed)
    states, actions = _fresh_log(baseline, obs)
    for time in range(-baseline, 0):
        _append_transition(states, actions, collect.ZERO, env.step(collect.ZERO)[0])
        collect.grab(env, renders, time + 1, needed)
    env.curr_path_length = 0

    success = False
    planned: np.ndarray | None = None
    queries = []
    steps = 0
    with torch.inference_mode():
        for step in range(collect.HORIZON):
            collect.grab(env, renders, step, needed)
            delivered = renders[captures[step]]
            true_age = int(ages[step])
            if step % k == 0:
                if controller == "uncorrected":
                    age = 0
                    arm = np.asarray(obs[:4], dtype=np.float32)
                else:
                    age = true_age if controller == "oracle" else predict_age(
                        model, visual, stats, config, collect.resize(delivered), states, actions
                    )
                    arm = states[state_index(baseline, step, age)]
                planned, shift, capped = chunk_from(policy, pre, post, delivered, arm, text, step, age, k)
                queries.append({"step": step, "age": age, "true_age": true_age, "shift": shift, "capped": capped})
            action = np.asarray(planned[step % k], dtype=np.float32)
            actions[-1] = action
            obs, _reward, _terminated, truncated, info = env.step(action)
            success = bool(info.get("success", 0))
            steps = step + 1
            if success or truncated:
                break
            states.append(np.asarray(obs[:4], dtype=np.float32))
            actions.append(np.zeros(4, dtype=np.float32))
            if step + 1 < collect.HORIZON:
                collect.grab(env, renders, step + 1, needed)
    return {
        "task": task,
        "position": position,
        "controller": controller,
        "k": k,
        "baseline_ms": baseline_ms,
        "success": success,
        "steps": steps,
        "capped": any(query["capped"] for query in queries),
        "queries": queries,
    }


def _stored_success(task: str, position: int) -> bool:
    path = collect.episode_path(task, position, K, BASELINE_MS)
    with np.load(path, allow_pickle=False) as stored:
        return bool(stored["success"])


def _done(path: Path) -> set[tuple[str, int, str]]:
    if not path.exists():
        return set()
    found = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found.add((row["task"], int(row["position"]), row["controller"]))
    return found


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def run_episode(policy, pre, post, model, visual, stats, config, descriptions, task: str, position: int, controller: str, dest: Path) -> dict:
    env = collect.make_env(task)
    try:
        row = rollout(
            policy, pre, post, env, model, visual, stats, config,
            task, descriptions[task], position, controller,
        )
    finally:
        env.close()
    if controller == "uncorrected":
        stored = _stored_success(task, position)
        row["stored_success"] = stored
        row["matches_stored"] = bool(stored) == bool(row["success"])
    _append(dest, row)
    print(
        f"{task} pos {position} {controller} success={row['success']} steps={row['steps']}",
        flush=True,
    )
    return row


def rollouts(wiring_only: bool = False) -> None:
    descriptions = collect.load_descriptions()
    policy, pre, post = collect.load_policy()
    model, config, stats = load_trained(WINNER)
    model.eval()
    visual = VisualFeatures(WEIGHTS).to("cuda").eval()
    dest = OUT / "episodes.jsonl"
    done = _done(dest)
    cells = [(WIRING_TASK, WIRING_POSITION)]
    if not wiring_only:
        cells = [(WIRING_TASK, WIRING_POSITION)] + [
            (task, position) for task in TASKS for position in TEST_POSITIONS
        ]
    if dest.exists():
        for line in dest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row["task"] == WIRING_TASK
                and int(row["position"]) == WIRING_POSITION
                and row["controller"] == "uncorrected"
                and not row.get("matches_stored", False)
            ):
                raise SystemExit("wiring check already failed; not starting the held-out rollouts")
    for task, position in cells:
        for controller in CONTROLLERS:
            if (task, position, controller) in done:
                continue
            row = run_episode(
                policy, pre, post, model, visual, stats, config, descriptions,
                task, position, controller, dest,
            )
            if task == WIRING_TASK and position == WIRING_POSITION and controller == "uncorrected":
                if not row["matches_stored"]:
                    raise SystemExit(
                        f"wiring check failed: uncorrected success {row['success']} "
                        f"does not match the stored episode ({row['stored_success']})"
                    )
    expected = len(TASKS) * len(TEST_POSITIONS) * len(CONTROLLERS)
    finished = _done(dest)
    held_out = {
        key for key in finished if key[0] in TASKS and key[1] in TEST_POSITIONS
    }
    if len(held_out) == expected:
        write_decision(dest)


def write_decision(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    reported = [row for row in rows if row["position"] in TEST_POSITIONS and row["task"] in TASKS]
    mismatches = [
        row for row in reported
        if row["controller"] == "uncorrected" and not row.get("matches_stored", False)
    ]
    result = decide(reported)
    result["uncorrected_mismatches"] = [
        {"task": row["task"], "position": row["position"]} for row in mismatches
    ]
    (OUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    naive, naive_n = result["uncorrected"]
    estimate, estimate_n = result["estimate"]
    oracle, oracle_n = result["oracle"]
    print(
        f"branch {result['branch']} uncorrected {naive}/{naive_n} "
        f"estimate {estimate}/{estimate_n} oracle {oracle}/{oracle_n} "
        f"dropped {result['dropped_tasks']}",
        flush=True,
    )
    return result


def load_stored() -> list[dict]:
    found = []
    for task in collect.TASKS:
        for position in TEST_POSITIONS:
            for cadence in collect.KS:
                for ms in collect.BASELINES_MS:
                    path = collect.episode_path(task, position, cadence, ms)
                    with np.load(path, allow_pickle=False) as stored:
                        found.append({
                            "task": task,
                            "position": position,
                            "k": cadence,
                            "baseline_ms": ms,
                            "success": bool(stored["success"]),
                            "steps": int(stored["age"].shape[0]),
                        })
    return found


def write_grid_summary(
    rows: list[dict],
    stored: list[dict],
    out: Path = OUT,
    cadences: tuple[int, ...] = collect.KS,
    baselines: tuple[int, ...] = collect.BASELINES_MS,
    tasks: tuple[str, ...] = collect.TASKS,
    positions: tuple[int, ...] = TEST_POSITIONS,
) -> dict:
    summary = summarize_grid(
        rows, stored, tasks, positions=positions, baselines=baselines, cadences=cadences
    )
    path = out / "grid_summary.json"
    partial = out / "grid_summary.json.partial"
    partial.write_text(json.dumps(summary) + "\n")
    os.replace(partial, path)
    return summary


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_grid(
    checkpoint: Path = WINNER,
    out: Path = OUT,
    cadences: tuple[int, ...] = collect.KS,
    baselines: tuple[int, ...] = collect.BASELINES_MS,
    tasks: tuple[str, ...] = collect.TASKS,
    positions: tuple[int, ...] = TEST_POSITIONS,
) -> None:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    descriptions = collect.load_descriptions()
    policy, pre, post = collect.load_policy()
    model, config, stats = load_checkpoint(checkpoint)
    model.eval()
    visual = VisualFeatures(WEIGHTS).to("cuda").eval()
    out.mkdir(parents=True, exist_ok=True)
    stored_path = out / "stored_success.json"
    if stored_path.exists():
        stored = json.loads(stored_path.read_text())
    else:
        print("reading stored uncorrected flags", flush=True)
        stored = load_stored()
        stored_path.write_text(json.dumps(stored) + "\n")
        print(f"stored uncorrected {len(stored)}", flush=True)
    dest = out / "grid.jsonl"
    done = {
        (row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"]), row["controller"])
        for row in read_jsonl(dest)
    }
    expected = len(tasks) * len(positions) * len(cadences) * len(baselines) * 2
    env = None
    try:
        for task in tasks:
            if env is not None:
                env.close()
            env = collect.make_env(task)
            for position in positions:
                for cadence in cadences:
                    for ms in baselines:
                        for controller in ("estimate", "oracle"):
                            key = (task, position, cadence, ms, controller)
                            if key in done:
                                continue
                            row = rollout(
                                policy, pre, post, env, model, visual, stats, config,
                                task, descriptions[task], position, controller, cadence, ms,
                            )
                            _append(dest, row)
                            done.add(key)
                            summary = write_grid_summary(
                                read_jsonl(dest), stored, out, cadences, baselines, tasks, positions
                            )
                            print(
                                f"{summary['episodes_done']}/{expected} {task} pos {position} "
                                f"k={cadence} b={ms} {controller} success={row['success']} "
                                f"steps={row['steps']} capped={row['capped']}",
                                flush=True,
                            )
    finally:
        if env is not None:
            env.close()
    print(f"grid done {len(done)}/{expected}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signed", action="store_true")
    parser.add_argument("--rollout", action="store_true")
    parser.add_argument("--wiring-only", action="store_true")
    parser.add_argument("--decide", action="store_true")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=WINNER)
    parser.add_argument("--control-out", type=Path, default=OUT)
    parser.add_argument("--cadence", type=int, action="append")
    parser.add_argument("--baseline", type=int, action="append")
    parser.add_argument("--task", action="append")
    parser.add_argument("--position", type=int, action="append")
    args = parser.parse_args()
    cadences = tuple(args.cadence) if args.cadence else collect.KS
    baselines = tuple(args.baseline) if args.baseline else collect.BASELINES_MS
    tasks = tuple(args.task) if args.task else collect.TASKS
    positions = tuple(args.position) if args.position else TEST_POSITIONS
    if not any((args.signed, args.rollout, args.decide, args.grid, args.summarize)):
        raise SystemExit("pass --signed, --rollout, --grid, --summarize, or --decide")
    if args.signed:
        signed_error()
    if args.rollout:
        rollouts(wiring_only=args.wiring_only)
    elif args.decide:
        write_decision(OUT / "episodes.jsonl")
    if args.summarize and not args.grid:
        stored = json.loads((args.control_out / "stored_success.json").read_text())
        summary = write_grid_summary(
            read_jsonl(args.control_out / "grid.jsonl"), stored, args.control_out,
            cadences, baselines, tasks, positions,
        )
        print(json.dumps(summary["labels"]), flush=True)
    if args.grid:
        run_grid(args.checkpoint, args.control_out, cadences, baselines, tasks, positions)


if __name__ == "__main__":
    main()
