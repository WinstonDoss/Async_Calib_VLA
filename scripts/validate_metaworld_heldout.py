#!/usr/bin/env python3
"""Exactly 60 first-attempt synchronized held-out trials on fixed configurations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from screen_metaworld_tasks import digest, tree_hashes, validate_episode, write
from screen_metaworld_cadence import episode
from lerobot_metaworld_baseline.cadence import validate_cadence
from lerobot_metaworld_baseline.heldout import (
    HELDOUT_SEEDS, MIN_SUCCESSES, TASK_CADENCES, seed_preflight, summarize_task)
from lerobot_metaworld_baseline.runner import build_eval_command, build_runtime_environment
from lerobot_metaworld_baseline.runtime_hooks import capture_error


def collect(root, project):
    protocol = json.loads((root/"protocol.json").read_text())
    assert protocol["seeds"] == list(HELDOUT_SEEDS)
    assert protocol["task_cadences"] == [list(value) for value in TASK_CADENCES]
    rows = []
    for task, k in TASK_CADENCES:
        episodes = []
        for seed in HELDOUT_SEEDS:
            cell = root/"episodes"/task/str(seed)
            record = {"task": task, "k": k, "seed": seed, "execution_succeeded": False}
            try:
                audit = json.loads((cell/"audit.json").read_text())
                trace = json.loads((cell/"steps.json").read_text())
                cadence = json.loads((cell/"cadence.json").read_text())
                upstream = json.loads((cell/"upstream/eval_info.json").read_text())
                assert json.loads((cell/"exit.json").read_text())["exit_code"] == 0
                assert audit["allowed_seeds"] == list(HELDOUT_SEEDS)
                assert audit["prompt"]["text"] == protocol["task_descriptions"][task]
                record.update(validate_episode(task, seed, audit, trace, upstream))
                record.update(validate_cadence(k, cadence, trace, audit))
                video = Path(upstream["per_task"][0]["metrics"]["video_paths"][0])
                assert video.is_file() and video.stat().st_size > 0
                latencies = [call["latency_ms"] for call in audit["model_calls"]]
                record.update(execution_succeeded=True, camera_contract_valid=True, errors=[],
                              warnings=audit["warnings"], initial_observation=audit["reset_events"][0],
                              prompt=audit["prompt"], final_step=trace[-1], latency_ms=latencies,
                              total_inference_seconds=sum(latencies)/1000,
                              video_path=str(video.relative_to(project)), video_sha256=digest(video),
                              sources={name: digest(cell/name) for name in (
                                  "audit.json", "steps.json", "cadence.json", "upstream/eval_info.json")})
            except Exception as exc:
                error = json.loads((cell/"error.json").read_text()) if (cell/"error.json").exists() else capture_error(exc)
                record.update({"errors": [error], "success": None, "return": None, "episode_length": None})
            write(cell/"manifest.json", record)
            episodes.append(record)
        rows.append(summarize_task(task, k, episodes))
    result = {"run_id": root.name, "tasks": rows, "min_successes": MIN_SUCCESSES,
              "primary_locked": rows[0]["verdict"] == "confirmed",
              "primary_configuration": {"task": TASK_CADENCES[0][0], "k": 10} if rows[0]["verdict"] == "confirmed" else None,
              "complementary_confirmed": rows[1]["verdict"] == "confirmed",
              "selection_data_pooled": False, "outcome_retries": False}
    write(root/"comparison.json", result)
    return result


def run(project, run_id):
    history = seed_preflight(project/"artifacts/metaworld")
    root = project/"artifacts/metaworld/heldout-validation"/run_id
    root.mkdir(parents=True, exist_ok=False)
    env = build_runtime_environment(project, offline=True)
    old_names = ("single_camera_metaworld", "metaworld_task_screening", "metaworld_cadence_screening")
    before = {name: tree_hashes(project/"results"/name) for name in old_names}
    inputs = json.loads((project/"results/single_camera_metaworld/inputs.json").read_text())
    task_protocol = json.loads((project/"results/metaworld_task_screening/evidence/protocol.json").read_text())
    source_paths = [Path(__file__), project/"scripts/screen_metaworld_tasks.py", project/"scripts/screen_metaworld_cadence.py",
                    *sorted((project/"src/lerobot_metaworld_baseline").glob("*.py")),
                    project/".external/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
                    project/".external/lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py"]
    write(root/"seed-preflight.json", history)
    write(root/"protocol.json", {
        "seeds": HELDOUT_SEEDS, "task_cadences": TASK_CADENCES,
        "task_descriptions": {task: task_protocol["task_descriptions"][task] for task, _ in TASK_CADENCES},
        "scheduled_episodes_per_task": 30, "minimum_successes": MIN_SUCCESSES,
        "decision_rule": "confirm each fixed configuration at >=28/30 successes with all 30 valid; lock drawer-close k=10 as primary if confirmed",
        "trial_rule": "all 60 first attempts; no retries, exclusions, early stopping, configuration changes, or pooling with selection data",
        "execution_order": [[task, k, seed] for seed in HELDOUT_SEEDS for task, k in TASK_CADENCES],
        "configuration": {"chunk_size": 50, "num_steps": 10, "empty_cameras": 0, "camera": "corner2",
                          "device": "cuda", "use_async_envs": False, "batch_size": 1, "horizon": 500,
                          "frozen_weights": True, "temporal_delay_steps": 0},
        "baseline_file_hashes_before": before, "inputs": inputs,
        "source_sha256": {str(path.relative_to(project)): digest(path) for path in source_paths},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
    })
    for path in source_paths:
        destination = root/"source"/path.relative_to(project)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    write(root/"inputs.json", inputs)
    write(root/"runtime-environment.json", {key: value for key, value in env.items()
        if key.startswith(("IDL_", "HF_", "TRANSFORMERS_", "CUDA_", "MUJOCO_", "PYOPENGL_", "TOKENIZERS_",
                           "WANDB_", "TORCH_", "NUMBA_", "MPLCONFIG", "PYTHONPATH"))})

    def command(label, args):
        with (root/"commands.jsonl").open("a") as stream:
            stream.write(json.dumps({"label": label, "argv": [str(arg) for arg in args]})+"\n")
        started = time.perf_counter()
        with (root/(label+".log")).open("w") as log:
            status = subprocess.run(args, env=env, cwd=project, stdout=log, stderr=subprocess.STDOUT).returncode
        with (root/"command-status.jsonl").open("a") as stream:
            stream.write(json.dumps({"label": label, "exit_code": status,
                                     "wall_seconds": time.perf_counter()-started})+"\n")
        return status

    assert command("pre-input-hashes", [sys.executable, project/"scripts/download_metaworld_inputs.py",
        "--verify-existing", root/"inputs.json", "--output", root/"pre-input-hashes.json"]) == 0
    assert command("environment", [project/"scripts/capture_metaworld_environment.sh", project, root/"environment", sys.executable]) == 0
    successes = {task: 0 for task, _ in TASK_CADENCES}
    for index, seed in enumerate(HELDOUT_SEEDS):
        for task, k in TASK_CADENCES:
            cell = root/"episodes"/task/str(seed)
            cell.mkdir(parents=True)
            args = build_eval_command(python=Path(sys.executable), eval_script=Path(__file__).resolve(),
                checkpoint=Path(inputs["checkpoint"]["path"]), condition="no_padding", seed=seed,
                output_dir=cell/"upstream")
            args[2:2] = ["--episode-task", task, "--episode-seed", str(seed), "--episode-root", str(cell)]
            args = [("--env.task=metaworld-"+task) if arg == "--env.task=metaworld-push-v3" else arg for arg in args]
            args += ["--policy.chunk_size=50", f"--policy.n_action_steps={k}"]
            status = command(f"{task}-{seed}", args)
            write(cell/"exit.json", {"exit_code": status})
            upstream = cell/"upstream/eval_info.json"
            if upstream.exists():
                successes[task] += json.loads(upstream.read_text())["overall"]["n_success"]
            print(json.dumps({"task": task, "k": k, "seed": seed, "exit": status,
                              "provisional_success_count": successes[task], "attempted": index+1}), flush=True)
    result = collect(root, project)
    status = command("post-input-hashes", [sys.executable, project/"scripts/download_metaworld_inputs.py",
        "--verify-existing", root/"inputs.json", "--output", root/"post-input-hashes.json"])
    unchanged = before == {name: tree_hashes(project/"results"/name) for name in old_names}
    sources_unchanged = all(digest(project/path) == value for path, value in
                            json.loads((root/"protocol.json").read_text())["source_sha256"].items())
    attempted = all((root/"episodes"/task/str(seed)/"exit.json").exists() for seed in HELDOUT_SEEDS for task, _ in TASK_CADENCES)
    write(root/"verification.json", {"existing_results_unchanged": unchanged, "input_hash_check_exit": status,
         "all_episodes_valid": all(row["metrics_available"] for row in result["tasks"]),
         "all_trials_attempted": attempted, "source_files_unchanged": sources_unchanged,
         "fresh_seeds_verified": history["fresh_seeds_verified"]})
    assert unchanged and sources_unchanged and status == 0 and attempted
    print("HELDOUT_COMPLETE="+str(root), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-task", choices=[task for task, _ in TASK_CADENCES])
    parser.add_argument("--episode-seed", type=int, choices=HELDOUT_SEEDS)
    parser.add_argument("--episode-root", type=Path)
    parser.add_argument("--run-id", default="20261004Theldout01")
    parser.add_argument("--collect", type=Path)
    args, rest = parser.parse_known_args()
    project = Path(__file__).resolve().parents[1]
    if args.episode_task:
        episode(dict(TASK_CADENCES)[args.episode_task], args.episode_seed, args.episode_root, rest,
                task=args.episode_task, allowed_seeds=HELDOUT_SEEDS)
    elif args.collect:
        collect(args.collect.resolve(), project)
    else:
        assert not rest
        run(project, args.run_id)
