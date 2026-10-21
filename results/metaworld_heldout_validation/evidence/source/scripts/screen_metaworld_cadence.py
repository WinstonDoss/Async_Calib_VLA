#!/usr/bin/env python3
"""Frozen one-camera drawer-close screen with native k=50,20,10 execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from screen_metaworld_tasks import digest, tree_hashes, validate_episode, write
from lerobot_metaworld_baseline.cadence import (
    CADENCES, CadenceRecorder, install_cadence_hooks, select_cadence, validate_cadence)
from lerobot_metaworld_baseline.compare import wilson_interval
from lerobot_metaworld_baseline.protocol import SCORING_SEEDS
from lerobot_metaworld_baseline.runner import build_eval_command, build_runtime_environment
from lerobot_metaworld_baseline.runtime_hooks import AuditRecorder, capture_error, install_runtime_hooks

TASK = "drawer-close-v3"


def episode(k, seed, root, upstream_args, *, task=TASK, allowed_seeds=None):
    audit = AuditRecorder("no_padding", seed, allowed_seeds=allowed_seeds)
    cadence = CadenceRecorder(k)
    try:
        import torch
        available = torch.cuda.is_available()
        audit.record_runtime(cuda_available=available,
                             cuda_device_name=torch.cuda.get_device_name(0) if available else None)
        if not available:
            raise RuntimeError("CUDA is required for scored rollouts")
        from lerobot.envs.metaworld import MetaworldEnv
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.scripts.lerobot_eval import eval_main
        sys.argv = [sys.argv[0], *upstream_args]
        with install_runtime_hooks(MetaworldEnv, SmolVLAPolicy, audit,
                                   synchronize=torch.cuda.synchronize):
            with install_cadence_hooks(MetaworldEnv, SmolVLAPolicy, cadence):
                eval_main()
    except BaseException as exc:
        audit.record_error(exc)
        write(root/"error.json", capture_error(exc))
        raise
    finally:
        write(root/"audit.json", audit.to_dict() | {"task": task})
        write(root/"cadence.json", cadence.to_dict())
        write(root/"steps.json", cadence.steps)


def collect(root, project):
    protocol = json.loads((root/"protocol.json").read_text())
    rows = []
    for k in protocol["cadences"]:
        episodes = []
        for seed in protocol["seeds"]:
            cell = root/"episodes"/f"k{k}"/str(seed)
            record = {"k": k, "seed": seed, "execution_succeeded": False}
            try:
                audit = json.loads((cell/"audit.json").read_text())
                trace = json.loads((cell/"steps.json").read_text())
                cadence = json.loads((cell/"cadence.json").read_text())
                upstream = json.loads((cell/"upstream/eval_info.json").read_text())
                assert json.loads((cell/"exit.json").read_text())["exit_code"] == 0
                record.update(validate_episode(TASK, seed, audit, trace, upstream))
                record.update(validate_cadence(k, cadence, trace, audit))
                assert audit["prompt"]["text"] == protocol["task_description"]
                video = Path(upstream["per_task"][0]["metrics"]["video_paths"][0])
                assert video.is_file() and video.stat().st_size > 0
                latencies = [call["latency_ms"] for call in audit["model_calls"]]
                record.update(execution_succeeded=True, camera_contract_valid=True, errors=[],
                              warnings=audit["warnings"], initial_observation=audit["reset_events"][0],
                              prompt=audit["prompt"], final_step=trace[-1],
                              video_path=str(video.relative_to(project)), video_sha256=digest(video),
                              latency_ms=latencies, mean_latency_ms=statistics.fmean(latencies),
                              total_inference_seconds=sum(latencies)/1000,
                              sources={name: digest(cell/name) for name in (
                                  "audit.json", "steps.json", "cadence.json", "upstream/eval_info.json")})
            except Exception as exc:
                error = json.loads((cell/"error.json").read_text()) if (cell/"error.json").exists() else capture_error(exc)
                record.update({"errors": [error], "success": None, "return": None, "episode_length": None})
            write(cell/"manifest.json", record)
            episodes.append(record)
        valid = all(e["execution_succeeded"] for e in episodes)
        row = {"k": k, "episodes": episodes, "metrics_available": valid,
               "execution_errors": sum(not e["execution_succeeded"] for e in episodes)}
        if valid:
            success_count = sum(e["success"] for e in episodes)
            latencies = [value for e in episodes for value in e["latency_ms"]]
            steady = [value for e in episodes for value in e["latency_ms"][1:]]
            row.update(episode_count=10, success_count=success_count, success_rate=success_count/10,
                       wilson_95=wilson_interval(success_count, 10),
                       mean_return=statistics.fmean(e["return"] for e in episodes),
                       episode_lengths=[e["episode_length"] for e in episodes],
                       mean_episode_length=statistics.fmean(e["episode_length"] for e in episodes),
                       mean_model_calls=statistics.fmean(e["model_calls"] for e in episodes),
                       mean_latency_ms=statistics.fmean(latencies),
                       mean_cold_latency_ms=statistics.fmean(e["latency_ms"][0] for e in episodes),
                       mean_steady_latency_ms=statistics.fmean(steady) if steady else None,
                       mean_inference_seconds=statistics.fmean(e["total_inference_seconds"] for e in episodes),
                       mean_controller_wall_seconds=statistics.fmean(e["controller_wall_seconds"] for e in episodes))
        rows.append(row)
    pairs = []
    for index, seed in enumerate(protocol["seeds"]):
        hashes = {}
        for row in rows:
            reset = row["episodes"][index].get("initial_observation")
            hashes[str(row["k"])] = {key: reset[key] for key in (
                "initial_image_sha256", "initial_state_sha256")} if reset else None
        matches = all(value is not None and value == hashes["50"] for value in hashes.values())
        pairs.append({"seed": seed, "hashes_by_k": hashes, "initial_hashes_match": matches,
                      "paired_comparison_valid": matches})
    result = {"run_id": root.name, "task": TASK, "conditions": rows,
              "paired_initial_observations": pairs,
              "all_initial_hashes_match": all(p["initial_hashes_match"] for p in pairs),
              "recommended_k": select_cadence(rows), "outcome_retries": False}
    write(root/"comparison.json", result)
    return result


def run(project, run_id):
    root = project/"artifacts/metaworld/cadence-screening"/run_id
    root.mkdir(parents=True, exist_ok=False)
    env = build_runtime_environment(project, offline=True)
    old_names = ("single_camera_metaworld", "metaworld_task_screening")
    before = {name: tree_hashes(project/"results"/name) for name in old_names}
    inputs = json.loads((project/"results/single_camera_metaworld/inputs.json").read_text())
    old_protocol = json.loads((project/"results/metaworld_task_screening/evidence/protocol.json").read_text())
    source_paths = [Path(__file__), project/"scripts/screen_metaworld_tasks.py",
                    *sorted((project/"src/lerobot_metaworld_baseline").glob("*.py")),
                    project/".external/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
                    project/".external/lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py"]
    write(root/"protocol.json", {
        "task": TASK, "task_description": old_protocol["task_descriptions"][TASK],
        "cadences": CADENCES, "seeds": SCORING_SEEDS,
        "selection_rule": "smallest k with >=9 successes among 10 valid first attempts",
        "configuration": {"chunk_size": 50, "num_steps": 10, "empty_cameras": 0,
                          "camera": "corner2", "use_async_envs": False, "batch_size": 1,
                          "horizon": 500, "frozen_weights": True, "temporal_delay_steps": 0},
        "initial_hash_rule": "record every first attempt; mismatches invalidate paired claims, never filter outcomes",
        "baseline_file_hashes_before": before, "inputs": inputs,
        "source_sha256": {str(p.relative_to(project)): digest(p) for p in source_paths},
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
    assert command("environment", [project/"scripts/capture_metaworld_environment.sh",
                                    project, root/"environment", sys.executable]) == 0
    for k in CADENCES:
        for seed in SCORING_SEEDS:
            cell = root/"episodes"/f"k{k}"/str(seed)
            cell.mkdir(parents=True)
            args = build_eval_command(python=Path(sys.executable), eval_script=Path(__file__).resolve(),
                checkpoint=Path(inputs["checkpoint"]["path"]), condition="no_padding", seed=seed,
                output_dir=cell/"upstream")
            args[2:2] = ["--episode-k", str(k), "--episode-seed", str(seed), "--episode-root", str(cell)]
            args = [("--env.task=metaworld-"+TASK) if arg == "--env.task=metaworld-push-v3" else arg for arg in args]
            args += ["--policy.chunk_size=50", f"--policy.n_action_steps={k}"]
            status = command(f"k{k}-{seed}", args)
            write(cell/"exit.json", {"exit_code": status})
            print(f"k={k} seed={seed} exit={status}", flush=True)
        outcomes = [json.loads((root/"episodes"/f"k{k}"/str(seed)/"upstream/eval_info.json").read_text())["overall"]["n_success"]
                    for seed in SCORING_SEEDS if (root/"episodes"/f"k{k}"/str(seed)/"upstream/eval_info.json").exists()]
        print(json.dumps({"k": k, "provisional_success_count": sum(outcomes), "completed": len(outcomes)}), flush=True)
    result = collect(root, project)
    status = command("post-input-hashes", [sys.executable, project/"scripts/download_metaworld_inputs.py",
        "--verify-existing", root/"inputs.json", "--output", root/"post-input-hashes.json"])
    unchanged = before == {name: tree_hashes(project/"results"/name) for name in old_names}
    sources_unchanged = all(digest(project/path) == value for path, value in
                            json.loads((root/"protocol.json").read_text())["source_sha256"].items())
    valid = all(row["metrics_available"] for row in result["conditions"])
    write(root/"verification.json", {"existing_results_unchanged": unchanged,
         "input_hash_check_exit": status, "all_episodes_valid": valid,
         "source_files_unchanged": sources_unchanged,
         "all_initial_hashes_match": result["all_initial_hashes_match"]})
    assert unchanged and sources_unchanged and status == 0 and valid
    print("CADENCE_SCREEN_COMPLETE="+str(root), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-k", type=int, choices=CADENCES)
    parser.add_argument("--episode-seed", type=int)
    parser.add_argument("--episode-root", type=Path)
    parser.add_argument("--run-id", default="20261004Tcadence01")
    parser.add_argument("--collect", type=Path)
    args, rest = parser.parse_known_args()
    project = Path(__file__).resolve().parents[1]
    if args.episode_k is not None:
        episode(args.episode_k, args.episode_seed, args.episode_root, rest)
    elif args.collect:
        collect(args.collect.resolve(), project)
    else:
        assert not rest
        run(project, args.run_id)
