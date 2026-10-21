#!/usr/bin/env python3
"""Portable held-out report: fixed denominators, complete evidence, rollout videos."""
from __future__ import annotations

import argparse
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publish_metaworld_cadence import html_table, markdown_table
from screen_metaworld_tasks import digest, write


def summary_rows(tasks):
    rows = []
    for row in tasks:
        valid = row["metrics_available"]
        success = (f'{row["success_count"]}/30 ({row["success_rate"]:.1%})' if valid else
                   f'{row["observed_success_count"]}/30 observed; {row["execution_errors"]} unresolved')
        interval = "–".join(f'{100*v:.1f}%' for v in row["wilson_95"]) if valid else "Unavailable"
        rows.append([row["task"], str(row["k"]), "10/10", success, interval,
                     f'{row["mean_return"]:.3f}' if valid else "Unavailable",
                     f'{row["mean_episode_length"]:.1f}' if valid else "Unavailable",
                     f'{row["mean_model_calls"]:.1f}' if valid else "Unavailable", row["verdict"]])
    return rows


def recommendations(data):
    notes = []
    if data["primary_locked"]:
        notes.append("Lock drawer-close-v3 at k=10 as the primary synchronized baseline: it met the prespecified ≥28/30 held-out success criterion with every episode passing the execution, camera, and native-queue audits.")
    else:
        notes.append("Drawer-close-v3 at k=10 did not receive confirmation under the prespecified ≥28/30 criterion. Its verdict and any unresolved execution/audit errors are reported; this run does not retune the controller or extend the seed set.")
    if data["complementary_confirmed"]:
        notes.append("Button-press-topdown-v3 at k=50 is confirmed as a complementary synchronized baseline. This validates its existing k=50 setting; no held-out claim is made for button-press at k=10.")
    else:
        notes.append("Button-press-topdown-v3 at k=50 did not receive confirmation under the same criterion. Keep its held-out result visible rather than substituting another task or cadence.")
    notes.append("The earlier 1000–1009 trials were used for task/cadence selection and are displayed only as context. Held-out estimates use seeds 2000–2029 exclusively. Passing the practical ≥28/30 criterion supports the selected configuration on fresh seeds, but does not statistically prove a population success probability above 90%; the Wilson intervals show the remaining uncertainty.")
    notes.append("Both fixed configurations were declared before evaluating the held-out seeds. All 60 scheduled first attempts were run, with no early stopping, replacement trials, outcome filtering, retraining, or temporal-delay injection.")
    return notes


def copy_videos_and_evidence(project, run, output, tasks):
    total_frames = 0
    videos = 0
    for row in tasks:
        task = row["task"]
        contact_groups = []
        group_rows = []
        for index, episode in enumerate(row["episodes"]):
            seed = episode["seed"]
            cell = run/"episodes"/task/str(seed)
            target = output/"evidence/episodes"/task/str(seed)
            target.mkdir(parents=True)
            for name in ("audit.json", "cadence.json", "steps.json", "manifest.json", "exit.json", "error.json"):
                if (cell/name).exists():
                    shutil.copy2(cell/name, target/name)
            if (cell/"upstream/eval_info.json").exists():
                shutil.copy2(cell/"upstream/eval_info.json", target/"eval_info.json")
            shutil.copy2(run/f"{task}-{seed}.log", target/"runtime.log")
            if episode["execution_succeeded"]:
                source = project/episode["video_path"]
                destination = output/"videos"/f"{task}-{seed}.mp4"
                shutil.copy2(source, destination)
                assert digest(destination) == digest(source) == episode["video_sha256"]
                capture = cv2.VideoCapture(str(destination))
                assert capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == 80
                declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                assert declared == episode["episode_length"]
                sample_indices = (0, declared//2, declared-1)
                dense_indices = set(np.linspace(0, declared-1, 12).astype(int)) if not episode["success"] else set()
                samples = {}
                count = 0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if count in sample_indices or count in dense_indices:
                        image = cv2.resize(frame, (240, 240))
                        image = cv2.copyMakeBorder(image, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                        cv2.putText(image, f'{seed} {"OK" if episode["success"] else "FAIL"} step {count}',
                                    (5, 21), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1, cv2.LINE_AA)
                        samples[count] = image
                    count += 1
                capture.release()
                assert count == declared
                total_frames += count
                videos += 1
                group_rows.append(np.hstack([samples[value] for value in sample_indices]))
                if dense_indices:
                    dense = [samples[value] for value in sorted(dense_indices)]
                    while len(dense) % 4:
                        dense.append(dense[-1])
                    assert cv2.imwrite(str(output/"contacts"/f"{task}-{seed}-failure.jpg"),
                                       np.vstack([np.hstack(dense[i:i+4]) for i in range(0, len(dense), 4)]))
            if (index+1) % 10 == 0:
                if group_rows:
                    name = f"{task}-{2000+index-9}-{2000+index}.jpg"
                    assert cv2.imwrite(str(output/"contacts"/name), np.vstack(group_rows))
                    contact_groups.append(name)
                group_rows = []
        row["contact_sheets"] = contact_groups
    return videos, total_frames


def plots(output, tasks):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    colors = ["#225db0", "#0f8b8d"]
    labels = [f'{row["task"]}\nk={row["k"]}' for row in tasks]
    for index, (row, color) in enumerate(zip(tasks, colors, strict=True)):
        if row["metrics_available"]:
            rate = row["success_rate"]*100
            lo, hi = [100*value for value in row["wilson_95"]]
            ax.bar(index, rate, color=color, width=.55)
            ax.errorbar(index, rate, yerr=[[max(0., rate-lo)], [max(0., hi-rate)]], fmt="none", ecolor="#17253d", capsize=7)
            ax.text(index, 105, f'{row["success_count"]}/30', ha="center", weight="bold")
        else:
            ax.text(index, 50, "Incomplete", ha="center")
    ax.axhline(100*28/30, linestyle="--", color="#dc6a3b", label="Prespecified 28/30 criterion")
    ax.set(xticks=range(2), xticklabels=labels, ylim=(0, 115), yticks=range(0, 101, 20),
           ylabel="Held-out success rate (%)", title="30 fresh seeds per fixed configuration · Wilson 95% intervals")
    ax.legend(loc="lower right")
    for suffix in ("svg", "png"):
        fig.savefig(output/"plots"/f"success.{suffix}", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, row in zip(axes, tasks, strict=True):
        for episode in row["episodes"]:
            if episode["execution_succeeded"]:
                ax.scatter(episode["seed"], episode["episode_length"],
                           color="#157344" if episode["success"] else "#c3452c", s=30)
        upper = max(120, 1.08 * max((e["episode_length"] for e in row["episodes"]
                                    if e["execution_succeeded"]), default=0))
        ax.set(title=f'{row["task"]} · k={row["k"]}', xlabel="Held-out seed", ylabel="Executed steps", ylim=(0, upper))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    fig.suptitle("Episode lengths · green: success · orange: task failure")
    for suffix in ("svg", "png"):
        fig.savefig(output/"plots"/f"lengths.{suffix}", dpi=160)
    plt.close(fig)


def publish(project, run, output):
    data = json.loads((run/"comparison.json").read_text())
    protocol = json.loads((run/"protocol.json").read_text())
    verification = json.loads((run/"verification.json").read_text())
    assert verification["existing_results_unchanged"] and verification["source_files_unchanged"]
    assert verification["input_hash_check_exit"] == 0 and verification["fresh_seeds_verified"]
    assert verification["all_trials_attempted"]
    tasks = data["tasks"]
    assert len(tasks) == 2 and all(row["episode_count"] == 30 and len(row["episodes"]) == 30 for row in tasks)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("videos", "plots", "contacts", "evidence"):
        (output/name).mkdir()
    for name in ("protocol.json", "comparison.json", "verification.json", "inputs.json", "seed-preflight.json",
                 "runtime-environment.json", "commands.jsonl", "command-status.jsonl", "pre-input-hashes.json", "post-input-hashes.json"):
        shutil.copy2(run/name, output/"evidence"/name)
    shutil.copytree(run/"source", output/"evidence/source")
    shutil.copytree(run/"environment", output/"evidence/environment")
    shutil.copy2(__file__, output/"evidence/publish_metaworld_heldout.py")
    shutil.copy2(Path(__file__).with_name("publish_metaworld_cadence.py"), output/"evidence/publish_metaworld_cadence.py")
    write(output/"evidence/reporting-environment.json", {"python": sys.version, "python_executable": sys.executable,
          "matplotlib": matplotlib.__version__, "opencv": cv2.__version__, "numpy": np.__version__})
    video_count, total_frames = copy_videos_and_evidence(project, run, output, tasks)
    plots(output, tasks)
    locked = {"run_id": data["run_id"], "protocol_file": "protocol.json", "primary": None, "complementary": []}
    for row in tasks:
        if row["verdict"] == "confirmed":
            config = protocol["configuration"] | {
                "task": "metaworld-"+row["task"], "n_action_steps": row["k"],
                "task_description": protocol["task_descriptions"][row["task"]],
                "checkpoint_repo_id": protocol["inputs"]["checkpoint"]["repo_id"],
                "checkpoint_revision": protocol["inputs"]["checkpoint"]["resolved_revision"],
                "heldout_success_count": row["success_count"], "heldout_episode_count": 30}
            if row["task"] == "drawer-close-v3":
                locked["primary"] = config
            else:
                locked["complementary"].append(config)
    write(output/"evidence/locked-baselines.json", locked)
    notes = recommendations(data)
    total_calls = sum(e.get("model_calls", 0) for row in tasks for e in row["episodes"] if e["execution_succeeded"])
    valid_count = sum(row["valid_episode_count"] for row in tasks)
    notes.append(f"{valid_count}/60 episodes passed all runtime/input audits. All {total_calls} audited model queries in those episodes used exactly one real image with no placeholders. Each generated chunk retained shape [1,50,4], and executed-action hashes matched its native first-k prefix. Execution/audit errors: {60-valid_count}.")
    interpretation_path = run/"interpretation.json"
    extra_notes = []
    if interpretation_path.exists():
        interpretation = json.loads(interpretation_path.read_text())
        assert interpretation["run_id"] == data["run_id"]
        extra_notes = interpretation["observations"]
        shutil.copy2(interpretation_path, output/"evidence/interpretation.json")
    headers = ["Task", "k", "Earlier selection seeds", "Held-out success", "Wilson 95%", "Mean return", "Mean steps", "Mean queries", "Verdict"]
    rows = summary_rows(tasks)
    report = ["# Held-out synchronized baseline validation", "", "[Browser report and rollout videos](index.html) · [Locked configurations](evidence/locked-baselines.json)", "",
              *markdown_table(headers, rows), "", "## Decision and uncertainty", ""]
    for paragraph in notes:
        report += [paragraph, ""]
    report += ["## Protocol and evidence", "",
               "Fresh seeds: **2000–2029**, checked against prior Meta-World protocols before launch; the preflight report is in `evidence/seed-preflight.json`. These seeds were not used to select tasks or execution cadence. Thirty episodes per fixed configuration were declared in advance. Both tasks are assessed independently; they do not share a pooled success estimate or a paired cross-task comparison.", "",
               "Checkpoint: `lerobot/smolvla_metaworld@"+protocol["inputs"]["checkpoint"]["resolved_revision"]+"`. Drawer-close uses `n_action_steps=10`; button-press-topdown uses `n_action_steps=50`. Both retain `chunk_size=50`, `num_steps=10`, `empty_cameras=0`, no RTC, and the same preprocessing and action postprocessing.", "",
               "One independent CUDA process per task and seed, batch size one, synchronous environments, horizon 500, and fixed external corner2 camera. The renderer supplies one 480×480 image, resized to a real [1,3,512,512] model tensor with a true image mask; live state [1,4] is normalized and padded to [1,32]. Every query occurs at steps 0,k,2k,… and the count is ceil(actual episode length/k). Initial image/state hashes are recorded without reset-hash filtering.", "",
               "Acceptance: ≥28/30 successes **and all 30 episodes valid**. Policy failures retain their outcomes and denominators. Execution/audit errors are unresolved trials and make confirmation incomplete; no partial mean or complete success rate is substituted. No trial is retried or excluded. Checkpoint/input hashes and all previous result trees were verified before and after; source snapshots, exact commands, subprocess statuses, and environment captures are included.", "",
               "Known warnings: stale checkpoint metadata declares 6D state although live/normalizer state is 4D; upstream assigns a default job name and emits a torch_dtype deprecation notice. Full per-episode runtime logs retain all notices.", "",
               "## Timing", "",
               "Inference time is CUDA-synchronized around chunk generation, excluding model loading and queue pops. Controller wall time spans the first action selection through the last environment step and includes preprocessing, simulation, and audit overhead. Runs have no real-time pacing.", "",
               *markdown_table(["Task", "Cold inference ms", "Steady inference ms", "Mean inference s/episode", "Mean controller wall s"], [
                   [row["task"], f'{row["mean_cold_latency_ms"]:.1f}' if row["metrics_available"] else "Unavailable",
                    f'{row["mean_steady_latency_ms"]:.1f}' if row.get("mean_steady_latency_ms") is not None else "Unavailable",
                    f'{row["mean_inference_seconds"]:.3f}' if row["metrics_available"] else "Unavailable",
                    f'{row["mean_controller_wall_seconds"]:.3f}' if row["metrics_available"] else "Unavailable"] for row in tasks]), "",
               "## Failure observations and video inspection", ""]
    for paragraph in extra_notes:
        report += [paragraph, ""]
    cards = []
    for row in tasks:
        task = row["task"]
        report += [f'### {task} · k={row["k"]}', "",
                   f'Task failure seeds: {row["failure_seeds"] or "none"}. Execution/audit error seeds: {row["error_seeds"] or "none"}.', ""]
        for e in row["episodes"]:
            if e["execution_succeeded"] and not e["success"]:
                report += [f'Seed {e["seed"]}: {e["episode_length"]} steps; final raw info `{json.dumps(e["final_step"]["info"], sort_keys=True)}`. [Dense video contact sheet](contacts/{task}-{e["seed"]}-failure.jpg).', ""]
        report += ["| Seed | Outcome | Return | Steps | Queries | Query steps | Video / evidence |", "|---|---|---|---|---|---|---|"]
        articles = []
        for e in row["episodes"]:
            seed = e["seed"]
            if e["execution_succeeded"]:
                src = f"videos/{task}-{seed}.mp4"
                outcome = "Success" if e["success"] else "Failure"
                query_steps = ", ".join(map(str, e["query_steps"]))
                report.append(f'| {seed} | {outcome} | {e["return"]:.3f} | {e["episode_length"]} | {e["model_calls"]} | {query_steps} | [Watch]({src}) |')
                articles.append(f'<article><h3>{seed} · {outcome}</h3><p>{e["episode_length"]} steps · {e["model_calls"]} queries</p><video controls preload="none" src="{src}"></video><p><a href="{src}">Open MP4</a> · <a href="evidence/episodes/{task}/{seed}/cadence.json">Queue audit</a></p></article>')
            else:
                evidence = f"evidence/episodes/{task}/{seed}/manifest.json"
                report.append(f"| {seed} | Unresolved error | — | — | — | — | [Evidence]({evidence}) |")
                articles.append(f'<article><h3>{seed} · Unresolved error</h3><p>{html.escape(e["errors"][0]["message"])}</p><a href="{evidence}">Error evidence</a></article>')
        report += ["", "Contact sheets: "+" · ".join(f"[Seeds {name.removesuffix('.jpg').split('-')[-2]}–{name.removesuffix('.jpg').split('-')[-1]}](contacts/{name})" for name in row["contact_sheets"]), ""]
        outcome_summary = f'{row["success_count"]}/30' if row["metrics_available"] else "Incomplete"
        cards.append(f'<section><h2>{task} · k={row["k"]} · {outcome_summary}</h2><p>Verdict: {row["verdict"]}. Task failure seeds: {row["failure_seeds"] or "none"}.</p><details><summary>Show all 30 trial records and videos</summary><div class="grid">'+"".join(articles)+'</div></details><p>Contact sheets: '+" · ".join(f'<a href="contacts/{name}">{name}</a>' for name in row["contact_sheets"])+"</p></section>")
    report += ["## Videos and reproduction", "",
               f"Saved and verified {video_count} MP4 files; decoded all {total_frames} frames. The camera is fixed externally, not mounted on the robot. Files retain the evaluator’s 80 fps encoding; browser playback defaults to 0.25× for inspection. Upstream video omits the terminal post-step/autoreset frame, so success comes from the raw environment flag rather than the last saved image.", "",
               "In an input-only reproduction workspace, run:", "", "```bash",
               "PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python scripts/validate_metaworld_heldout.py --run-id YOUR_RUN_ID", "```", "",
               "The parent driver intentionally rejects a seed set already present in that workspace’s Meta-World protocols. Recorded per-episode commands in `evidence/commands.jsonl` can replay a trial; a replay is not new held-out evidence.", "",
               "Build the browser report in the existing reporting environment:", "", "```bash",
               "PYTHONPATH=src MPLCONFIGDIR=/tmp/metaworld-heldout-mpl /home/dtc/miniconda3/envs/idl-vla/bin/python scripts/publish_metaworld_heldout.py --run artifacts/metaworld/heldout-validation/YOUR_RUN_ID --output results/YOUR_REPORT", "```", "",
               f'Raw run: `artifacts/metaworld/heldout-validation/{run.name}`. Earlier reports and evidence remain unchanged.', ""]
    (output/"report.md").write_text("\n".join(report))
    (output/"index.html").write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Held-out Meta-World validation</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#17253d;background:#f6f3ec;max-width:1250px;margin:auto;padding:30px}h1{font-size:42px;line-height:1.15}section,header{background:white;padding:24px;margin:20px 0;border-radius:16px}a{color:#067a7c}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px}video,img{width:100%;height:auto}article{padding:12px;background:#f5f8fa;border-radius:12px}summary{cursor:pointer;font-weight:700;padding:14px}h3{margin:4px 0}p{margin:8px 0}</style>
<header><h1>Validate the selected baselines</h1><p>30 fresh seeds per task · frozen SmolVLA · synchronized single camera</p><p><a href="report.md">Detailed results</a> · <a href="evidence/comparison.json">Complete data</a> · <a href="evidence/seed-preflight.json">Seed history check</a> · <a href="evidence/locked-baselines.json">Locked configurations</a></p><label>Video inspection speed <select id="speed"><option value="0.25" selected>0.25×</option><option value="0.5">0.5×</option><option value="1">1× (80 fps)</option></select></label><p>Fixed external corner2 view. Playback speed changes viewing only.</p></header><section><h2>Seeds 2000–2029 · fixed ≥28/30 criterion</h2><div class="scroll">'''+html_table(headers, rows)+'''</div><img src="plots/success.svg" alt="Held-out success rates and Wilson intervals"><img src="plots/lengths.svg" alt="Episode lengths for every held-out seed"></section><section><h2>Decision and interpretation</h2>'''+"".join("<p>"+html.escape(note)+"</p>" for note in notes+extra_notes)+"</section>"+"".join(cards)+'''<script>const speed=document.getElementById('speed');const videos=document.querySelectorAll('video');function setSpeed(){videos.forEach(v=>v.playbackRate=Number(speed.value));}speed.addEventListener('change',setSpeed);videos.forEach(v=>v.addEventListener('loadedmetadata',setSpeed));setSpeed();</script></html>''')

    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ("href", "src"):
                    assert (output/value).is_file(), value

    Links().feed((output/"index.html").read_text())
    result = {"all_html_links_exist": True, "video_count": video_count, "fully_decoded_frames": total_frames,
              "video_hashes_match": True, "video_lengths_match_steps": True, "valid_episodes": valid_count,
              "model_calls": total_calls, "primary_locked": data["primary_locked"],
              "reporting_source_sha256": digest(Path(__file__))}
    write(output/"evidence/publication-verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(Path(__file__).resolve().parents[1], args.run.resolve(), args.output.resolve())
