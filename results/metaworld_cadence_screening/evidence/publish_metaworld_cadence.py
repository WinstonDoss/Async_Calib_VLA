#!/usr/bin/env python3
"""Publish verified cadence evidence, scientific plots, and a portable gallery."""
from __future__ import annotations

import argparse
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

from screen_metaworld_tasks import digest, write


def table_rows(conditions):
    return [[str(row["k"]), f'{row["success_count"]}/10 ({row["success_rate"]:.0%})',
             f'{row["mean_return"]:.3f}', f'{row["mean_episode_length"]:.1f}',
             f'{row["mean_model_calls"]:.1f}', f'{row["mean_inference_seconds"]:.3f}'] for row in conditions]


def markdown_table(headers, rows):
    return ["| "+" | ".join(headers)+" |", "|"+"|".join(["---"]*len(headers))+"|"] + [
        "| "+" | ".join(row)+" |" for row in rows]


def html_table(headers, rows):
    return "<table><thead><tr>"+"".join(f"<th>{h}</th>" for h in headers)+"</tr></thead><tbody>"+"".join(
        "<tr>"+"".join(f"<td>{cell}</td>" for cell in row)+"</tr>" for row in rows)+"</tbody></table>"


def publish(project, run, output):
    data = json.loads((run/"comparison.json").read_text())
    verification = json.loads((run/"verification.json").read_text())
    assert verification["all_episodes_valid"] and verification["existing_results_unchanged"]
    assert verification["input_hash_check_exit"] == 0 and verification["source_files_unchanged"]
    conditions = data["conditions"]
    assert all(row["metrics_available"] and row["episode_count"] == 10 for row in conditions)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("videos", "plots", "contacts", "evidence"):
        (output/name).mkdir()
    for name in ("protocol.json", "comparison.json", "verification.json", "inputs.json",
                 "runtime-environment.json", "commands.jsonl", "command-status.jsonl",
                 "pre-input-hashes.json", "post-input-hashes.json"):
        shutil.copy2(run/name, output/"evidence"/name)
    shutil.copytree(run/"source", output/"evidence/source")
    shutil.copytree(run/"environment", output/"evidence/environment")
    shutil.copy2(__file__, output/"evidence/publish_metaworld_cadence.py")
    write(output/"evidence/reporting-environment.json", {
        "python": sys.version, "python_executable": sys.executable,
        "matplotlib": matplotlib.__version__, "opencv": cv2.__version__, "numpy": np.__version__})
    total_frames = 0
    for row in conditions:
        k = row["k"]
        contact_rows = []
        for episode in row["episodes"]:
            seed = episode["seed"]
            source = project/episode["video_path"]
            destination = output/"videos"/f"k{k}-{seed}.mp4"
            shutil.copy2(source, destination)
            assert digest(source) == digest(destination) == episode["video_sha256"]
            capture = cv2.VideoCapture(str(destination))
            assert capture.isOpened()
            declared_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            assert declared_count == episode["episode_length"]
            assert capture.get(cv2.CAP_PROP_FPS) == 80
            frame_indices = (0, declared_count//2, declared_count-1)
            samples = {}
            count = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if count in frame_indices:
                    small = cv2.resize(frame, (240, 240))
                    small = cv2.copyMakeBorder(small, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    outcome = "OK" if episode["success"] else "FAIL"
                    cv2.putText(small, f"{seed} {outcome} step {count}", (5, 21),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1, cv2.LINE_AA)
                    samples[count] = small
                count += 1
            capture.release()
            assert count == declared_count
            total_frames += count
            contact_rows.append(np.hstack([samples[index] for index in frame_indices]))
            cell = run/"episodes"/f"k{k}"/str(seed)
            target = output/"evidence/episodes"/f"k{k}"/str(seed)
            target.mkdir(parents=True)
            for name in ("audit.json", "cadence.json", "steps.json", "manifest.json", "exit.json"):
                shutil.copy2(cell/name, target/name)
            shutil.copy2(cell/"upstream/eval_info.json", target/"eval_info.json")
            shutil.copy2(run/f"k{k}-{seed}.log", target/"runtime.log")
        assert cv2.imwrite(str(output/"contacts"/f"k{k}.jpg"), np.vstack(contact_rows))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    labels = [f'k={row["k"]}' for row in conditions]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    colors = ["#9ca3af", "#0f8b8d", "#225db0"]
    for i, row in enumerate(conditions):
        rate = row["success_rate"]*100
        lo, hi = [value*100 for value in row["wilson_95"]]
        axes[0].bar(i, rate, color=colors[i])
        axes[0].errorbar(i, rate, yerr=[[max(0., rate-lo)], [max(0., hi-rate)]],
                         fmt="none", ecolor="#17253d", capsize=5)
        axes[0].text(i, 105, f'{row["success_count"]}/10', ha="center")
        axes[1].bar(i, row["mean_model_calls"], color=colors[i])
        axes[1].text(i, row["mean_model_calls"], f'{row["mean_model_calls"]:.1f}', ha="center", va="bottom")
    axes[0].axhline(90, linestyle="--", color="#dc6a3b")
    axes[0].set(xticks=range(3), xticklabels=labels, ylim=(0, 115), yticks=range(0, 101, 20),
                ylabel="Success rate (%)", title="Observed success · Wilson 95% intervals")
    axes[1].set(xticks=range(3), xticklabels=labels, ylabel="Mean model queries per episode",
                title="Realized observation opportunities")
    axes[1].margins(y=.2)
    fig.suptitle("Drawer-close · frozen SmolVLA · synchronized single camera")
    for suffix in ("svg", "png"):
        fig.savefig(output/"plots"/f"comparison.{suffix}", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
    max_steps = max(e["episode_length"] for row in conditions for e in row["episodes"])
    for ax, row, color in zip(axes, conditions, colors, strict=True):
        for i, e in enumerate(row["episodes"]):
            ax.hlines(i, 0, e["episode_length"], color="#d6dbe2", linewidth=3)
            ax.scatter(e["query_steps"], [i]*len(e["query_steps"]), color=color, s=13, zorder=3)
            ax.scatter([e["episode_length"]], [i], marker="|", color="#157344" if e["success"] else "#c3452c", s=90, zorder=3)
        ax.set(yticks=range(10), yticklabels=[str(e["seed"]) for e in row["episodes"]],
               ylabel=f'k={row["k"]}', xlim=(-3, max_steps+5))
        ax.invert_yaxis()
    axes[-1].set_xlabel("Executed environment steps · dots: model queries · end marker: success/timeout")
    fig.suptitle("Measured query schedules for every seed")
    for suffix in ("svg", "png"):
        fig.savefig(output/"plots"/f"query-timeline.{suffix}", dpi=160)
    plt.close(fig)

    recommended = data["recommended_k"]
    recommendation = (f"Use k={recommended}: it is the smallest tested execution horizon with at least 9/10 successes and ten valid episodes."
                      if recommended is not None else "No tested cadence met the prespecified ≥9/10 success criterion; no configuration is recommended from this screen.")
    matched = sum(pair["initial_hashes_match"] for pair in data["paired_initial_observations"])
    pairing = f"Initial camera/state hashes matched across all three cadences for {matched}/10 seeds."
    if matched != 10:
        seeds = ", ".join(str(pair["seed"]) for pair in data["paired_initial_observations"] if not pair["initial_hashes_match"])
        pairing += f" Mismatched seeds: {seeds}. They remain in the success denominators; their paired cadence comparisons are invalid and are listed in the evidence."
    headers = ["Execution k", "Success", "Mean return", "Mean steps", "Mean queries", "Mean inference s/episode"]
    summary_rows = table_rows(conditions)
    total_calls = sum(e["model_calls"] for row in conditions for e in row["episodes"])
    findings = [recommendation, pairing,
                f"All 30 episodes passed camera and cadence validation. Every one of {total_calls} model calls used exactly one real image and no placeholder images. All generated chunks had shape [1,50,4]; only their first k actions were executed.",
                "The environment captures and preprocesses observations each step. SmolVLA uses the current synchronized image/state only when its action queue is empty; intervening select_action calls consume queued actions. Query count is ceil(actual episode length/k), so use measured lengths rather than assuming an 80-step episode.",
                "This is an initial screen on the same seeds used to select drawer-close. Cadence affects the controller and the number of diffusion-noise draws; success changes cannot be attributed to temporal delay. Validate the chosen cadence on fresh seeds before studying delay. Ten successes in ten trials has a Wilson 95% interval of about 72.2–100%."]
    report = ["# Drawer-close synchronized action-cadence screen", "", "[Browser report and all 30 videos](index.html)", "",
              *markdown_table(headers, summary_rows), "", "## Recommendation and evidence", ""]
    for paragraph in findings:
        report += [paragraph, ""]
    report += ["## Frozen policy and execution settings", "",
               "Checkpoint: `lerobot/smolvla_metaworld@"+json.loads((run/"inputs.json").read_text())["checkpoint"]["resolved_revision"]+"`.", "",
               "Native policy overrides: `--policy.chunk_size=50 --policy.n_action_steps=k`. The queue slices the first k actions before insertion; there is no manual queue clearing, action blending, RTC, or architecture change. The denoising integration count remains `num_steps=10`, independent of execution k.", "",
               "Each cadence uses seeds 1000–1009, one independent CUDA process per seed, synchronous environments, batch size one, horizon 500, the fixed external corner2 camera, and `empty_cameras=0`. The checkpoint, preprocessing, action postprocessing, and four-dimensional live state are unchanged. No temporal delay was introduced.", "",
               "Every generated chunk is audited at its actual environment step. Selected-action hashes match the generated prefix in order, and queue lengths match native depletion/replenishment. Camera inputs are [1,3,512,512] with a true mask; state is normalized as [1,4] and padded to [1,32]. Frozen files and existing result trees were checked before and after; exact pins, source snapshots, commands, and environments are in evidence/.", "",
               "Known warnings: checkpoint metadata declares 6D state although live/normalizer state is 4D; upstream assigns a default job name and emits a torch_dtype deprecation notice. Full logs retain all notices. Execution and audit errors: zero.", "",
               "## Timing", "",
               "Inference timing is CUDA-synchronized around native action generation, excluding weight loading, action pops, and extra evidence hashing. Cold and steady-state means are separated below. Controller wall time spans the first action selection through the last environment step, including audit/preprocessing/simulation overhead between them; it excludes model loading. These rollouts run synchronously without real-time pacing.", "",
               *markdown_table(["k", "Cold inference ms", "Steady inference ms", "Mean controller wall s"], [
                   [str(row["k"]), f'{row["mean_cold_latency_ms"]:.1f}',
                    f'{row["mean_steady_latency_ms"]:.1f}' if row["mean_steady_latency_ms"] is not None else "n/a",
                    f'{row["mean_controller_wall_seconds"]:.3f}'] for row in conditions]), "",
               "## Per-seed results", ""]
    cards = []
    for row in conditions:
        k = row["k"]
        report += [f"### k={k}", ""]
        detail_rows = []
        videos = []
        for e in row["episodes"]:
            src = f'videos/k{k}-{e["seed"]}.mp4'
            status = "Success" if e["success"] else "Failure"
            steps = ", ".join(map(str, e["query_steps"]))
            detail_rows.append([str(e["seed"]), status, f'{e["return"]:.3f}', str(e["episode_length"]),
                                str(e["model_calls"]), steps, f"[Watch]({src})"])
            videos.append(f'<article><h3>Seed {e["seed"]} · {status}</h3><p>{e["episode_length"]} steps · {e["model_calls"]} queries</p><video controls preload="none" src="{src}"></video><p><a href="{src}">Open MP4</a> · <a href="evidence/episodes/k{k}/{e["seed"]}/cadence.json">Queue evidence</a></p></article>')
        report += markdown_table(["Seed", "Success", "Return", "Steps", "Queries", "Query steps", "Video"], detail_rows)+[""]
        cards.append(f'<section><h2>k={k} · {row["success_count"]}/10</h2><p>Mean length {row["mean_episode_length"]:.1f} steps; {row["mean_model_calls"]:.1f} queries.</p><details><summary>Show all ten rollout videos</summary><div class="grid">'+"".join(videos)+f'</div></details><p><a href="contacts/k{k}.jpg">First/middle/last-frame contact sheet</a></p></section>')
    report += ["## Videos and reproduction", "",
               "All 30 source MP4s use the same fixed external camera, encoded at 80 fps. The browser defaults to 0.25× inspection playback. Upstream recordings include the initial frame and omit the terminal post-step/autoreset frame; success comes from raw environment flags. All frames decode, and each frame count matches the actual executed step count.", "",
               "From the validated worktree, using its existing evaluation environment:", "", "```bash",
               "PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python scripts/screen_metaworld_cadence.py --run-id YOUR_NEW_RUN_ID", "```", "",
               "Build the report with the existing reporting environment (the evaluation environment is not modified):", "", "```bash",
               "PYTHONPATH=src MPLCONFIGDIR=/tmp/metaworld-cadence-mpl /home/dtc/miniconda3/envs/idl-vla/bin/python scripts/publish_metaworld_cadence.py --run artifacts/metaworld/cadence-screening/YOUR_NEW_RUN_ID --output results/YOUR_NEW_REPORT", "```", "",
               f'Raw run: `artifacts/metaworld/cadence-screening/{run.name}`. Existing push and task-screening results are unchanged. No outcome-based retry or filtering was used.', ""]
    (output/"report.md").write_text("\n".join(report))
    (output/"index.html").write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SmolVLA drawer-close cadence</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#17253d;background:#f6f3ec;max-width:1150px;margin:auto;padding:30px}h1{font-size:42px;line-height:1.15}section,header{background:white;padding:24px;margin:20px 0;border-radius:16px}a{color:#067a7c}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px}video,img{width:100%;height:auto}article{padding:12px;background:#f5f8fa;border-radius:12px}summary{cursor:pointer;font-weight:700;padding:14px}h3{margin:4px 0}p{margin:8px 0}.note{border-left:4px solid #e46d3c;padding:15px;background:#fff5e9}</style>
<header><h1>More frequent observation updates</h1><p>Drawer-close · frozen SmolVLA · synchronized single camera · generated chunks of 50 actions</p><p><a href="report.md">Detailed results</a> · <a href="evidence/comparison.json">Full data</a></p><label>Video inspection speed <select id="speed"><option value="0.25" selected>0.25×</option><option value="0.5">0.5×</option><option value="1">1× (80 fps)</option></select></label><p>Fixed external corner2 view. Playback speed changes viewing only.</p></header>
<section><h2>Ten fixed seeds per cadence</h2><div class="scroll">'''+html_table(headers, summary_rows)+'''</div><img src="plots/comparison.svg" alt="Cadence success rates and realized model query counts"></section><section><h2>Recommendation and interpretation</h2>'''+"".join(f"<p>{paragraph}</p>" for paragraph in findings)+'''</section><section><h2>Measured query schedules</h2><img src="plots/query-timeline.svg" alt="Actual model queries and episode endings for all 30 runs"></section>'''+"".join(cards)+'''<script>const speed=document.getElementById('speed');const videos=document.querySelectorAll('video');function setSpeed(){videos.forEach(v=>v.playbackRate=Number(speed.value));}speed.addEventListener('change',setSpeed);videos.forEach(v=>v.addEventListener('loadedmetadata',setSpeed));setSpeed();</script></html>''')

    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ("href", "src"):
                    assert (output/value).is_file(), value

    Links().feed((output/"index.html").read_text())
    result = {"all_html_links_exist": True, "video_count": 30,
              "fully_decoded_frames": total_frames, "model_calls": total_calls,
              "video_hashes_match": True, "video_lengths_match_steps": True,
              "reporting_source_sha256": digest(Path(__file__)), "recommended_k": recommended}
    write(output/"evidence/publication-verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(Path(__file__).resolve().parents[1], args.run.resolve(), args.output.resolve())
