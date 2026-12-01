"""Create the project report from the verified scores and checkpoint histories."""
from pathlib import Path
import csv
import json

root=Path(__file__).resolve().parent
results=json.loads((root/"summary.json").read_text())
jobs=json.loads((root/"training-runs.json").read_text())
rows=list(csv.DictReader((root/"tasks.csv").open()))
arm_names={"button":"Button specialist","all":"34-task matcher","without-faucet":"33-task matcher (faucet held out)"}
lines=[
"# Training on all 34 v2 manipulation tasks",
"",
"The experiment compares a button-press specialist with a matcher trained on every v2 task. A third matcher excludes faucet opening from training, normalization, and checkpoint selection to test transfer to a new task. SmolVLA stayed frozen. These numbers measure image-age estimation on recorded rollouts.",
"",
"## Held-out delay error",
"",
"Scores are mean absolute errors in milliseconds. Each eligible episode contributes equally within its task, and each task contributes equally to the multi-task average. Values are averaged over three training seeds. Lower is better.",
"",
"| Test condition | Episodes | Decisions or steps | Button specialist | 34-task matcher | 33-task matcher |",
"|---|---:|---:|---:|---:|---:|"]
for group,rowname,metric in (("button","Top-down button press, policy decisions including startup","all_queries"),("button","Top-down button press, post-startup policy decisions","queries"),("all_tasks","All 34 tasks, policy decisions including startup","all_queries"),("all_tasks","Tasks with eligible post-startup policy decisions","queries"),("faucet","Faucet opening, policy decisions including startup","all_queries"),("faucet","Faucet opening, post-startup policy decisions","queries"),("button_k16","Top-down button press, 16-action cadence","queries"),("all_tasks","All 34 tasks, every recorded step","all_steps")):
    r=results[group][metric]
    lines.append("| "+" | ".join([rowname,f"{r['eligible_episodes']:,}",f"{r['count']:,}"]+[f"{r['arms'][a]['mae_ms']:.2f}" for a in arm_names])+" |")
lines.extend(["",
    f"The full matcher had lower average policy-query error including startup than the button specialist on {results['all_beats_specialist_tasks']} of the 34 tasks. The full matcher's faucet result measures performance on new starting positions of a task used in training. The 33-task matcher's faucet result measures transfer to a task it never trained or validated on. Faucet closing remains in the 33-task training set, so this tests transfer within a familiar family of manipulation tasks.",
    "",
    "## Training protocol","",
    "| Training arm | Available training episodes | Episodes with a match in recorded history | Available development episodes |",
    "|---|---:|---:|---:|"])
for arm,label in arm_names.items():
    j=jobs[f"{arm}-1729"]
    lines.append(f"| {label} | {j['eligible_of']:,} | {j['train_episodes']:,} | {j['dev_episodes']:,} |")
lines.extend(["",
    "- Dataset revision 21c0fb475bcb5938b0b0400373022d6fbf027315 contains 10,200 episodes. Start-position indices 0–11 train, 12–15 select checkpoints, and 16–19 test. All three action cadences (16, 24 and 32 steps), five baseline delays, and both successes and failures were retained.",
    "- Every arm used the same v1 delay-matcher architecture, frozen ImageNet ResNet-18 encoder, optimizer and initialization seeds (1729, 1730 and 1731). Each run made 1,920 AdamW updates at a learning rate of 0.0003 on batches of 128, or 245,760 training examples. For a given budget the specialist sees each eligible button episode more often.",
    "- Episodes were sampled in shuffled cycles. A training step was sampled uniformly from those whose labeled capture has an available state in that episode. The estimator used the delivered image, robot states through the current step, and actions through the previous step. The source-position auxiliary target used the state associated with the image age. The simulator age label is capped at 300 ms. History normalization was fitted separately on the permitted training episodes for each arm.",
    "- Every 320 updates, models were scored at policy queries on development tasks seen by that arm. The saved checkpoint minimized task- and episode-balanced delay error; no test labels were used to pick a checkpoint. Primary test results use policy queries at step 34 or later, when the original 35-class matcher can access every candidate state. Coffee-button and handle-press had zero post-startup test queries. The post-startup aggregate therefore spans 32 tasks. The inclusive policy-query score covers all 34 and all 2,040 test episodes. At startup, the original matcher can predict ages only up to the length of the available robot history, even when the supplied camera image predates that history.",
    "- All arms were scored on identical held-out frames. The specialist was also evaluated on the other 33 tasks; those are unseen tasks for that model. Per-task results use four held-out position seeds, so small differences on any one task merit caution. Frozen-policy task success was not re-evaluated.",
    "",
    "## Reproduction and saved outputs","",
    "On dtc-3090 the experiment is under `/home/dtc/Academics/Fall_2026/IDL_code/Project/Async_Calib_VLA/artifacts/estimators/v2-multitask`. Its scores directory holds all nine trained checkpoints and the per-episode test records. In the idl-vla-metaworld environment, set PYTHONPATH to the project src directory, work from the experiment directory, and run:",
    "",
    "```bash","python cache.py","python run.py train button all without-faucet","python run.py test button all without-faucet","python report_scores.py","python verify.py","```","",
    "Episode downloads were verified against the published SHA-256 digests. The loader checked each age against the capture and drop schedule and verified that reused images were pixel-identical before caching the frozen features. The audit compares selected predictions with the original single-query online estimator.",
    "",
    "[Per-task chart](task-comparison.png) · [Per-task results](tasks.csv) · [Score breakdowns and training-seed results](summary.json) · [Validation histories](training-runs.json) · [Checkpoint digests](checkpoint-hashes.json) · [Pinned dataset](https://huggingface.co/datasets/pmishra3/async-calib-vla-delay/tree/21c0fb475bcb5938b0b0400373022d6fbf027315)"])
(root/"report.md").write_text("\n".join(lines)+"\n")
