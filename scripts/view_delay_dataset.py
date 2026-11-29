"""Play stored delay-dataset episodes from the npz files.

One task and one starting position at a time. Five baseline rows, three k
columns. Frames are read from the episode file when the page asks for them.
Nothing is pre-rendered.
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

ROOT = Path("/home/mrsd/Async_Calib_VLA/artifacts/delay_dataset")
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
BASELINES = (0, 50, 100, 150, 200)
KS = (16, 24, 32)
STEP_MS = 12.5

STYLE = """
:root{--bg:#0c0f14;--panel:#161b22;--panel-2:#1c232d;--line:#2c3544;--text:#e7ecf3;--muted:#9aa6b8;--amber:#f0b45a;--ok:#8dcea0;--bad:#f0a0a0;--est:#f0b45a;--true:#8ec8ff;--wait:#7d8796}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 ui-sans-serif,system-ui,sans-serif}
.top{position:sticky;top:0;z-index:5;display:flex;align-items:center;justify-content:space-between;gap:16px;padding:12px 24px;background:rgba(12,15,20,.94);border-bottom:1px solid var(--line)}
.brand{font-weight:650}
nav{display:flex;gap:18px}
nav a{color:var(--amber);text-decoration:none;font-size:14px}
nav a.here{color:var(--text)}
nav a:hover{text-decoration:underline}
main{max-width:1180px;margin:0 auto;padding:22px 24px 72px}
h2{font-size:18px;margin:32px 0 12px;font-weight:650}
.lede{color:var(--muted);margin:0 0 14px;max-width:72ch}
.note{color:var(--muted);font-size:13px;margin:8px 0}
.terms{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:8px}
.term{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.term h3{margin:0 0 4px;font-size:14px;color:var(--amber)}
.term p{margin:0;color:var(--muted);font-size:13px}
.legend{display:flex;gap:18px;align-items:center;margin:12px 0 0;color:var(--muted);font-size:13px}
.swatch{width:18px;height:3px;display:inline-block;margin-right:6px;vertical-align:middle;border-radius:2px}
.swatch.est{background:var(--est)}.swatch.true{background:var(--true)}
.claim{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:0 0 10px}
.claim h3{margin:0 0 6px;font-size:16px;line-height:1.35}
.claim .why{margin:0 0 10px;color:var(--muted);font-size:14px}
.evidence{background:var(--panel-2);border-radius:8px;padding:10px 12px;color:var(--text);font-size:14px;overflow-x:auto}
.evidence p{margin:0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}
th{text-align:left;color:var(--muted);font-weight:600;padding:2px 10px 6px 0;white-space:nowrap}
td{padding:5px 10px 5px 0;border-top:1px solid var(--line);vertical-align:top}
th.num,td.num{text-align:right}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;margin:0 0 8px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.stat b{display:block;font-size:26px;font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.stat span{color:var(--muted);font-size:12px}
.subhead{font-size:14px;margin:18px 0 8px}
.miss-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-top:8px}
.miss{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.miss h3{margin:0;font-size:14px;color:var(--amber)}
.miss .count{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums;margin:2px 0}
.miss p{margin:6px 0 0;color:var(--muted);font-size:13px}
.tasks{display:flex;flex-wrap:wrap;gap:4px}
.tasks span{background:var(--panel-2);border-radius:999px;padding:2px 8px}
.tasks b{color:var(--text);font-weight:650}
.filters{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;position:sticky;top:53px;z-index:4;background:var(--bg);padding:10px 0 12px}
label{display:flex;flex-direction:column;gap:4px;color:var(--muted);font-size:12px}
select{font:14px ui-sans-serif,system-ui,sans-serif;background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:7px 8px;min-width:180px}
.count{margin-left:auto;color:var(--muted);font-size:13px;align-self:center}
.grid-wrap{overflow-x:auto}
.grid{display:grid;grid-template-columns:76px repeat(3,minmax(220px,1fr));gap:10px;align-items:start;min-width:760px}
.colhead,.corner{font-size:12px;font-weight:650;color:var(--muted);text-align:center}
.corner{text-align:left;align-self:end}
.rowhead{align-self:center;color:var(--amber);font-size:13px;font-weight:650}
.cell{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px}
figure{margin:0}
img{width:100%;max-height:200px;object-fit:contain;background:#000;border-radius:4px;display:block}
.badge,.line{font-size:12px;font-weight:650}
.ok,.ok .badge{color:var(--ok)}.bad,.bad .badge{color:var(--bad)}.wait{color:var(--wait)}
.age{font-size:12px;margin-top:4px}
canvas{width:100%;height:40px;display:block;background:#000;border-radius:4px;margin-top:6px}
.missing{border:1px dashed var(--line);border-radius:6px;min-height:72px;padding:8px}
section{scroll-margin-top:64px}
@media(max-width:720px){main{padding:16px}.top{padding:12px 16px}}
"""

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Delay dataset</title>
<style>""" + STYLE + """</style>
<header class="top"><div class="brand">Delay dataset</div><nav><a class="here" href="/">Dataset</a><a href="/control">Control</a></nav></header>
<main>
<p class="lede">Rows are the Baseline. Columns are the Cadence. The number on each frame is the Age. The white line is the current step.</p>
<div class="filters">
<label>Task <select id="task"></select></label>
<label>Position <select id="pos"></select></label>
<span id="count" class="count"></span>
</div>
<div class="grid-wrap"><div id="grid" class="grid"></div></div>
</main>
<script>
const task = document.getElementById("task");
const pos = document.getElementById("pos");
const grid = document.getElementById("grid");
const count = document.getElementById("count");
const baselines = [0, 50, 100, 150, 200];
const ks = [16, 24, 32];
let token = 0;
for (let i = 0; i < 20; i++) {
  const opt = document.createElement("option");
  opt.value = i;
  opt.textContent = i >= 16 ? "Test position " + i : i + (i <= 11 ? " train" : " dev");
  pos.appendChild(opt);
}
function spark(canvas, ages, frame) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width = canvas.clientWidth * 2;
  const h = canvas.height = 72;
  ctx.clearRect(0, 0, w, h);
  if (!ages.length) return;
  const max = Math.max(...ages, 1);
  ctx.beginPath();
  ages.forEach((age, i) => {
    const x = ages.length === 1 ? 0 : (i / (ages.length - 1)) * (w - 2) + 1;
    const y = h - 4 - (age / max) * (h - 8);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#fc8";
  ctx.lineWidth = 2;
  ctx.stroke();
  const x = ages.length === 1 ? 1 : (frame / (ages.length - 1)) * (w - 2) + 1;
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, h);
  ctx.stroke();
}
async function play(cell, name, position, k, ms, generation) {
  const response = await fetch(`/api/episode?task=${name}&pos=${position}&k=${k}&b=${ms}`);
  const data = await response.json();
  if (generation !== token) return;
  const figure = cell.querySelector("figure");
  if (!data.ok) {
    figure.className = "missing";
    figure.innerHTML = "<div class='badge'>Not collected yet</div>";
    return;
  }
  figure.className = data.success ? "ok" : "bad";
  figure.innerHTML = `<div class="badge">${data.success ? "Success" : "Failure"}</div><img alt=""><div class="age"></div><canvas></canvas>`;
  const img = figure.querySelector("img");
  const age = figure.querySelector(".age");
  const canvas = figure.querySelector("canvas");
  let frame = 0;
  async function tick() {
    if (generation !== token || !figure.isConnected) return;
    const jpeg = await fetch(`/api/frame?task=${name}&pos=${position}&k=${k}&b=${ms}&t=${frame}`);
    if (generation !== token) return;
    const blob = await jpeg.blob();
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    img.dataset.url = URL.createObjectURL(blob);
    img.src = img.dataset.url;
    const shown = data.ages_ms[frame];
    const steps = shown / 12.5;
    const stepText = Math.abs(steps - Math.round(steps)) < 1e-6 ? String(Math.round(steps)) : steps.toFixed(1);
    age.textContent = stepText + (stepText === "1" ? " step · " : " steps · ") + (Number.isInteger(shown) ? shown : shown.toFixed(1)) + " ms";
    spark(canvas, data.ages_ms, frame);
    frame = (frame + 1) % data.steps;
    setTimeout(tick, 50);
  }
  tick();
}
async function show() {
  const generation = ++token;
  const catalog = await (await fetch("/api/tasks")).json();
  const current = task.value;
  task.replaceChildren();
  for (const item of catalog.tasks) {
    const opt = document.createElement("option");
    opt.value = item.name;
    opt.textContent = `${item.done}/300 · ${item.name}`;
    task.appendChild(opt);
  }
  if ([...task.options].some(opt => opt.value === current)) task.value = current;
  count.textContent = catalog.done + " / " + catalog.total + " episodes";
  grid.replaceChildren();
  const head = document.createElement("div");
  head.className = "corner";
  head.textContent = "Baseline";
  grid.appendChild(head);
  for (const k of ks) {
    const col = document.createElement("div");
    col.className = "colhead";
    col.textContent = "Cadence " + k;
    grid.appendChild(col);
  }
  for (const ms of baselines) {
    const row = document.createElement("div");
    row.className = "rowhead";
    row.textContent = ms + " ms";
    grid.appendChild(row);
    for (const k of ks) {
      const cell = document.createElement("div");
      cell.className = "cell";
      cell.innerHTML = "<figure class='missing'><div class='badge'>Loading</div></figure>";
      grid.appendChild(cell);
      play(cell, task.value, pos.value, k, ms, generation);
    }
  }
}
task.addEventListener("change", show);
pos.addEventListener("change", show);
show();
setInterval(async () => {
  const catalog = await (await fetch("/api/tasks")).json();
  count.textContent = catalog.done + " / " + catalog.total + " episodes";
}, 5000);
</script>
"""


CONTROL = Path("/home/mrsd/Async_Calib_VLA/artifacts/delay_control")

CONTROL_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Delay control</title>
<style>""" + STYLE + """#headline{font-size:20px;color:var(--text);margin:0 0 14px;max-width:72ch}</style>
<header class="top"><div class="brand">Delay control</div><nav><a href="#glossary">Glossary</a><a href="#claims">Claims</a><a href="#results">Results</a><a href="#episodes">Episodes</a><a href="/">Dataset</a></nav></header>
<main>
<section id="glossary">
<h2>Glossary</h2>
<div class="terms">
<article class="term"><h3>Age</h3><p>How old the delivered image is, in simulator steps. One step is 12.5 ms.</p></article>
<article class="term"><h3>Baseline</h3><p>The Age at the start of an episode: 0, 50, 100, 150, or 200 ms. A row of the grid.</p></article>
<article class="term"><h3>Cadence</h3><p>How many steps the policy runs before it looks again: 16, 24, or 32. A column of the grid.</p></article>
<article class="term"><h3>Test position</h3><p>A start numbered 16, 17, 18, or 19. The weights were not fit on these starts, and the checkpoint was not chosen on them.</p></article>
<article class="term"><h3>Uncorrected</h3><p>The policy sees the delayed image and the arm reading from now, and the action chunk starts at index 0. This is the episode in the dataset.</p></article>
<article class="term"><h3>True age</h3><p>The Age from the camera schedule. The policy sees the arm reading from that moment, and the chunk is entered at min(step, Age).</p></article>
<article class="term"><h3>Estimate</h3><p>The model's Age, applied the same way as the True age.</p></article>
<article class="term"><h3>Recoverable</h3><p>Uncorrected fails and True age succeeds.</p></article>
<article class="term"><h3>Estimate saves</h3><p>A Recoverable episode on which the Estimate also succeeds.</p></article>
<article class="term"><h3>Estimate too old</h3><p>On a Recoverable episode the Estimate does not save, the mean Estimate is more than 1 step above the True age.</p></article>
<article class="term"><h3>Estimate too young</h3><p>On a Recoverable episode the Estimate does not save, the mean Estimate is more than 1 step below the True age.</p></article>
<article class="term"><h3>Estimate close</h3><p>On a Recoverable episode the Estimate does not save, the mean Estimate is within 1 step of the True age.</p></article>
<article class="term"><h3>Both fail</h3><p>Uncorrected fails and True age fails.</p></article>
<article class="term"><h3>Both succeed</h3><p>Uncorrected succeeds and True age succeeds.</p></article>
<article class="term"><h3>True age loses</h3><p>Uncorrected succeeds and True age fails.</p></article>
<article class="term"><h3>Capped</h3><p>The chunk entry did not fit in the 50 actions. A Capped episode is left out of Recoverable, Both fail, Both succeed, and True age loses.</p></article>
</div>
<p class="legend"><span><span class="swatch est"></span>Estimate</span><span><span class="swatch true"></span>True age</span></p>
</section>
<section id="claims">
<h2>Claims</h2>
<article class="claim">
<h3>The Estimate saves Recoverable episodes, and the share rises with the Baseline.</h3>
<p class="why">The question for the grid was whether the Estimate reaches the success the True age reaches.</p>
<div class="evidence" id="claim-saves"></div>
</article>
<article class="claim">
<h3>The Estimate's Age error stays about the same length at every Baseline.</h3>
<p class="why">A longer Baseline does not make the Estimate more accurate. The same gap is a smaller part of a longer True age, which is why the share of Recoverable episodes rises with the Baseline. The gap below leaves out the first query, because the chunk entry at step 0 is 0 for both the Estimate and the True age.</p>
<div class="evidence" id="claim-gaps"></div>
</article>
<article class="claim">
<h3>Both fail and True age loses are not an Estimate failure.</h3>
<p class="why">The True age is the ceiling of this correction. A 0 ms Baseline is a different question: how many episodes fail when the camera is already current.</p>
<div class="evidence" id="claim-other"></div>
</article>
<article class="claim">
<h3>On the first seven tasks, the Estimate matched the True age.</h3>
<p class="evidence">Before the full grid, seven tasks were run at Baseline 200 ms and Cadence 24, on the four Test positions. On the four tasks where the True age beat Uncorrected, the counts were Uncorrected 4/16, Estimate 12/16, True age 12/16. On bin-picking, door-lock, and plate-slide-back the True age did not beat Uncorrected, and the Estimate matched the True age there too. One Uncorrected rerun, bin-picking at Test position 17, succeeded where the dataset episode failed. The grid uses the dataset episode.</p>
</article>
<article class="claim">
<h3>On the dataset episodes at the Test positions, the Age error is a few steps.</h3>
<p class="evidence">Across 416,213 steps, the Estimate's Age is 3.59 steps from the True age on average. The mean Estimate minus the True age is +0.26 steps. On 20.2% of steps the Estimate is more than 4 steps below the True age.</p>
</article>
<article class="claim">
<h3>The chunk entry is min(step, Age).</h3>
<p class="evidence">Warmup holds the arm with a zero action, so at step 0 the arm is still at the start of the plan while the photo is already old. Entering the chunk at the full Age on that first query made the True age fail episodes Uncorrected solved. The grid enters the chunk at min(step, Age). A Cadence of 32 can enter at most 18 steps, because the chunk has 50 actions. <span id="claim-capped"></span></p>
</article>
</section>
<section id="results">
<h2>Results</h2>
<p id="headline"></p>
<div id="stats" class="stats"></div>
<p id="capped-note" class="note"></p>
<div id="strip"></div>
<div id="misses"></div>
</section>
<section id="episodes">
<h2>Episodes</h2>
<p class="legend"><span><span class="swatch est"></span>Estimate</span><span><span class="swatch true"></span>True age</span><span>The white line is the current step.</span></p>
<div class="filters">
<label>Task <select id="task"></select></label>
<label>Test position <select id="pos"></select></label>
</div>
<div class="grid-wrap"><div id="grid" class="grid"></div></div>
</section>
</main>
<script>
const task = document.getElementById("task");
const pos = document.getElementById("pos");
const grid = document.getElementById("grid");
const strip = document.getElementById("strip");
const baselines = [0, 50, 100, 150, 200];
const ks = [16, 24, 32];
let token = 0;
let built = "";
for (const position of [16, 17, 18, 19]) {
  const opt = document.createElement("option");
  opt.value = position;
  opt.textContent = "Test position " + position;
  pos.appendChild(opt);
}
function sparkAge(canvas, ages, frame) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width = canvas.clientWidth * 2;
  const h = canvas.height = 72;
  ctx.clearRect(0, 0, w, h);
  if (!ages.length) return;
  const max = Math.max(...ages, 1);
  ctx.beginPath();
  ages.forEach((age, i) => {
    const x = ages.length === 1 ? 1 : (i / (ages.length - 1)) * (w - 2) + 1;
    const y = h - 4 - (age / max) * (h - 8);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#fc8";
  ctx.lineWidth = 2;
  ctx.stroke();
  cursor(ctx, w, h, frame, ages.length - 1);
}
function cursor(ctx, w, h, frame, end) {
  if (frame === undefined || frame === null || end <= 0) return;
  const x = (frame / end) * (w - 2) + 1;
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, h);
  ctx.stroke();
}
function spark(canvas, queries, frame, steps) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width = canvas.clientWidth * 2;
  const h = canvas.height = 56;
  ctx.clearRect(0, 0, w, h);
  if (!queries.length) return;
  const end = Math.max(steps || 0, ...queries.map(query => query.step), 1);
  function xOf(step) { return (step / end) * (w - 2) + 1; }
  function stroke(key, color) {
    ctx.beginPath();
    queries.forEach((query, i) => {
      const x = xOf(query.step);
      const y = h - 4 - (query[key] / 24) * (h - 8);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  stroke("true_age", "#8cf");
  stroke("age", "#fc8");
  cursor(ctx, w, h, frame, end);
}
async function play(figure, name, position, k, ms, generation) {
  const response = await fetch(`/api/episode?task=${name}&pos=${position}&k=${k}&b=${ms}`);
  const data = await response.json();
  if (generation !== token) return;
  if (!data.ok) {
    figure.innerHTML = "<div class='badge wait'>No Uncorrected episode</div>";
    return;
  }
  figure.className = data.success ? "ok" : "bad";
  figure.innerHTML = `<div class="badge">Uncorrected: ${data.success ? "Success" : "Failure"}</div><img alt=""><div class="age"></div><canvas></canvas>`;
  const img = figure.querySelector("img");
  const age = figure.querySelector(".age");
  const canvas = figure.querySelector("canvas");
  let frame = 0;
  async function tick() {
    if (generation !== token || !figure.isConnected) return;
    const jpeg = await fetch(`/api/frame?task=${name}&pos=${position}&k=${k}&b=${ms}&t=${frame}`);
    if (generation !== token) return;
    const blob = await jpeg.blob();
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    img.dataset.url = URL.createObjectURL(blob);
    img.src = img.dataset.url;
    const shown = data.ages_ms[frame];
    const steps = shown / 12.5;
    const stepText = Math.abs(steps - Math.round(steps)) < 1e-6 ? String(Math.round(steps)) : steps.toFixed(1);
    age.textContent = stepText + (stepText === "1" ? " step · " : " steps · ") + (Number.isInteger(shown) ? shown : shown.toFixed(1)) + " ms";
    const cell = figure.parentElement;
    cell._steps = data.steps;
    cell._frame = frame;
    sparkAge(canvas, data.ages_ms, frame);
    const trace = cell.querySelector("canvas.trace");
    if (trace && cell._queries) spark(trace, cell._queries, frame, data.steps);
    frame = (frame + 1) % data.steps;
    setTimeout(tick, 80);
  }
  tick();
}
function controllerLine(row, name) {
  if (!row) return `<div class="line wait">${name}: waiting</div>`;
  const word = row.success ? "Success" : "Failure";
  const cap = row.capped ? " · Capped" : "";
  return `<div class="line ${row.success ? "ok" : "bad"}">${name}: ${word} · ${row.steps} steps${cap}</div>`;
}
async function show() {
  if (!task.options.length) {
    const catalog = await (await fetch("/api/tasks")).json();
    for (const item of catalog.tasks) {
      const opt = document.createElement("option");
      opt.value = item.name;
      opt.textContent = item.name;
      task.appendChild(opt);
    }
  }
  const key = task.value + ":" + pos.value;
  if (built !== key) {
    const generation = ++token;
    built = key;
    grid.replaceChildren();
    const head = document.createElement("div");
    head.className = "corner";
    head.textContent = "Baseline";
    grid.appendChild(head);
    for (const k of ks) {
      const col = document.createElement("div");
      col.className = "colhead";
      col.textContent = "Cadence " + k;
      grid.appendChild(col);
    }
    for (const ms of baselines) {
      const row = document.createElement("div");
      row.className = "rowhead";
      row.textContent = ms + " ms";
      grid.appendChild(row);
      for (const k of ks) {
        const cell = document.createElement("div");
        cell.className = "cell";
        cell.dataset.k = k;
        cell.dataset.b = ms;
        cell.innerHTML = "<figure></figure><div class='lines'></div>";
        grid.appendChild(cell);
        play(cell.querySelector("figure"), task.value, pos.value, k, ms, generation);
      }
    }
  }
  const generation = token;
  const report = await (await fetch(`/api/control?task=${task.value}&pos=${pos.value}`)).json();
  if (generation !== token) return;
  for (const item of report.cells) {
    const cell = grid.querySelector(`[data-k="${item.k}"][data-b="${item.baseline_ms}"]`);
    const lines = cell.querySelector(".lines");
    const trace = (item.estimate || item.oracle || {}).queries || [];
    cell._queries = trace;
    let traceCanvas = lines.querySelector(".trace");
    if (!traceCanvas) {
      lines.innerHTML = controllerLine(item.estimate, "Estimate") + controllerLine(item.oracle, "True age") + "<canvas class='trace'></canvas>";
      traceCanvas = lines.querySelector(".trace");
    } else {
      const rows = lines.querySelectorAll(".line");
      if (rows.length === 2) {
        rows[0].outerHTML = controllerLine(item.estimate, "Estimate");
        rows[1].outerHTML = controllerLine(item.oracle, "True age");
      }
    }
    if (trace.length) spark(traceCanvas, trace, cell._frame, cell._steps);
  }
  const summary = await (await fetch("/api/control-summary")).json();
  if (generation !== token || !summary.pools) return;
  const outcomes = summary.outcomes || {};
  const saved = outcomes.estimate_saves || 0;
  const recoverable = outcomes.recoverable || 0;
  const byBaseline = summary.outcomes_by_baseline || {};
  const pct = (part, whole) => whole ? Math.round(100 * part / whole) : 0;
  const table = (headers, rows) => {
    const head = "<tr>" + headers.map((header, index) => `<th class="${index ? "num" : ""}">${header}</th>`).join("") + "</tr>";
    const body = rows.map(row => "<tr>" + row.map((cell, index) => `<td class="${index ? "num" : ""}">${cell}</td>`).join("") + "</tr>").join("");
    return `<table>${head}${body}</table>`;
  };
  const bothFail = outcomes.both_fail || 0;
  const bothSucceed = outcomes.both_succeed || 0;
  const trueAgeLoses = outcomes.true_age_loses || 0;
  const counted = recoverable + bothFail + bothSucceed + trueAgeLoses;
  const byBaselineText = [0, 50, 100, 150, 200].map(ms => {
    const item = byBaseline[String(ms)] || {estimate_saves: 0, recoverable: 0};
    return `${pct(item.estimate_saves, item.recoverable)}% at Baseline ${ms} ms`;
  }).join(", ");
  document.getElementById("headline").textContent =
    `The Estimate saves ${pct(saved, recoverable)}% of Recoverable episodes: ${byBaselineText}.`;
  const saveRows = [0, 50, 100, 150, 200].map(ms => {
    const item = byBaseline[String(ms)] || {estimate_saves: 0, recoverable: 0};
    return [`${ms} ms`, `${item.estimate_saves}/${item.recoverable} (${pct(item.estimate_saves, item.recoverable)}%)`];
  });
  saveRows.push(["Every Baseline", `${saved}/${recoverable} (${pct(saved, recoverable)}%)`]);
  document.getElementById("claim-saves").innerHTML = table(["Baseline", "Estimate saves"], saveRows);
  const gaps = summary.age_gaps || {};
  const gapRows = [0, 50, 100, 150, 200].map(ms => {
    const gap = gaps[String(ms)];
    if (!gap || gap.all_abs_steps === null) return null;
    return [
      `${ms} ms`,
      `${gap.all_abs_steps} steps`,
      `${gap.recoverable_saved_abs_steps} steps (${gap.recoverable_saved_n})`,
      `${gap.recoverable_missed_abs_steps} steps (${gap.recoverable_missed_n})`,
    ];
  }).filter(Boolean);
  document.getElementById("claim-gaps").innerHTML = gapRows.length
    ? table(["Baseline", "Every episode", "Estimate saves", "Estimate does not save"], gapRows)
    : "";
  const at200 = byBaseline["200"] || {};
  document.getElementById("claim-other").innerHTML = table(
    ["", "Baseline 200 ms", "Every Baseline"],
    [
      ["Both fail", at200.both_fail ?? "", bothFail],
      ["True age loses", at200.true_age_loses ?? "", trueAgeLoses],
      ["Both succeed", at200.both_succeed ?? "", bothSucceed],
      ["Recoverable", at200.recoverable ?? "", recoverable],
      ["Estimate saves", `${at200.estimate_saves ?? 0}/${at200.recoverable ?? 0}`, `${saved}/${recoverable}`],
    ]
  );
  document.getElementById("claim-capped").textContent =
    `Capped episodes in the grid: ${summary.capped_episodes}.`;
  document.getElementById("stats").innerHTML = [
    [`${pct(saved, recoverable)}%`, `Estimate saves ${saved}/${recoverable}`],
    [`${pct(recoverable, counted)}%`, "Recoverable"],
    [`${pct(bothFail, counted)}%`, "Both fail"],
    [`${pct(bothSucceed, counted)}%`, "Both succeed"],
    [`${pct(trueAgeLoses, counted)}%`, "True age loses"],
  ].map(([value, label]) => `<div class="stat"><b>${value}</b><span>${label}</span></div>`).join("");
  document.getElementById("capped-note").textContent = `Capped episodes: ${summary.capped_episodes}. A Capped episode is left out of these counts.`;
  const outcomeRows = [0, 50, 100, 150, 200].map(ms => {
    const item = byBaseline[String(ms)];
    if (!item) return null;
    return [
      `${ms} ms`,
      `${item.estimate_saves}/${item.recoverable} (${pct(item.estimate_saves, item.recoverable)}%)`,
      item.both_fail,
      item.both_succeed,
      item.true_age_loses,
    ];
  }).filter(Boolean);
  const poolRows = summary.pools.map(pool => [
    `${pool.baseline_ms} ms`,
    String(pool.k),
    `${pool.uncorrected_for_oracle[0]}/${pool.uncorrected_for_oracle[1]}`,
    `${pool.estimate[0]}/${pool.estimate[1]}`,
    `${pool.oracle[0]}/${pool.oracle[1]}`,
  ]);
  strip.innerHTML =
    `<h3 class="subhead">By Baseline</h3>${table(["Baseline", "Estimate saves", "Both fail", "Both succeed", "True age loses"], outcomeRows)}` +
    `<h3 class="subhead">By Baseline and Cadence</h3>${table(["Baseline", "Cadence", "Uncorrected", "Estimate", "True age"], poolRows)}`;
  const misses = summary.misses || {};
  const taskLine = (group) => `<span class="tasks">${Object.entries((group && group.tasks) || {}).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([name, count]) => `<span>${name} <b>${count}</b></span>`).join("")}</span>`;
  const oldGroup = misses.estimate_too_old || {count: 0};
  const youngGroup = misses.estimate_too_young || {count: 0};
  const closeGroup = misses.estimate_close || {count: 0};
  const missed = (oldGroup.count || 0) + (youngGroup.count || 0) + (closeGroup.count || 0);
  const example = misses.close_example;
  const exampleText = example
    ? `<p class="note">At Baseline ${example.baseline_ms} ms, Test position ${example.position}, Cadence ${example.k}, ${example.task} is Estimate close: no query is more than 4 steps from the True age. The True age succeeds at step ${example.true_age_steps}. The Estimate runs to step ${example.estimate_steps}.</p>`
    : "";
  const missCard = (title, group) => `<article class="miss"><h3>${title}</h3><div class="count">${group.count || 0}</div>${taskLine(group)}</article>`;
  document.getElementById("misses").innerHTML =
    `<h3 class="subhead">The Estimate does not save ${missed} Recoverable episodes</h3>` +
    `<div class="miss-grid">${missCard("Estimate too old", oldGroup)}${missCard("Estimate too young", youngGroup)}${missCard("Estimate close", closeGroup)}</div>` +
    exampleText;
}
task.addEventListener("change", () => { built = ""; show(); });
pos.addEventListener("change", () => { built = ""; show(); });
show();
setInterval(show, 5000);
</script>
"""


def control_index() -> tuple[dict, dict]:
    stored_path = CONTROL / "stored_success.json"
    stored = {}
    if stored_path.exists():
        for row in json.loads(stored_path.read_text()):
            stored[(row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"]))] = row
    corrected = {}
    grid_path = CONTROL / "grid.jsonl"
    if grid_path.exists():
        for line in grid_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            corrected[(row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"]), row["controller"])] = row
    return stored, corrected


def control_cell(task: str, position: int) -> dict:
    stored, corrected = control_index()
    cells = []
    for ms in BASELINES:
        for k in KS:
            key = (task, position, k, ms)
            def brief(controller: str) -> dict | None:
                row = corrected.get((*key, controller))
                if row is None:
                    return None
                return {
                    "success": bool(row["success"]),
                    "steps": int(row["steps"]),
                    "capped": bool(row.get("capped")),
                    "queries": [
                        {"step": query["step"], "age": query["age"], "true_age": query["true_age"]}
                        for query in row.get("queries") or []
                    ],
                }
            cells.append({
                "k": k,
                "baseline_ms": ms,
                "estimate": brief("estimate"),
                "oracle": brief("oracle"),
                "stored": None if key not in stored else bool(stored[key]["success"]),
            })
    return {"cells": cells}


def episode_path(task: str, position: int, k: int, ms: int) -> Path:
    if position <= 11:
        split = "train"
    elif position <= 15:
        split = "dev"
    else:
        split = "test"
    return ROOT / split / task / f"pos{position:02d}_k{k}_b{ms}.npz"


@lru_cache(maxsize=20)
def load_episode(path: str) -> dict:
    with np.load(path) as data:
        return {
            "image": np.array(data["image"]),
            "age": np.array(data["age"]),
            "success": bool(data["success"]),
        }


def catalog() -> dict:
    done = 0
    tasks = []
    for task in TASKS:
        count = 0
        for position in range(20):
            for k in KS:
                for ms in BASELINES:
                    path = episode_path(task, position, k, ms)
                    if path.exists() and path.stat().st_size > 0:
                        count += 1
        done += count
        tasks.append({"name": task, "done": count})
    return {"tasks": tasks, "done": done, "total": len(TASKS) * 300}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/":
            body = PAGE.encode()
            self._send(200, "text/html; charset=utf-8", body)
            return
        if parsed.path == "/control":
            self._send(200, "text/html; charset=utf-8", CONTROL_PAGE.encode())
            return
        if parsed.path == "/api/control":
            task = query.get("task", [""])[0]
            try:
                position = int(query.get("pos", ["16"])[0])
            except ValueError:
                position = 16
            if task not in TASKS or position not in (16, 17, 18, 19):
                self._send(404, "text/plain", b"missing")
                return
            self._send(200, "application/json", json.dumps(control_cell(task, position)).encode())
            return
        if parsed.path == "/api/control-summary":
            path = CONTROL / "grid_summary.json"
            if path.exists():
                body = path.read_bytes()
            else:
                body = b'{"episodes_done":0,"episodes_expected":4080,"capped_episodes":0,"labels":{},"pools":[],"baseline_0_level":null}'
            self._send(200, "application/json", body)
            return
        if parsed.path == "/api/tasks":
            self._send(200, "application/json", json.dumps(catalog()).encode())
            return
        if parsed.path == "/api/episode":
            self._send(200, "application/json", json.dumps(self._episode(query)).encode())
            return
        if parsed.path == "/api/frame":
            jpeg = self._frame(query)
            if jpeg is None:
                self._send(404, "text/plain", b"missing")
            else:
                self._send(200, "image/jpeg", jpeg)
            return
        self._send(404, "text/plain", b"missing")

    def _episode(self, query: dict) -> dict:
        path = self._path(query)
        if path is None or not path.exists():
            return {"ok": False}
        data = load_episode(str(path))
        ages = [float(step) * STEP_MS for step in data["age"].tolist()]
        return {
            "ok": True,
            "success": data["success"],
            "steps": int(data["age"].shape[0]),
            "ages_ms": ages,
        }

    def _frame(self, query: dict) -> bytes | None:
        path = self._path(query)
        if path is None or not path.exists():
            return None
        index = int(query.get("t", ["0"])[0])
        image = load_episode(str(path))["image"]
        if index < 0 or index >= image.shape[0]:
            return None
        frame = image[index]
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()

    def _path(self, query: dict) -> Path | None:
        try:
            task = query["task"][0]
            position = int(query["pos"][0])
            k = int(query["k"][0])
            ms = int(query["b"][0])
        except (KeyError, ValueError):
            return None
        if task not in TASKS or position not in range(20) or k not in KS or ms not in BASELINES:
            return None
        return episode_path(task, position, k, ms)

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8766), Handler)
    print("http://127.0.0.1:8766/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
