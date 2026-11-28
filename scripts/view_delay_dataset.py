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

PAGE = """<!doctype html><meta charset="utf-8"><title>Delay dataset</title>
<style>
body{font-family:sans-serif;background:#111;color:#eee;margin:12px 16px}
h1{font-size:18px;margin:0}p{color:#aaa;margin:4px 0 8px}
label{margin-right:14px}select{font-size:15px;padding:6px;margin:8px 0}
.grid{display:grid;grid-template-columns:92px repeat(3,minmax(0,1fr));gap:8px;align-items:start}
.colhead,.rowhead{font-size:14px;font-weight:700}
.colhead{text-align:center}
.rowhead{align-self:center;color:#fc8}
figure{margin:0;border:2px solid #642;border-radius:6px;padding:4px}
img{width:100%;max-height:22vh;object-fit:contain;background:#000;display:block}
.badge{font-size:13px;font-weight:700}
.ok .badge{color:#9d9}.bad .badge{color:#f99}.missing{border:1px dashed #555;min-height:90px}
.age{font-size:13px;color:#eee;margin:2px 0}
canvas{width:100%;height:36px;display:block;background:#000}
</style>
<h1>Delay dataset</h1>
<p>One starting position. Rows are the camera baseline. Columns are k. The age on each frame is the stored label. Collection can still be running.</p>
<label>Task <select id="task"></select></label>
<label>Position <select id="pos"></select></label>
<span id="count"></span>
<div id="grid" class="grid"></div>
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
  opt.textContent = i + (i <= 11 ? " train" : i <= 15 ? " dev" : " test");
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
  const x = ages.length === 1 ? 0 : (frame / (ages.length - 1)) * (w - 2) + 1;
  ctx.fillStyle = "#fff";
  ctx.fillRect(x - 1, 0, 2, h);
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
    age.textContent = (Number.isInteger(shown) ? shown : shown.toFixed(1)) + " ms";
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
  grid.appendChild(head);
  for (const k of ks) {
    const col = document.createElement("div");
    col.className = "colhead";
    col.textContent = "k = " + k;
    grid.appendChild(col);
  }
  for (const ms of baselines) {
    const row = document.createElement("div");
    row.className = "rowhead";
    row.textContent = ms + " ms";
    grid.appendChild(row);
    for (const k of ks) {
      const cell = document.createElement("div");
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
