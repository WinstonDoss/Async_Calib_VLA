# Single-Camera SmolVLA Meta-World Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and execute an audited, frozen-weight comparison of official padded-camera and genuine one-camera SmolVLA inference on Meta-World push-v3.

**Architecture:** Keep Meta-World in a separate pinned runtime. Invoke upstream LeRobot evaluation once per seed through a thin audited wrapper, aggregate strict manifests, and publish compact evidence without changing LIBERO or model behavior.

**Tech Stack:** Python 3.12, pytest, Bash, Conda, uv, LeRobot, PyTorch/CUDA, Meta-World 3.0.0, MuJoCo/EGL, Hugging Face Hub.

**Spec:** `docs/superpowers/specs/2026-10-03-single-camera-metaworld-baseline-design.md`

## Global Constraints

- Never modify existing LIBERO experiment behavior, outputs, or its `idl-vla` environment.
- Never retrain, fine-tune, patch architecture, or mutate checkpoint weights.
- Pin every remote input by immutable revision and run scored evaluations offline.
- Seeds are exactly 1000 through 1009; batch size is 1; asynchronous envs are disabled.
- The only scored condition difference is `policy.empty_cameras` (2 versus 0).
- Commit compact evidence only; ignore checkpoints, caches, full logs, videos, and contact sheets.

## Review Focus

- A seeded reset that is called internally without a seed must not create an extra episode audit record.
- Camera auditing must distinguish masked synthetic tensors from real black pixels.
- A failed or partial condition must never be averaged into a numeric comparison.
- CUDA timing must synchronize and count only action-chunk generation, not queue pops or model loading.
- Dataset metadata must never be presented as the checkpoint's unknown training revision.

---

### Task 1: Protocol and runtime-audit data model

**Files:** Create `src/lerobot_metaworld_baseline/protocol.py`, `src/lerobot_metaworld_baseline/audit.py`, and focused unit tests.

**Interfaces:** Produce immutable protocol builders, canonical array hashing, camera/state audit validation, and latency summaries consumed by later tasks.

- [ ] Write failing tests for exact pins/seeds, condition-only differences, canonical hashes, padded/no-padding camera contracts, 4D-to-32D state contracts, and synchronized latency summaries.
- [ ] Run the focused tests and confirm failures are caused by missing production modules.
- [ ] Implement the minimal protocol and audit interfaces.
- [ ] Run focused and full non-live tests.
- [ ] Commit the task.

### Task 2: Episode manifests and paired comparison

**Files:** Create `src/lerobot_metaworld_baseline/manifest.py`, `src/lerobot_metaworld_baseline/compare.py`, CLI adapters, and focused unit tests.

**Interfaces:** Consume per-episode upstream results and audit JSON; produce strict episode manifests and the requested aggregate comparison with unavailable-metric support.

- [ ] Write failing tests for ten unique seeds, paired initial hashes, success/return/latency aggregation, Wilson intervals, and failed-condition handling.
- [ ] Verify the focused tests fail for missing interfaces.
- [ ] Implement the minimal manifest and comparison code plus JSON/Markdown serializers.
- [ ] Run focused and full non-live tests.
- [ ] Commit the task.

### Task 3: Audited upstream evaluator and live diagnostics

**Files:** Create `scripts/audited_metaworld_eval.py`, `scripts/diagnose_metaworld.py`, runtime hook helpers, and unit/live tests.

**Interfaces:** Preserve upstream evaluator behavior while emitting reset, input, prompt, state-padding, latency, and fixed-noise language-sensitivity evidence.

- [ ] Write failing tests using real small tensors/fake policy objects for transparent wrappers, reset filtering, model-call classification, and error capture.
- [ ] Verify failures, then implement hooks without changing wrapped return values.
- [ ] Add opt-in live Meta-World reset/step and model diagnostics.
- [ ] Run focused, full non-live, and available live tests.
- [ ] Commit the task.

### Task 4: Isolated bootstrap and experiment orchestration

**Files:** Add `environment.metaworld.yml`, bootstrap/download/provenance scripts, `scripts/run_metaworld_baseline.sh`, ignore rules, and script behavior tests.

**Interfaces:** Create/validate `idl-vla-metaworld`, exact local snapshots, the official smoke run, twenty paired scored runs, logs/videos, manifests, and compact result copies.

- [ ] Write failing tests for runner command construction, per-seed isolation, offline transition, condition-only argument differences, and failure stop/record behavior.
- [ ] Verify failures, then implement scripts with frozen-lock installation and immutable Hub verification.
- [ ] Run shell syntax, focused tests, and the full non-live suite.
- [ ] Commit the task.

### Task 5: Execute, inspect, and report

**Files:** Populate ignored raw artifacts and tracked `results/single_camera_metaworld/` evidence/report.

**Interfaces:** Consume Task 4 outputs and produce the final reproducibility record and six-question suitability assessment.

- [ ] Bootstrap the isolated environment and capture exact package/GPU/source provenance.
- [ ] Pass live EGL/model diagnostics and the official one-episode smoke test.
- [ ] Run both ten-seed conditions, aggregate strict manifests, and verify paired hashes and unchanged checkpoint hashes.
- [ ] Inspect all paired videos and record only evidence-backed qualitative differences.
- [ ] Run all verification suites and an independent evidence audit.
- [ ] Commit compact evidence and the final report.
