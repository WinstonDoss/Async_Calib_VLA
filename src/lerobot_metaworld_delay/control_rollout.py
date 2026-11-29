"""Index math and the success decision for the closed-loop comparison.

The episode clock starts at step 0. Warmup times are negative, so a 200 ms
baseline can ask for an arm reading from before step 0. The log stores the
reset state at time ``-baseline`` and one state after every warmup step.
"""

from __future__ import annotations

TASKS = (
    "button-press-wall-v3",
    "disassemble-v3",
    "button-press-topdown-v3",
    "bin-picking-v3",
    "door-lock-v3",
    "plate-slide-back-v3",
    "window-close-v3",
)
TEST_POSITIONS = (16, 17, 18, 19)
WIRING_TASK = "button-press-topdown-v3"
WIRING_POSITION = 12
K = 24
BASELINE_MS = 200
CONTROLLERS = ("uncorrected", "estimate", "oracle")
CHUNK = 50
TOO_YOUNG_STEPS = 4  # 50 ms at 12.5 ms per step


def log_length(baseline: int, step: int) -> int:
    """States available at episode step ``step``, including warmup."""
    if baseline < 0 or step < 0:
        raise ValueError(f"baseline {baseline} and step {step} must be nonnegative")
    return baseline + step + 1


def state_index(baseline: int, step: int, age: int) -> int:
    """Index of the arm reading at time ``step - age``. Index 0 is time ``-baseline``."""
    if age < 0:
        raise ValueError(f"age must be nonnegative, got {age}")
    index = log_length(baseline, step) - 1 - age
    if index < 0:
        raise ValueError(f"age {age} at step {step} reaches before the warmup")
    return index


def chunk_shift(step: int, age: int) -> int:
    """How far into the chunk the action for this step sits.

    The chunk is a plan that starts at the photo. Skipping ``age`` actions is
    right once the arm has been moving for that long. Before that, the skipped
    time is the still warmup, and the arm is still at the start of the plan.
    """
    if step < 0 or age < 0:
        raise ValueError(f"step {step} and age {age} must be nonnegative")
    return min(step, age)


def executed_slice(step: int, age: int, k: int, chunk: int = CHUNK) -> slice:
    """The ``k`` actions that correspond to now."""
    start = chunk_shift(step, age)
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    if start + k > chunk:
        raise ValueError(f"shift {start} plus k {k} does not fit in a chunk of {chunk}")
    return slice(start, start + k)


def applied_entry(step: int, age: int, k: int, chunk: int = CHUNK) -> tuple[int, bool]:
    """Shift to execute, and whether it was capped to fit in the chunk.

    ``executed_slice`` still raises when the true shift does not fit. This
    helper is what the runner uses so a cadence of 32 can finish the episode.
    """
    shift = chunk_shift(step, age)
    room = chunk - k
    if k < 1 or room < 0:
        raise ValueError(f"k {k} does not fit in a chunk of {chunk}")
    if shift > room:
        return room, True
    return shift, False


def episode_capped(row: dict) -> bool:
    return any(bool(query.get("capped")) for query in row.get("queries") or [])


def pooled(rows: list[dict], controller: str, tasks: tuple[str, ...] | None = None) -> tuple[int, int]:
    kept = [
        row for row in rows
        if row["controller"] == controller and (tasks is None or row["task"] in tasks)
        and row["position"] in TEST_POSITIONS
    ]
    return sum(int(row["success"]) for row in kept), len(kept)


def dropped_tasks(rows: list[dict]) -> list[str]:
    """Tasks where the true age does not beat the uncorrected policy."""
    dropped = []
    for task in TASKS:
        oracle, _ = pooled(rows, "oracle", (task,))
        naive, _ = pooled(rows, "uncorrected", (task,))
        if oracle <= naive:
            dropped.append(task)
    return dropped


def decide(rows: list[dict]) -> dict:
    """Choose the hypothesis branch from the test-position rollouts.

    A task leaves the claim when the true age does not beat uncorrected.
    On the tasks that remain, the estimate holds when it is at least halfway
    from uncorrected to the true age.
    """
    active = tuple(task for task in TASKS if task not in dropped_tasks(rows))
    naive, naive_n = pooled(rows, "uncorrected", active)
    estimate, estimate_n = pooled(rows, "estimate", active)
    oracle, oracle_n = pooled(rows, "oracle", active)
    if not (naive_n == estimate_n == oracle_n and naive_n > 0):
        raise ValueError("the three controllers do not cover the same episodes")
    span = oracle - naive
    if not active:
        branch = "no-delay-failure"
    elif span <= 0:
        branch = "no-delay-failure"
    elif estimate <= naive:
        branch = "fix-estimate"
    elif estimate - naive >= span / 2:
        branch = "hypothesis-1"
    else:
        branch = "fix-estimate"
    return {
        "branch": branch,
        "active_tasks": list(active),
        "dropped_tasks": dropped_tasks(rows),
        "uncorrected": [naive, naive_n],
        "estimate": [estimate, estimate_n],
        "oracle": [oracle, oracle_n],
    }


def _cell_label(uncorrected: int, estimate: int, oracle: int) -> str:
    if oracle > uncorrected and estimate - uncorrected >= (oracle - uncorrected) / 2:
        return "recovered"
    if oracle > uncorrected:
        return "estimator_miss"
    if oracle < uncorrected:
        return "correction_reduced"
    return "tie"


def recoverable_miss_groups(rows: list[dict], stored: list[dict], positions: tuple[int, ...] = TEST_POSITIONS) -> dict:
    """Recoverable episodes the Estimate does not save, split by the mean Age gap.

    The gap is the Estimate minus the True age. More than 1 step above is
    Estimate too old. More than 1 step below is Estimate too young. A mean
    gap of at most 1 step is Estimate close.
    """
    flags = {
        (row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"])): bool(row["success"])
        for row in stored
        if int(row["position"]) in positions
    }
    paired: dict[tuple, dict] = {}
    for row in rows:
        if row["controller"] not in ("estimate", "oracle") or int(row["position"]) not in positions:
            continue
        key = (row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"]))
        paired.setdefault(key, {})[row["controller"]] = row
    groups = {"estimate_too_old": [], "estimate_too_young": [], "estimate_close": []}
    for key, pair in paired.items():
        if "estimate" not in pair or "oracle" not in pair or key not in flags:
            continue
        if episode_capped(pair["estimate"]) or episode_capped(pair["oracle"]):
            continue
        if flags[key] or not pair["oracle"]["success"] or pair["estimate"]["success"]:
            continue
        queries = pair["estimate"].get("queries") or []
        signed = [int(query["age"]) - int(query["true_age"]) for query in queries]
        mean = sum(signed) / len(signed) if signed else 0.0
        beyond = sum(1 for gap in signed if abs(gap) > 4)
        episode = {
            "task": key[0],
            "position": key[1],
            "k": key[2],
            "baseline_ms": key[3],
            "mean_signed_steps": round(mean, 2),
            "queries_beyond_4_steps": beyond,
            "queries": len(signed),
            "estimate_steps": int(pair["estimate"]["steps"]),
            "true_age_steps": int(pair["oracle"]["steps"]),
        }
        if mean > 1:
            groups["estimate_too_old"].append(episode)
        elif mean < -1:
            groups["estimate_too_young"].append(episode)
        else:
            groups["estimate_close"].append(episode)

    def pack(episodes: list[dict]) -> dict:
        tasks: dict[str, int] = {}
        for episode in episodes:
            tasks[episode["task"]] = tasks.get(episode["task"], 0) + 1
        return {"count": len(episodes), "tasks": tasks}

    close = groups["estimate_close"]
    untouched = [episode for episode in close if episode["queries_beyond_4_steps"] == 0]
    example = min(untouched, key=lambda episode: abs(episode["mean_signed_steps"])) if untouched else None
    return {
        "estimate_too_old": pack(groups["estimate_too_old"]),
        "estimate_too_young": pack(groups["estimate_too_young"]),
        "estimate_close": pack(groups["estimate_close"]),
        "close_example": example,
    }


def age_gaps(rows: list[dict], stored: list[dict], positions: tuple[int, ...] = TEST_POSITIONS) -> dict:
    """Mean absolute Age gap after the first query.

    The chunk entry at step 0 is 0 for the Estimate and the True age, so that
    query is left out of the mean.
    """
    flags = {
        (row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"])): bool(row["success"])
        for row in stored
        if int(row["position"]) in positions
    }
    paired: dict[tuple, dict] = {}
    for row in rows:
        if row["controller"] not in ("estimate", "oracle") or int(row["position"]) not in positions:
            continue
        key = (row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"]))
        paired.setdefault(key, {})[row["controller"]] = row
    buckets: dict[int, dict[str, list]] = {}
    for key, pair in paired.items():
        if "estimate" not in pair or key not in flags or "oracle" not in pair:
            continue
        if episode_capped(pair["estimate"]) or episode_capped(pair["oracle"]):
            continue
        signed = [
            int(query["age"]) - int(query["true_age"])
            for query in pair["estimate"].get("queries") or []
            if "age" in query and "true_age" in query
        ]
        later = signed[1:] or signed
        if not later:
            continue
        mean_abs = sum(abs(gap) for gap in later) / len(later)
        baseline = key[3]
        bucket = buckets.setdefault(baseline, {"all": [], "save": [], "miss": []})
        bucket["all"].append(mean_abs)
        recoverable = (not flags[key]) and bool(pair["oracle"]["success"])
        if recoverable and pair["estimate"]["success"]:
            bucket["save"].append(mean_abs)
        elif recoverable:
            bucket["miss"].append(mean_abs)

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 2) if values else None

    return {
        str(baseline): {
            "n": len(bucket["all"]),
            "all_abs_steps": mean(bucket["all"]),
            "recoverable_saved_n": len(bucket["save"]),
            "recoverable_saved_abs_steps": mean(bucket["save"]),
            "recoverable_missed_n": len(bucket["miss"]),
            "recoverable_missed_abs_steps": mean(bucket["miss"]),
        }
        for baseline, bucket in sorted(buckets.items())
    }


def summarize_grid(
    rows: list[dict],
    stored: list[dict],
    tasks: tuple[str, ...],
    positions: tuple[int, ...] = TEST_POSITIONS,
    baselines: tuple[int, ...] = (0, 50, 100, 150, 200),
    cadences: tuple[int, ...] = (16, 24, 32),
) -> dict:
    """Pooled rates and cell labels for the held-out grid.

    A capped episode is left out of every success count. A cell is labeled
    only once both controllers exist at every start. Four starts are a map,
    not a per-task conclusion.
    """
    corrected = {
        (row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"]), row["controller"]): row
        for row in rows
        if row["controller"] in ("estimate", "oracle") and int(row["position"]) in positions
    }
    flags = {
        (row["task"], int(row["position"]), int(row["k"]), int(row["baseline_ms"])): bool(row["success"])
        for row in stored
        if int(row["position"]) in positions
    }
    labels = {"recovered": 0, "tie": 0, "correction_reduced": 0, "estimator_miss": 0, "capped": 0, "incomplete": 0}
    outcomes = {"recoverable": 0, "estimate_saves": 0, "both_fail": 0, "both_succeed": 0, "true_age_loses": 0}
    outcomes_by_baseline = {
        baseline: {"recoverable": 0, "estimate_saves": 0, "both_fail": 0, "both_succeed": 0, "true_age_loses": 0}
        for baseline in baselines
    }
    pools = []
    capped_rows = 0
    for baseline in baselines:
        for cadence in cadences:
            pool = {
                "baseline_ms": baseline,
                "k": cadence,
                "uncorrected_for_estimate": [0, 0],
                "estimate": [0, 0],
                "uncorrected_for_oracle": [0, 0],
                "oracle": [0, 0],
            }
            for task in tasks:
                shared_u, shared_e, shared_o = [], [], []
                complete = True
                for position in positions:
                    key = (task, position, cadence, baseline)
                    estimate = corrected.get((*key, "estimate"))
                    oracle = corrected.get((*key, "oracle"))
                    if estimate is None or oracle is None or key not in flags:
                        complete = False
                        continue
                    estimate_capped = episode_capped(estimate)
                    oracle_capped = episode_capped(oracle)
                    if estimate_capped:
                        capped_rows += 1
                    else:
                        pool["estimate"][0] += int(estimate["success"])
                        pool["estimate"][1] += 1
                        pool["uncorrected_for_estimate"][0] += int(flags[key])
                        pool["uncorrected_for_estimate"][1] += 1
                    if oracle_capped:
                        capped_rows += 1
                    else:
                        pool["oracle"][0] += int(oracle["success"])
                        pool["oracle"][1] += 1
                        pool["uncorrected_for_oracle"][0] += int(flags[key])
                        pool["uncorrected_for_oracle"][1] += 1
                    if not estimate_capped and not oracle_capped:
                        shared_u.append(int(flags[key]))
                        shared_e.append(int(estimate["success"]))
                        shared_o.append(int(oracle["success"]))
                        uncorrected = int(flags[key])
                        true_age = int(oracle["success"])
                        estimate_ok = int(estimate["success"])
                        bucket = outcomes_by_baseline[baseline]
                        if not uncorrected and true_age:
                            outcomes["recoverable"] += 1
                            bucket["recoverable"] += 1
                            outcomes["estimate_saves"] += estimate_ok
                            bucket["estimate_saves"] += estimate_ok
                        elif not uncorrected and not true_age:
                            outcomes["both_fail"] += 1
                            bucket["both_fail"] += 1
                        elif uncorrected and true_age:
                            outcomes["both_succeed"] += 1
                            bucket["both_succeed"] += 1
                        else:
                            outcomes["true_age_loses"] += 1
                            bucket["true_age_loses"] += 1
                if not complete:
                    labels["incomplete"] += 1
                elif not shared_u:
                    labels["capped"] += 1
                else:
                    labels[_cell_label(sum(shared_u), sum(shared_e), sum(shared_o))] += 1
            pools.append(pool)
    expected = len(tasks) * len(positions) * len(baselines) * len(cadences) * 2
    done = [
        row for row in rows
        if row["controller"] in ("estimate", "oracle") and int(row["position"]) in positions and row["task"] in tasks
    ]
    baseline_zero = [pool for pool in pools if pool["baseline_ms"] == 0]
    finished_zero = all(
        pool["estimate"][1] == len(tasks) * len(positions) and pool["oracle"][1] == len(tasks) * len(positions)
        for pool in baseline_zero
    )
    level = None
    if finished_zero and baseline_zero:
        level = all(
            pool["estimate"][0] == pool["uncorrected_for_estimate"][0]
            and pool["oracle"][0] == pool["uncorrected_for_oracle"][0]
            for pool in baseline_zero
        )
    return {
        "episodes_done": len(done),
        "episodes_expected": expected,
        "capped_episodes": capped_rows,
        "outcomes": outcomes,
        "outcomes_by_baseline": {str(baseline): counts for baseline, counts in outcomes_by_baseline.items()},
        "misses": recoverable_miss_groups(rows, stored, positions),
        "age_gaps": age_gaps(rows, stored, positions),
        "labels": labels,
        "pools": pools,
        "baseline_0_level": level,
    }
