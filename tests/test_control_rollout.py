import pytest

from lerobot_metaworld_delay.control_rollout import (
    TASKS,
    applied_entry,
    decide,
    executed_slice,
    log_length,
    recoverable_miss_groups,
    state_index,
    summarize_grid,
)


def test_warmup_state_is_reachable_at_the_first_step():
    # A 200 ms baseline is 16 steps. At step 0 the photo is 16 steps old.
    assert log_length(16, 0) == 17
    assert state_index(16, 0, 16) == 0
    assert state_index(16, 3, 18) == 1
    with pytest.raises(ValueError):
        state_index(16, 0, 17)


def test_shifted_slice_waits_until_the_arm_has_moved():
    assert executed_slice(0, 16, 24) == slice(0, 24)
    assert executed_slice(24, 16, 24) == slice(16, 40)
    assert executed_slice(40, 24, 24) == slice(24, 48)
    with pytest.raises(ValueError):
        executed_slice(40, 32, 24)


def test_applied_entry_caps_only_when_the_chunk_cannot_hold_the_shift():
    assert applied_entry(0, 16, 24) == (0, False)
    assert applied_entry(40, 24, 24) == (24, False)
    assert applied_entry(40, 18, 32) == (18, False)
    assert applied_entry(40, 24, 32) == (18, True)


def _row(task, position, controller, success):
    return {"task": task, "position": position, "controller": controller, "success": success}


def test_decision_accepts_an_estimate_that_recovers_most_of_the_oracle():
    rows = []
    for task in TASKS:
        for position in (16, 17, 18, 19):
            rows.append(_row(task, position, "uncorrected", False))
            rows.append(_row(task, position, "estimate", True))
            rows.append(_row(task, position, "oracle", True))
    result = decide(rows)
    assert result["branch"] == "hypothesis-1"
    assert result["dropped_tasks"] == []
    assert result["estimate"][0] == result["oracle"][0] == 28


def test_decision_drops_a_task_the_true_age_does_not_help():
    rows = []
    for task in TASKS:
        for position in (16, 17, 18, 19):
            oracle = task != TASKS[0]
            rows.append(_row(task, position, "uncorrected", not oracle))
            rows.append(_row(task, position, "estimate", oracle))
            rows.append(_row(task, position, "oracle", oracle))
    result = decide(rows)
    assert result["dropped_tasks"] == [TASKS[0]]
    assert result["branch"] == "hypothesis-1"
    assert result["uncorrected"] == [0, 24]
    assert result["estimate"] == [24, 24]


def _grid_row(task, position, controller, success, capped=False):
    return {
        "task": task,
        "position": position,
        "controller": controller,
        "k": 24,
        "baseline_ms": 200,
        "success": success,
        "queries": [{"capped": capped}],
    }


def test_summary_separates_a_recovery_from_a_loss_and_drops_a_capped_start():
    tasks = ("button", "door")
    stored = []
    rows = []
    for position, button_ok in zip((16, 17, 18, 19), (False, False, False, False)):
        stored.append({"task": "button", "position": position, "k": 24, "baseline_ms": 200, "success": button_ok})
        stored.append({"task": "door", "position": position, "k": 24, "baseline_ms": 200, "success": True})
        rows.append(_grid_row("button", position, "estimate", True))
        rows.append(_grid_row("button", position, "oracle", True, capped=(position == 19)))
        rows.append(_grid_row("door", position, "estimate", False))
        rows.append(_grid_row("door", position, "oracle", False))
    summary = summarize_grid(
        rows, stored, tasks, positions=(16, 17, 18, 19), baselines=(200,), cadences=(24,)
    )
    assert summary["labels"]["recovered"] == 1
    assert summary["labels"]["correction_reduced"] == 1
    assert summary["capped_episodes"] == 1
    pool = summary["pools"][0]
    assert pool["oracle"] == [3, 7]
    assert pool["estimate"] == [4, 8]
    assert summary["outcomes"] == {
        "recoverable": 3,
        "estimate_saves": 3,
        "both_fail": 0,
        "both_succeed": 0,
        "true_age_loses": 4,
    }


def test_a_recoverable_miss_is_grouped_by_the_mean_age_gap():
    def episode(controller, success, ages):
        return {
            "task": "door",
            "position": 16,
            "controller": controller,
            "k": 24,
            "baseline_ms": 200,
            "success": success,
            "steps": 40 if success else 500,
            "queries": [{"age": age, "true_age": 16, "capped": False} for age in ages],
        }
    stored = [{"task": "door", "position": 16, "k": 24, "baseline_ms": 200, "success": False}]
    rows = [
        episode("oracle", True, [16]),
        episode("estimate", False, [8, 8, 8]),
    ]
    groups = recoverable_miss_groups(rows, stored, positions=(16,))
    assert groups["estimate_too_young"]["count"] == 1
    assert groups["estimate_too_old"]["count"] == 0
    assert groups["estimate_close"]["count"] == 0


def test_decision_asks_for_a_fix_when_the_estimate_stays_with_the_uncorrected_policy():
    rows = []
    for task in TASKS:
        for position in (16, 17, 18, 19):
            rows.append(_row(task, position, "uncorrected", False))
            rows.append(_row(task, position, "estimate", False))
            rows.append(_row(task, position, "oracle", True))
    assert decide(rows)["branch"] == "fix-estimate"
