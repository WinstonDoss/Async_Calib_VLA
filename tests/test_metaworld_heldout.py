import json

import pytest

from lerobot_metaworld_baseline.heldout import (
    HELDOUT_SEEDS, heldout_verdict, seed_preflight, summarize_task)
from lerobot_metaworld_baseline.runtime_hooks import AuditRecorder


def test_declared_heldout_seeds_without_weakening_legacy_guard():
    with pytest.raises(ValueError, match="1000 through 1009"):
        AuditRecorder("no_padding", 2000)
    old = AuditRecorder("no_padding", 1000)
    assert "allowed_seeds" not in old.to_dict()
    new = AuditRecorder("no_padding", 2000, allowed_seeds=HELDOUT_SEEDS)
    assert new.seed == 2000 and new.to_dict()["allowed_seeds"] == list(HELDOUT_SEEDS)
    with pytest.raises(ValueError, match="explicitly declared"):
        AuditRecorder("no_padding", 1000, allowed_seeds=HELDOUT_SEEDS)


@pytest.mark.parametrize("seeds", [[], [2000, 2000], [-1], [True], [2000.0]])
def test_bad_declared_seed_lists_rejected(seeds):
    with pytest.raises(ValueError, match="allowed_seeds"):
        AuditRecorder("no_padding", 2000, allowed_seeds=seeds)


@pytest.mark.parametrize("successes,valid,expected", [
    (27, 30, "below_threshold"), (28, 30, "confirmed"), (30, 30, "confirmed"),
    (28, 29, "incomplete"), (0, 0, "incomplete")])
def test_prespecified_verdict_boundaries(successes, valid, expected):
    assert heldout_verdict(successes, valid) == expected


def test_summary_never_reports_partial_average_as_heldout_rate():
    episodes = [dict(seed=seed, execution_succeeded=False, success=None) for seed in HELDOUT_SEEDS]
    episodes[0].update(execution_succeeded=True, success=True)
    row = summarize_task("drawer-close-v3", 10, episodes)
    assert row["episode_count"] == 30 and row["valid_episode_count"] == 1
    assert row["observed_success_count"] == 1 and row["success_rate"] is None
    assert row["verdict"] == "incomplete" and "mean_return" not in row
    with pytest.raises(AssertionError):
        summarize_task("drawer-close-v3", 10, episodes[:29])


def test_full_summary_uses_thirty_trials_not_screening_denominator():
    episodes = [dict(seed=seed, execution_succeeded=True, success=i<28, return_=5.,
                     episode_length=80, model_calls=8, latency_ms=[100.]*8,
                     total_inference_seconds=.8, controller_wall_seconds=1.)
                for i, seed in enumerate(HELDOUT_SEEDS)]
    for e in episodes:
        e["return"] = e.pop("return_")
    row = summarize_task("drawer-close-v3", 10, episodes)
    assert row["success_count"] == 28 and row["success_rate"] == 28/30
    assert row["mean_episode_length"] == 80 and row["total_model_calls"] == 240
    assert row["verdict"] == "confirmed" and len(row["failure_seeds"]) == 2


def test_preflight_detects_reserved_seeds_in_prior_protocols(tmp_path):
    (tmp_path/"protocol.json").write_text(json.dumps({"seeds": list(range(1000, 1010))}))
    assert seed_preflight(tmp_path)["fresh_seeds_verified"]
    nested = tmp_path/"prior"
    nested.mkdir()
    (nested/"protocol.json").write_text(json.dumps({"seed": 2000}))
    with pytest.raises(ValueError, match="already appear"):
        seed_preflight(tmp_path)
