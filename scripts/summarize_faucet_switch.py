"""Audit the complete paired experiment and summarize by seed and switch direction."""

import itertools

import numpy as np
from faucet_switch import ARMS, DELAYS, GRID, OUT, SPEC, SWITCHES, TEST, VALID, read

from lerobot_metaworld_delay.estimator_data import MAX_DELAY, K, save_json

MS = 12.5
PAIRS = (("matcher", "fixed"), ("matcher", "oracle"), ("fixed", "oracle"))
BRANCH = {"fixed": "probe-fixed", "matcher": "probe-matcher", "oracle": "oracle"}


def median(seq):
    return float(np.median(seq)) if len(seq) else None


def discordance(a, b):
    return {
        "first_only": sum(x and not y for x, y in zip(a, b, strict=True)),
        "second_only": sum(y and not x for x, y in zip(a, b, strict=True)),
    }


def audit():
    assert read(OUT / "protocol.json") == SPEC
    assert read(OUT / "seed-audit.json")["fresh_seeds_verified"]
    selection = read(OUT / "selection.json")
    fixed = selection["offset"]
    assert len(list((OUT / "validation").glob("*.json"))) == len(VALID) * len(
        DELAYS
    ) * len(GRID)
    counts = {}
    for o in GRID:
        counts[o] = []
        for d in DELAYS:
            success = 0
            for s in VALID:
                r = read(OUT / "validation" / f"{s}-{d}-{o}.json")
                assert (r["seed"], r["delay"], r["offset"]) == (s, d, o)
                assert all(
                    q["shift"] == min(q["step"], o) and q["age"] == min(q["step"], d)
                    for q in r["queries"]
                )
                success += r["success"]
            counts[o].append(success)
        assert counts[o] == selection["success_counts_200_400"][str(o)]
    assert fixed == max(
        GRID, key=lambda o: (sum(counts[o]), min(counts[o]), -abs(o - 24), -o)
    )
    data = {}
    for s in TEST:
        initial = set()
        for b, d in itertools.product(DELAYS, repeat=2):
            arms = ARMS if b == d else (*ARMS, "probe-fixed", "probe-matcher")
            cell = {}
            for a in arms:
                r = read(OUT / "test" / f"{s}-{b}-{d}-{a}.json")
                assert (s, b, d, a, fixed) == tuple(
                    r[k] for k in ("seed", "before", "after", "arm", "fixed")
                )
                assert r["switch"] == (None if b == d else SWITCHES[str(s)])
                assert r["min_camera_std"] >= 10
                initial.add(r["initial_hash"])
                assert [q["step"] for q in r["queries"]] == list(
                    range(0, r["steps"], K)
                )
                for q in r["queries"]:
                    t = q["step"]
                    age = min(t, b if b == d or t < r["switch"] else d)
                    assert q["age"] == age and 0 <= q["shift"] <= min(MAX_DELAY, t)
                    if a != "matcher":
                        assert q["shift"] == (min(t, fixed) if a == "fixed" else age)
                cell[a] = r
                data[s, b, d, a] = r
            if b != d:
                oracle = cell["oracle"]
                p = oracle["probe"]
                assert (p is not None) == any(
                    q["step"] >= oracle["switch"] for q in oracle["queries"]
                )
                if p is not None:
                    assert p["step"] == ((oracle["switch"] + K - 1) // K) * K
                    assert p["shifts"]["oracle"] == d and p["shifts"]["fixed"] == min(
                        p["step"], fixed
                    )
                    assert all(len(p["first_commands"][a]) == 4 for a in ARMS)
                for arm in ("probe-fixed", "probe-matcher"):
                    assert cell[arm]["probe"] == p
                    if (
                        p is None
                        or p["first_commands"][arm[6:]] == p["first_commands"]["oracle"]
                    ):
                        assert (cell[arm]["steps"], cell[arm]["success"]) == (
                            oracle["steps"],
                            oracle["success"],
                        )
        assert len(initial) == 1
    assert len(data) == len(list((OUT / "test").glob("*.json"))) == 480
    return selection, data


def tracking(rows):
    first_errors, pre_errors, changes, hits, latencies, opportunity = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    step_errors = []
    hit_and_pre = first_and_pre = exact_first = physical = stays = second_available = 0
    for r in rows:
        sw = r["switch"]
        physical += r["steps"] > sw
        pre = [q for q in r["queries"] if q["step"] < sw][-1]
        post = [q for q in r["queries"] if q["step"] >= sw]
        if not post:
            continue
        errors = [abs(q["shift"] - q["age"]) for q in post]
        step_errors.extend(errors)
        first_errors.append(errors[0])
        pre_errors.append(abs(pre["shift"] - pre["age"]))
        changes.append(
            (post[0]["shift"] - pre["shift"]) * int(np.sign(r["after"] - r["before"]))
        )
        opportunity.append((post[0]["step"] - sw) * MS)
        eligible = [i for i, e in enumerate(errors) if e <= 4]
        exact_first += errors[0] == 0
        first_and_pre += pre_errors[-1] <= 4 and errors[0] <= 4
        if eligible:
            i = eligible[0]
            hits.append(r["seed"])
            latencies.append((post[i]["step"] - sw) * MS)
            hit_and_pre += pre_errors[-1] <= 4
            if i + 1 < len(errors):
                second_available += 1
                stays += errors[i + 1] <= 4
    return {
        "schedules": len(rows),
        "physical_switch": physical,
        "post_query": len(first_errors),
        "ended_before_post_query": len(rows) - len(first_errors),
        "last_pre_within": sum(e <= 4 for e in pre_errors),
        "first_within": sum(e <= 4 for e in first_errors),
        "first_exact": exact_first,
        "pre_and_first_within": first_and_pre,
        "pre_and_ever_within": hit_and_pre,
        "first_moves_toward_new": sum(d > 0 for d in changes),
        "median_signed_change_toward_new_steps": median(changes),
        "first_MAE_ms": float(np.mean(first_errors) * MS) if first_errors else None,
        "post_query_weighted_MAE_ms": float(np.mean(step_errors) * MS)
        if step_errors
        else None,
        "ever_within": len(hits),
        "never_within_given_post": len(first_errors) - len(hits),
        "median_wait_for_first_decision_ms": median(opportunity),
        "median_first_hit_from_switch_ms": median(latencies),
        "next_query_after_hit_available": second_available,
        "next_query_still_within": stays,
        "hit_seeds": hits,
    }


def probes(cells):
    available = [rs for rs in cells if rs["oracle"]["probe"] is not None]
    out = {}
    all_near = 0
    examples = []
    for rs in available:
        p = rs["oracle"]["probe"]
        vec = np.array([p["first_commands"][a] for a in ARMS]).clip(-1, 1)
        all_near += bool(np.max(np.ptp(vec, axis=0)) <= 0.05)
        examples.append(
            {
                "seed": rs["oracle"]["seed"],
                "switch": rs["oracle"]["switch"],
                "step": p["step"],
                "shifts": p["shifts"],
                "commands": p["first_commands"],
                "successes": {a: rs[BRANCH[a]]["success"] for a in ARMS},
            }
        )
    for a, b in PAIRS:
        near, raw, clipped, left, right = [], [], [], [], []
        for rs in available:
            cmd = rs["oracle"]["probe"]["first_commands"]
            x, y = (np.array(cmd[k]) for k in (a, b))
            raw.append(float(np.max(abs(x - y))))
            clipped.append(float(np.max(abs(x.clip(-1, 1) - y.clip(-1, 1)))))
            near.append(clipped[-1] <= 0.05)
            left.append(rs[BRANCH[a]]["success"])
            right.append(rs[BRANCH[b]]["success"])
        out[f"{a}_vs_{b}"] = dict(
            median_max_abs_raw=median(raw),
            median_max_abs_clipped=median(clipped),
            near=sum(near),
            different=len(near) - sum(near),
            **discordance(left, right),
            flips_near=sum(n and l != r for n, l, r in zip(near, left, right)),
            flips_different=sum(not n and l != r for n, l, r in zip(near, left, right)),
        )
    return {
        "available": len(available),
        "all_three_near": all_near,
        "unreached": len(cells) - len(available),
        "success": {a: sum(rs[BRANCH[a]]["success"] for rs in available) for a in ARMS},
        "pairs": out,
        "per_seed": examples,
    }


def against_constant(data, before, after, arm):
    """Compare keeping the starting delay to switching it, for the same seed and controller."""
    changed, constant, first_effect, closer = [], [], [], []
    within_if_kept = 0
    for seed in TEST:
        switched = data[seed, before, after, arm]
        control = data[seed, before, before, arm]
        sw = switched["switch"]
        assert [q for q in switched["queries"] if q["step"] < sw] == [
            q for q in control["queries"] if q["step"] < sw
        ]
        query = ((sw + K - 1) // K) * K
        changed.append(switched["success"])
        constant.append(control["success"])
        if switched["steps"] <= query:
            assert (switched["success"], switched["steps"]) == (
                control["success"],
                control["steps"],
            )
            continue
        a = switched["queries"][query // K]["shift"]
        b = control["queries"][query // K]["shift"]
        first_effect.append((a - b) * (1 if after > before else -1))
        closer.append(abs(a - after) < abs(b - after))
        within_if_kept += abs(b - after) <= 4
    return {
        "success_switch_vs_keep": discordance(changed, constant),
        "first_query_pairs": len(first_effect),
        "estimate_moves_in_switch_direction": sum(x > 0 for x in first_effect),
        "estimate_unchanged": sum(x == 0 for x in first_effect),
        "estimate_moves_opposite": sum(x < 0 for x in first_effect),
        "estimate_closer_to_new_age": sum(closer),
        "within_new_age_if_delay_kept": within_if_kept,
        "median_signed_shift_toward_new_ms": median([x * MS for x in first_effect]),
    }


def main():
    selection, data = audit()
    report = {"selection": selection, "test_episodes": len(data), "cells": {}}
    report["min_camera_std"] = min(r["min_camera_std"] for r in data.values())
    check_dir = OUT / "original_oracle"
    if check_dir.exists():
        cross_check = {}
        for delay in DELAYS:
            old = [read(check_dir / f"{seed}-{delay}.json") for seed in TEST]
            assert all(
                (v["seed"], v["delay"], v["condition"]) == (s, delay, "oracle")
                for s, v in zip(TEST, old, strict=True)
            )
            paired = [data[s, delay, delay, "oracle"] for s in TEST]
            cross_check[str(delay)] = {
                "original_success": sum(r["success"] for r in old),
                "paired_success": sum(r["success"] for r in paired),
                "original_vs_paired": discordance(
                    [r["success"] for r in old], [r["success"] for r in paired]
                ),
            }
        report["original_evaluator_constant_oracle"] = cross_check
    margins = {}
    for b, d in itertools.product(DELAYS, repeat=2):
        rows = [
            {
                a: data[s, b, d, a]
                for a in (*ARMS, *(() if b == d else ("probe-fixed", "probe-matcher")))
            }
            for s in TEST
        ]
        ys = {a: [r[a]["success"] for r in rows] for a in ARMS}
        margins[b, d] = np.array(ys["matcher"], float) - np.array(ys["fixed"], float)
        cell = {
            "success": {a: sum(ys[a]) for a in ARMS},
            "seeds": list(TEST),
            "discordance": {f"{a}_vs_{z}": discordance(ys[a], ys[z]) for a, z in PAIRS},
            "success_by_seed": ys,
        }
        if b != d:
            reached = [
                r
                for r in rows
                if all(r[a]["queries"][-1]["step"] >= r[a]["switch"] for a in ARMS)
            ]
            cell["all_controllers_reached_query"] = {
                "seeds": len(reached),
                "success": {a: sum(r[a]["success"] for r in reached) for a in ARMS},
            }
            cell["vs_constant_start"] = {
                a: against_constant(data, b, d, a) for a in ARMS
            }
            cell["tracking"] = {a: tracking([r[a] for r in rows]) for a in ARMS}
            cell["single_command"] = probes(rows)
        report["cells"][f"{b}-{d}"] = cell
    seed_delta = (
        margins[16, 32] + margins[32, 16] - margins[16, 16] - margins[32, 32]
    ) / 2
    rng = np.random.default_rng(20261119)
    resamples = rng.integers(len(TEST), size=(20000, len(TEST)))

    def interval(per_seed):
        means = per_seed[resamples].mean(axis=1) * 100
        return {
            "estimate": float(per_seed.mean() * 100),
            "paired_seed_percentile_bootstrap_95": np.percentile(
                means, [2.5, 97.5]
            ).tolist(),
        }

    report["matcher_minus_fixed_switch_interaction_pp"] = interval(seed_delta)
    for label, schedules in (
        ("constant", [(16, 16), (32, 32)]),
        ("switch", [(16, 32), (32, 16)]),
    ):
        contrasts = {}
        for a, b in PAIRS:
            differences = np.array(
                [
                    [
                        int(data[s, u, v, a]["success"])
                        - int(data[s, u, v, b]["success"])
                        for u, v in schedules
                    ]
                    for s in TEST
                ],
                float,
            )
            contrasts[f"{a}_vs_{b}"] = interval(differences.mean(axis=1))
        report[f"{label}_paired_success_difference_pp"] = contrasts
    save_json(OUT / "summary.json", report)


if __name__ == "__main__":
    main()
