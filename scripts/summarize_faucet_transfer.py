"""Audit all expected episodes and compare paired transfer outcomes."""

import json
from statistics import mean

import numpy as np
from faucet_transfer import DELAYS, HASHES, OUTPUT, SEEDS, SPEC, TASK

from lerobot_metaworld_delay.estimator_data import MAX_DELAY, K, save_atomic, save_json


def error_metrics(errors):
    values = np.asarray(errors)
    return {
        "queries": len(errors),
        "mae_ms": float(np.abs(values).mean() * 12.5),
        "signed_ms": float(values.mean() * 12.5),
        "exact_fraction": float((values == 0).mean()),
    }


def summarize():
    assert json.loads((OUTPUT / "protocol.json").read_text()) == SPEC
    rows = {}
    for path in (OUTPUT / "episodes").glob("*.json"):
        row = json.loads(path.read_text())
        seed, name, delay = row["seed"], row["condition"], row["delay"]
        key = seed, name, delay
        assert (
            key not in rows
            and row["task"] == TASK
            and row["estimator_sha256"] == HASHES
        )
        assert row["instruction"] and 1 <= row["steps"] <= 500
        assert [q["step"] for q in row["queries"]] == list(range(0, row["steps"], K))
        for q in row["queries"]:
            step, shift = q["step"], q["shift"]
            assert q["age"] == min(step, delay)
            assert (
                0 <= shift <= min(MAX_DELAY, step)
                and q["state_index"] == step - shift
                and q["chunk_start"] == shift
            )
            if name in ("sync", "naive"):
                assert shift == 0
            if name == "oracle":
                assert shift == q["age"]
            if name == "matcher":
                p = np.asarray(q["probabilities"])
                assert (
                    len(p) == 35
                    and np.isclose(p.sum(), 1)
                    and p.argmax() == shift
                    and not p[step + 1 :].any()
                )
        if name == "sync":
            assert [(q["step"], q["delay"]) for q in row["replay"]] == [
                (t, d) for t in range(0, row["steps"], K) for d in DELAYS
            ]
            for q in row["replay"]:
                assert q["age"] == min(q["step"], q["delay"])
                assert all(0 <= q[m] <= min(q["step"], MAX_DELAY) for m in HASHES)
        rows[key] = row
    names = ("naive", "position", "matcher", "oracle")
    expected = {
        (s, n, d)
        for s in SEEDS
        for n, d in [("sync", 0)] + [(n, d) for d in DELAYS for n in names]
    }
    assert set(rows) == expected
    sync = sum(rows[s, "sync", 0]["success"] for s in SEEDS)
    summary = {
        "seeds": list(SEEDS),
        "episodes": len(rows),
        "sync_success": sync,
        "conditions": {},
    }
    for d in DELAYS:
        successes = {m: [s for s in SEEDS if rows[s, m, d]["success"]] for m in names}
        results = {
            "success_seeds": successes,
            "paired_matcher_only": sorted(
                set(successes["matcher"]) - set(successes["position"])
            ),
            "paired_position_only": sorted(
                set(successes["position"]) - set(successes["matcher"])
            ),
        }
        for group in ("startup", "post_startup"):
            shared = [
                q
                for s in SEEDS
                for q in rows[s, "sync", 0]["replay"]
                if q["delay"] == d
                and ((q["step"] >= MAX_DELAY) == (group == "post_startup"))
            ]
            results[group] = {
                name: error_metrics([q[name] - q["age"] for q in shared])
                for name in HASHES
            }
        results["closed_loop_post_startup"] = {
            name: error_metrics(
                [
                    q["shift"] - q["age"]
                    for s in SEEDS
                    for q in rows[s, name, d]["queries"]
                    if q["step"] >= MAX_DELAY
                ]
            )
            for name in HASHES
        }
        seed_mae = {name: [] for name in HASHES}
        for s in SEEDS:
            qs = [
                q
                for q in rows[s, "sync", 0]["replay"]
                if q["delay"] == d and q["step"] >= MAX_DELAY
            ]
            if qs:
                for name in HASHES:
                    seed_mae[name].append(
                        12.5 * mean(abs(q[name] - q["age"]) for q in qs)
                    )
        results["equal_seed_mae_ms"] = {
            name: mean(values) for name, values in seed_mae.items()
        }
        paired = np.array(seed_mae["matcher"]) - seed_mae["position"]
        rng = np.random.default_rng(27310)
        ci = np.percentile(
            rng.choice(paired, (10000, len(paired))).mean(1), [2.5, 97.5]
        )
        results["equal_seed_mae_delta_ms"] = {
            "seeds": len(paired),
            "matcher_minus_position": mean(paired),
            "bootstrap95": ci.tolist(),
        }
        summary["conditions"][str(d)] = results
    save_json(OUTPUT / "summary.json", summary)
    lines = [
        "# Faucet-open transfer from button-press",
        "",
        (
            "Both button-press heads, their training normalization, the matcher's calibration, the visual encoder, "
            "and SmolVLA were fixed. Seeds 11000–11029 were paired across nine conditions on faucet-open-v3. "
            "The simulator runs at 80 Hz and pauses during policy inference. The execution horizon is 16 actions."
        ),
        "",
        "| Delay | Shared MAE, position | Shared MAE, matcher | Naive | Position | Matcher | True-delay oracle |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d, r in summary["conditions"].items():
        m = r["post_startup"]
        counts = " | ".join(f"{len(r['success_seeds'][n])}/30" for n in names)
        lines.append(
            f"| {int(d) * 12.5:.0f} ms | {m['position']['mae_ms']:.1f} ms | {m['matcher']['mae_ms']:.1f} ms | {counts} |"
        )
    lines.extend(
        [
            "",
            (
                f"Synchronized reference success was {sync}/30. The error columns score the same delayed frames "
                "and causal state/action histories from synchronized faucet trajectories. Startup is excluded "
                "(first eligible query at step 48). Each query receives equal weight. Success is measured in separate "
                "closed-loop episodes using each method's actions."
            ),
            "",
        ]
    )
    for d, r in summary["conditions"].items():
        cl = r["closed_loop_post_startup"]
        per_seed = r["equal_seed_mae_ms"]
        delta = r["equal_seed_mae_delta_ms"]
        lo, hi = delta["bootstrap95"]
        lines.append(
            f"* At {int(d) * 12.5:.0f} ms, {len(r['paired_matcher_only'])} seeds succeeded only with the matcher "
            f"and {len(r['paired_position_only'])} only with position matching. On the shared replay, the "
            f"equal-seed MAEs were {per_seed['position']:.1f} ms for position and {per_seed['matcher']:.1f} ms for matcher. The paired difference was {delta['matcher_minus_position']:+.1f} ms "
            f"(paired seed-bootstrap 95% interval {lo:+.1f} to {hi:+.1f} ms). During feedback control, "
            f"the position and matcher MAEs were {cl['position']['mae_ms']:.1f} and {cl['matcher']['mae_ms']:.1f} ms respectively."
        )
    lines.extend(
        [
            "",
            (
                "The run includes every first-attempt environment outcome. See summary.json for startup, "
                "signed errors, and seed-level success lists. episodes/ contains the estimates, "
                "source indices, action shifts, and success for each episode."
            ),
            "",
            "Reproduce from the repository root using the idl-vla-metaworld Python environment.",
            "",
            "```bash",
            "export PYTHONPATH=src",
            'for i in 0 1 2; do python scripts/faucet_transfer.py --worker "$i"; done',
            "python scripts/summarize_faucet_transfer.py",
            "```",
        ]
    )
    save_atomic(
        OUTPUT / "report.md", lambda f: f.write(("\n".join(lines) + "\n").encode())
    )


if __name__ == "__main__":
    summarize()
