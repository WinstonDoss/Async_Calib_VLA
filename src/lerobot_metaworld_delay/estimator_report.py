"""Summarize a complete five-seed pilot and the corresponding offline test."""

import json
from math import isclose
from pathlib import Path
from statistics import median

from .estimator_data import REVISION, save_atomic


def write_report(out: Path, suffix: str = ""):
    """``suffix`` selects an encoder's outputs, e.g. "-siglip-mw"; "" is ResNet-18."""
    offline = json.loads((out / f"offline{suffix}.json").read_text())
    summary = json.loads((out / f"pilot-summary{suffix}.json").read_text())
    manifest = json.loads((out / "dataset.json").read_text())
    episodes = list(manifest["episodes"].values())
    rows = [
        json.loads(path.read_text()) for path in sorted((out / f"pilot{suffix}").glob("*.json"))
    ]
    if len(rows) != 45:
        raise ValueError("expected 45 completed pilot episodes")
    for row in rows:
        queries = row["queries"]
        if [q["step"] for q in queries] != list(range(0, row["steps"], 16)):
            raise ValueError("missing or extra pilot queries")
        for q in queries:
            t, shift = q["step"], q["shift"]
            if not (
                0 <= shift <= min(t, 34)
                and q["age"] == min(t, row["delay"])
                and q["state_index"] == t - shift
                and q["chunk_start"] == shift
            ):
                raise ValueError("pilot retrieval/shift audit failed")
            if row["condition"] == "matcher":
                probs = q["probabilities"]
                if (
                    len(probs) != 35
                    or not isclose(sum(probs), 1, abs_tol=1e-5)
                    or probs.index(max(probs)) != shift
                    or any(probs[t + 1 :])
                ):
                    raise ValueError("invalid matcher probability record")
    lines = [
        "# Hidden camera-delay pilot on button-press-topdown-v3"
        + (f" ({suffix.lstrip('-')} encoder)" if suffix else ""),
        "",
        f"Frozen SmolVLA {REVISION[:7]}, corner2 camera, 80 Hz, 16 actions per query.",
        (
            f"The 160 synchronized episodes contain {sum(r['steps'] + 1 for r in episodes):,} observations. "
            f"{sum(r['success'] for r in episodes)}/160 episodes succeeded."
        ),
        (
            "Seeds 10000–10119 trained the heads, 10120–10139 selected checkpoints and fitted temperature, "
            "and 10140–10159 supplied the offline test. Each valid query time is scored at all 35 requested delays."
        ),
        "",
        "| Estimator | Post-startup MAE (steps) | MAE (ms) | Signed error at 200 ms (steps) | At 400 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("position", "matcher"):
        group = offline[name]
        main = group["post_startup"]
        lines.append(
            f"| {name} | {main['mae_steps']:.2f} | {main['mae_ms']:.1f} | "
            f"{group['200ms']['signed_steps']:+.2f} | {group['400ms']['signed_steps']:+.2f} |"
        )
    prob = offline["matcher"]["post_startup"]
    lines.extend(
        [
            "",
            (
                f"Signed error is estimate minus effective delay. Post-startup queries have a full delay buffer. "
                f"The matcher's 90% prediction set covers {prob['coverage90']:.1%} of test labels "
                f"with a mean size of {prob['mean_set_size90']:.1f} candidate delays and NLL {prob['nll']:.3f}."
            ),
            "",
            "| Pilot condition | 200 ms successes | 400 ms successes |",
            "|---|---:|---:|",
        ]
    )
    counts = summary["successes"]
    for name in ("naive", "position", "matcher", "oracle"):
        lines.append(
            f"| {name} | {counts[f'{name}-16']}/5 | {counts[f'{name}-32']}/5 |"
        )
    lines.extend(
        [
            "",
            (
                f"Synchronized reference: {counts['sync-0']}/5. All conditions used seeds 10200–10204. "
                "Each seed was evaluated once per condition. The simulator pauses during inference."
            ),
            "",
        ]
    )
    for name in ("position", "matcher"):
        times = [
            q["estimator_ms"]
            for r in rows
            if r["condition"] == name
            for q in r["queries"]
        ]
        lines.append(
            f"* Median {name} estimator latency including RGB preprocessing: {median(times):.1f} ms."
        )
    lines.extend(
        [
            "",
            (
                "This five-seed pilot covers fixed delays on one task. Test windows come from synchronized "
                "rollouts with offline image shifts. See offline.json for startup results and pilot/ for query records."
            ),
        ]
    )
    save_atomic(
        out / f"report{suffix}.md", lambda f: f.write(("\n".join(lines) + "\n").encode())
    )
