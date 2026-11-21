"""Prespecified design of the fixed temporal-delay sweep: seeds, cells, gate."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

DELAY_SEEDS = tuple(range(3000, 3030))
SMOKE_SEEDS = (2900, 2901)
PRIOR_SEEDS = tuple(range(1000, 1010)) + tuple(range(2000, 2030))
DELAYS = (2, 4, 8, 16, 32, 64)
CONDITIONS = ("sync", "naive", "oracle")
TASK_CADENCES = (("drawer-close-v3", 10), ("button-press-topdown-v3", 50))
TASK_DESCRIPTIONS = {"drawer-close-v3": "Push and close a drawer",
                     "button-press-topdown-v3": "Press a button from the top"}
ENV_FPS = 80
STEP_MS = 1000 / ENV_FPS
MIN_DEGRADATION = 6
GATE_RULE = ("per task and delay d on paired seeds: D = sync successes - naive successes, "
             "R = oracle successes - naive successes; the task passes if some d has D >= 6 "
             "(20 points of 30) and R >= ceil(D/2); if no d has D >= 6 the task is "
             "insensitive at tested delays; McNemar p-values are descriptive only")
DELAY_SEMANTICS = ("the wrapper serves pixels from step max(t-d, 0), holding the reset observation "
                   "during the first d steps (effective delay min(t, d)); naive serves current "
                   "agent_pos, oracle serves agent_pos from the same stale step; the delay is applied "
                   "at every env step and the policy consumes observations at query steps 0,k,2k,...")


def required_recovery(degradation: int) -> int:
    return math.ceil(degradation / 2)


@dataclass(frozen=True)
class DelayCell:
    task: str
    k: int
    condition: str
    delay: int
    seed: int

    def __post_init__(self) -> None:
        if (self.task, self.k) not in TASK_CADENCES:
            raise ValueError(f"unknown task/cadence {(self.task, self.k)!r}")
        if self.condition not in CONDITIONS:
            raise ValueError(f"unknown condition {self.condition!r}")
        if self.condition == "sync" and self.delay != 0:
            raise ValueError("sync cells must have delay 0")
        if self.condition != "sync" and self.delay not in DELAYS:
            raise ValueError(f"delay {self.delay} is not in {DELAYS}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError(f"seed must be a nonnegative int, got {self.seed!r}")

    @property
    def image_delay(self) -> int:
        return self.delay

    @property
    def state_delay(self) -> int:
        return self.delay if self.condition == "oracle" else 0

    @property
    def label(self) -> str:
        return f"{self.task}-{self.condition}-d{self.delay}-{self.seed}"

    @property
    def relative_dir(self) -> Path:
        return Path("episodes") / self.task / self.condition / f"d{self.delay}" / str(self.seed)

    def env_overrides(self, audit_path: Path) -> list[str]:
        return ["--env.type=metaworld_fixed_delay", f"--env.task=metaworld-{self.task}",
                f"--env.image_delay={self.image_delay}", f"--env.state_delay={self.state_delay}",
                "--env.freeze_state=false", f"--env.delay_audit_path={audit_path}"]

def cells(seeds: Sequence[int] = DELAY_SEEDS, tasks=TASK_CADENCES, delays=DELAYS) -> tuple[DelayCell, ...]:
    """Seed-major, then task, then sync followed by (naive, oracle) per delay."""
    out: list[DelayCell] = []
    for seed in seeds:
        for task, k in tasks:
            out.append(DelayCell(task, k, "sync", 0, seed))
            for delay in delays:
                out.append(DelayCell(task, k, "naive", delay, seed))
                out.append(DelayCell(task, k, "oracle", delay, seed))
    return tuple(out)


def seed_preflight(roots: Iterable[Path], seeds: Sequence[int], *, exclude: Path | None = None) -> dict[str, Any]:
    """Scan every protocol.json under roots; refuse unverifiable or reused seeds."""
    records = []
    used: set[int] = set()
    excluded = exclude.resolve() if exclude is not None else None
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("protocol.json")):
            if excluded is not None and excluded in path.resolve().parents:
                continue
            value = json.loads(path.read_text())
            found = set(value.get("seeds", []))
            if type(value.get("seed")) is int:
                found.add(value["seed"])
            used.update(found)
            records.append({"path": str(path), "seeds": sorted(found)})
    if not records:
        raise ValueError("no protocol.json scanned under " + ", ".join(str(r) for r in roots)
                         + "; refusing to certify fresh seeds")
    overlap = sorted(used.intersection(seeds))
    if overlap:
        raise ValueError(f"requested seeds already appear in prior protocols: {overlap}")
    return {"requested_seeds": list(seeds), "historical_seeds": sorted(used), "overlap": [],
            "protocols_scanned": len(records), "protocols_checked": records, "fresh_seeds_verified": True}
