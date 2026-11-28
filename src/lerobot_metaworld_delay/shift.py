"""Action-time alignment: execute each generated chunk from index min(t, d), the image's effective delay."""
from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any

from lerobot_metaworld_baseline.audit import hash_array
from lerobot_metaworld_baseline.cadence import CadenceRecorder

CHUNK_SIZE = 50


def _validate_int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an int in {low}..{high}, got {value!r}")
    return value


class ShiftRecorder:
    """Counts executed env steps through the env step patch and records every shifted query."""

    def __init__(self, delay: int) -> None:
        self.delay = _validate_int(delay, "delay", 0, CHUNK_SIZE - 1)
        self.step_count = 0
        self.queries: list[dict[str, Any]] = []

    def effective_shift(self) -> int:
        return min(self.step_count, self.delay)

    def to_dict(self) -> dict[str, Any]:
        return {"delay": self.delay, "chunk_size": CHUNK_SIZE, "queries": list(self.queries)}


class ShiftCadenceRecorder(CadenceRecorder):
    """CadenceRecorder for shift cells, whose execution horizon k is 50 - d for k=50 cells."""

    def __init__(self, k: int) -> None:
        self.k = _validate_int(k, "k", 1, CHUNK_SIZE)
        self.config = None
        self.queries = []
        self.selections = []
        self.steps = []
        self.started_at = None
        self.ended_at = None


def shift_chunk(chunk, shift: int):
    """Drop the first ``shift`` actions and repeat the last one so the shape stays [B, 50, A]."""
    import torch
    if shift == 0:
        return chunk
    if shift >= chunk.shape[1]:
        raise ValueError(f"shift {shift} must be smaller than the chunk length {chunk.shape[1]}")
    return torch.cat([chunk[:, shift:], chunk[:, -1:].expand(-1, shift, -1)], dim=1)


@contextmanager
def install_action_shift_hooks(env_class, policy_class, recorder: ShiftRecorder):
    """Patch at class level. Install BEFORE install_runtime_hooks so it is innermost and both audits hash the shifted chunk."""
    original_step = env_class.step
    original_chunk = policy_class._get_action_chunk

    def step(env, action):
        result = original_step(env, action)
        recorder.step_count += 1
        return result

    def chunk(policy, batch, *args, **kwargs):
        native = original_chunk(policy, batch, *args, **kwargs)
        shift = recorder.effective_shift()
        shifted = shift_chunk(native, shift)
        recorder.queries.append({"step": recorder.step_count, "effective_shift": shift,
                                 "native_chunk_sha256": hash_array(native),
                                 "shifted_chunk_sha256": hash_array(shifted)})
        return shifted

    env_class.step = step
    policy_class._get_action_chunk = chunk
    try:
        yield
    finally:
        env_class.step = original_step
        policy_class._get_action_chunk = original_chunk


def verify_shift_cadence(k, cadence, trace, camera_audit):
    """validate_cadence for an arbitrary 1 <= k <= 50 (CadenceRecorder only accepts 50/20/10)."""
    assert 1 <= k <= CHUNK_SIZE and cadence["k"] == k
    assert cadence["effective_config"] == {"chunk_size": 50, "n_action_steps": k, "num_steps": 10,
                                           "empty_cameras": 0, "rtc_enabled": False}
    count = len(trace)
    assert 1 <= count <= 500
    queries = cadence["queries"]
    assert [q["step"] for q in queries] == list(range(0, count, k))
    assert len(queries) == math.ceil(count / k) == len(camera_audit["model_calls"])
    for query in queries:
        assert query["generated_shape"] == [1, 50, 4]
        assert query["queue_length_before"] == 0 and query["queue_maxlen"] == k
        assert query["policy_in_eval_mode"] and not query["output_requires_grad"]
        assert len(query["queued_action_hashes"]) == k
    selections = cadence["selections"]
    assert len(selections) == count
    for index, selection in enumerate(selections):
        offset = index % k
        assert selection["step"] == index
        assert selection["queue_length_before"] == (0 if offset == 0 else k - offset)
        assert selection["queue_length_after"] == k - offset - 1
        assert selection["action_sha256"] == queries[index // k]["queued_action_hashes"][offset]
    assert math.isfinite(cadence["controller_wall_seconds"]) and cadence["controller_wall_seconds"] > 0
    return {"query_steps": [q["step"] for q in queries], "model_calls": len(queries),
            "controller_wall_seconds": cadence["controller_wall_seconds"], "cadence_contract_valid": True}


def verify_shift(shift: dict, cadence: dict, *, delay: int, k: int) -> dict:
    """Every query shifted by min(step, delay), audits saw the shifted chunk, and no padded action could execute."""
    assert delay + k <= CHUNK_SIZE, f"delay {delay} + k {k} > {CHUNK_SIZE}: a padded action would be executed"
    assert shift["delay"] == delay and shift["chunk_size"] == CHUNK_SIZE
    rows, queries = shift["queries"], cadence["queries"]
    assert len(rows) == len(queries) >= 1
    for row, query in zip(rows, queries, strict=True):
        assert row["step"] == query["step"]
        assert row["effective_shift"] == min(row["step"], delay)
        assert row["shifted_chunk_sha256"] == query["generated_actions_sha256"]
        assert (row["native_chunk_sha256"] == row["shifted_chunk_sha256"]) == (row["effective_shift"] == 0)
    return {"shift_valid": True, "shift_rows": len(rows),
            "max_effective_shift": max(row["effective_shift"] for row in rows),
            "shifted_queries": sum(row["effective_shift"] > 0 for row in rows)}
