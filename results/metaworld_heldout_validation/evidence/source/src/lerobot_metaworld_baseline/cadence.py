"""Observe the native SmolVLA queue without changing its controller behavior."""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
from typing import Any

from .audit import hash_array

CADENCES = (50, 20, 10)


class CadenceRecorder:
    def __init__(self, k: int):
        if k not in CADENCES:
            raise ValueError(f"k must be one of {CADENCES}")
        self.k = k
        self.config: dict[str, Any] | None = None
        self.queries: list[dict[str, Any]] = []
        self.selections: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.started_at: float | None = None
        self.ended_at: float | None = None

    def capture_config(self, policy):
        cfg = policy.config
        value = {key: getattr(cfg, key) for key in (
            "chunk_size", "n_action_steps", "num_steps", "empty_cameras")}
        value["rtc_enabled"] = bool(cfg.rtc_config and cfg.rtc_config.enabled)
        if self.config is not None and self.config != value:
            raise RuntimeError("policy configuration changed during the episode")
        self.config = value

    def to_dict(self):
        duration = None
        if self.started_at is not None and self.ended_at is not None:
            duration = self.ended_at - self.started_at
        return {"k": self.k, "effective_config": self.config,
                "queries": self.queries, "selections": self.selections,
                "controller_wall_seconds": duration}


@contextmanager
def install_cadence_hooks(env_class, policy_class, recorder: CadenceRecorder):
    """Wrap calls after camera-audit installation; restore every method on exit."""
    original_step = env_class.step
    original_select = policy_class.select_action
    original_chunk = policy_class._get_action_chunk

    def chunk(policy, batch, *args, **kwargs):
        recorder.capture_config(policy)
        step = len(recorder.steps)
        queue_length = len(policy._queues["action"])
        result = original_chunk(policy, batch, *args, **kwargs)
        # One CPU copy for evidence, outside the camera audit's inference timer.
        actions = result.detach().cpu().numpy()
        recorder.queries.append({
            "step": step, "generated_shape": list(result.shape),
            "generated_actions_sha256": hash_array(actions),
            "queued_action_hashes": [hash_array(actions[:, i]) for i in range(recorder.k)],
            "queue_length_before": queue_length,
            "queue_maxlen": policy._queues["action"].maxlen,
            "policy_in_eval_mode": not policy.training,
            "output_requires_grad": bool(result.requires_grad),
        })
        return result

    def select(policy, batch, *args, **kwargs):
        recorder.capture_config(policy)
        if recorder.started_at is None:
            recorder.started_at = time.perf_counter()
        before = len(policy._queues["action"])
        result = original_select(policy, batch, *args, **kwargs)
        recorder.selections.append({
            "step": len(recorder.steps), "queue_length_before": before,
            "queue_length_after": len(policy._queues["action"]),
            "action_sha256": hash_array(result),
        })
        return result

    def step(env, action):
        result = original_step(env, action)
        _, reward, terminated, truncated, info = result
        scalar_info = {str(key): float(value) for key, value in info.items()
                       if isinstance(value, (int, float, bool)) or getattr(value, "ndim", -1) == 0}
        recorder.steps.append({"step": len(recorder.steps) + 1, "reward": float(reward),
                               "terminated": bool(terminated), "truncated": bool(truncated),
                               "info": scalar_info})
        recorder.ended_at = time.perf_counter()
        return result

    env_class.step = step
    policy_class.select_action = select
    policy_class._get_action_chunk = chunk
    try:
        yield
    finally:
        env_class.step = original_step
        policy_class.select_action = original_select
        policy_class._get_action_chunk = original_chunk


def validate_cadence(k, cadence, trace, camera_audit):
    """Verify realized cadence and prefix selection, including incomplete chunks."""
    assert k in CADENCES and cadence["k"] == k
    assert cadence["effective_config"] == {
        "chunk_size": 50, "n_action_steps": k, "num_steps": 10,
        "empty_cameras": 0, "rtc_enabled": False}
    count = len(trace)
    assert 1 <= count <= 500
    queries = cadence["queries"]
    assert [q["step"] for q in queries] == list(range(0, count, k))
    assert len(queries) == math.ceil(count/k) == len(camera_audit["model_calls"])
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
        assert selection["queue_length_before"] == (0 if offset == 0 else k-offset)
        assert selection["queue_length_after"] == k-offset-1
        assert selection["action_sha256"] == queries[index//k]["queued_action_hashes"][offset]
    assert math.isfinite(cadence["controller_wall_seconds"]) and cadence["controller_wall_seconds"] > 0
    return {"query_steps": [q["step"] for q in queries], "model_calls": len(queries),
            "controller_wall_seconds": cadence["controller_wall_seconds"],
            "cadence_contract_valid": True}


def select_cadence(conditions):
    """Prespecified ≥90% screen; prefer more frequent observation updates."""
    eligible = [row["k"] for row in conditions if row["metrics_available"]
                and row["episode_count"] == 10 and row["success_count"] >= 9]
    return min(eligible) if eligible else None
