"""Shift hooks on the real SmolVLA queue (synthetic chunks, no weights), mirroring tests/test_metaworld_cadence.py."""
from __future__ import annotations

from copy import deepcopy
import types

import pytest

from lerobot_metaworld_baseline.audit import hash_array
from lerobot_metaworld_baseline.cadence import install_cadence_hooks
from lerobot_metaworld_delay.shift import (
    ShiftCadenceRecorder, ShiftRecorder, install_action_shift_hooks, shift_chunk, verify_shift, verify_shift_cadence)


def shifted_episode(k, delay, length):
    torch = pytest.importorskip("torch")
    native = pytest.importorskip("lerobot.policies.smolvla.modeling_smolvla")
    policy_class = native.SmolVLAPolicy
    policy = object.__new__(policy_class)
    torch.nn.Module.__init__(policy)
    policy.config = types.SimpleNamespace(chunk_size=50, n_action_steps=k, num_steps=10,
                                         empty_cameras=0, rtc_config=None, adapt_to_pi_aloha=False)
    policy.reset()
    calls = []

    def synthetic_chunk(self, batch, noise=None):
        offset = 1000 * len(calls)
        calls.append(batch["step"])
        return (offset + torch.arange(50, dtype=torch.float32)).reshape(1, 50, 1).expand(1, 50, 4).contiguous()

    class Env:
        def step(self, action):
            return None, 1., False, False, {"is_success": False}

    original_chunk = policy_class._get_action_chunk
    policy_class._get_action_chunk = synthetic_chunk
    shift = ShiftRecorder(delay)
    cadence = ShiftCadenceRecorder(k)
    actions = []
    try:
        with install_action_shift_hooks(Env, policy_class, shift):      # innermost: audits see the shifted chunk
            with install_cadence_hooks(Env, policy_class, cadence):
                env = Env()
                for step in range(length):
                    action = policy.select_action({"step": step})
                    actions.append(action[0, 0].item())
                    env.step(action)
        assert policy_class._get_action_chunk is synthetic_chunk and Env.step.__name__ == "step"
    finally:
        policy_class._get_action_chunk = original_chunk
    return shift, cadence, actions, calls


def test_shift_chunk_drops_a_prefix_and_repeats_the_last_action():
    torch = pytest.importorskip("torch")
    chunk = torch.arange(50, dtype=torch.float32).reshape(1, 50, 1).expand(1, 50, 4)
    assert shift_chunk(chunk, 0) is chunk
    shifted = shift_chunk(chunk, 8)
    assert shifted.shape == (1, 50, 4)
    assert shifted[0, :42, 0].tolist() == list(range(8, 50)) and shifted[0, 42:, 0].tolist() == [49.0] * 8
    with pytest.raises(ValueError):
        shift_chunk(chunk, 50)


@pytest.mark.parametrize("k,delay,length", [(10, 16, 45), (42, 8, 100), (18, 32, 60)])
def test_shifted_queue_executes_chunk_from_the_effective_delay(k, delay, length):
    shift, cadence, actions, calls = shifted_episode(k, delay, length)
    query_steps = list(range(0, length, k))
    assert calls == query_steps
    expected = []
    for step in range(length):
        i, offset = divmod(step, k)
        expected.append(1000 * i + min(query_steps[i], delay) + offset)
    assert actions == expected  # the first query is unshifted; later ones start at index min(t, d); never a padded action
    rows = shift.to_dict()["queries"]
    assert [r["effective_shift"] for r in rows] == [min(t, delay) for t in query_steps]
    assert rows[0]["native_chunk_sha256"] == rows[0]["shifted_chunk_sha256"]
    assert rows[1]["native_chunk_sha256"] != rows[1]["shifted_chunk_sha256"]
    camera = {"model_calls": [{} for _ in calls]}
    cadence_dict = cadence.to_dict()
    assert verify_shift_cadence(k, cadence_dict, cadence.steps, camera)["query_steps"] == query_steps
    result = verify_shift(shift.to_dict(), cadence_dict, delay=delay, k=k)
    assert result == {"shift_valid": True, "shift_rows": len(query_steps), "max_effective_shift": delay,
                      "shifted_queries": len(query_steps) - 1}


def test_shift_verification_rejects_padding_and_tampering():
    shift, cadence, _, calls = shifted_episode(10, 16, 35)
    cadence_dict = cadence.to_dict()
    with pytest.raises(AssertionError, match="padded"):
        verify_shift(shift.to_dict(), cadence_dict, delay=41, k=10)
    tampered = deepcopy(shift.to_dict())
    tampered["queries"][1]["shifted_chunk_sha256"] = tampered["queries"][1]["native_chunk_sha256"]
    with pytest.raises(AssertionError):
        verify_shift(tampered, cadence_dict, delay=16, k=10)
    wrong_shift = deepcopy(shift.to_dict())
    wrong_shift["queries"][2]["effective_shift"] = 10
    with pytest.raises(AssertionError):
        verify_shift(wrong_shift, cadence_dict, delay=16, k=10)
    with pytest.raises(AssertionError):
        verify_shift(shift.to_dict(), cadence_dict, delay=8, k=10)
    bad_cadence = deepcopy(cadence_dict)
    bad_cadence["effective_config"]["n_action_steps"] = 20
    with pytest.raises(AssertionError):
        verify_shift_cadence(10, bad_cadence, cadence.steps, {"model_calls": [{} for _ in calls]})


def test_recorders_validate_arguments():
    with pytest.raises(ValueError):
        ShiftRecorder(-1)
    with pytest.raises(ValueError):
        ShiftRecorder(True)
    with pytest.raises(ValueError):
        ShiftCadenceRecorder(51)
    assert ShiftCadenceRecorder(42).k == 42 and ShiftRecorder(0).effective_shift() == 0
    assert ShiftRecorder(3).to_dict() == {"delay": 3, "chunk_size": 50, "queries": []}
