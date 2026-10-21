"""Exercise the upstream queue itself, using synthetic chunks instead of weights."""
from copy import deepcopy
import types

import pytest

from lerobot_metaworld_baseline.cadence import (
    CADENCES, CadenceRecorder, install_cadence_hooks, select_cadence, validate_cadence)


def native_episode(k, length=79):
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
        offset = 1000*len(calls)
        calls.append(batch["step"])
        return (offset+torch.arange(50, dtype=torch.float32)).reshape(1, 50, 1).expand(1, 50, 4)

    # Install on the class so the evidence hook observes the synthetic chunks.
    original_chunk = policy_class._get_action_chunk
    policy_class._get_action_chunk = synthetic_chunk

    class Env:
        def step(self, action):
            return None, 1., False, False, {"is_success": False}

    recorder = CadenceRecorder(k)
    actions = []
    try:
        with install_cadence_hooks(Env, policy_class, recorder):
            env = Env()
            for step in range(length):
                action = policy.select_action({"step": step})
                actions.append(action[0, 0].item())
                env.step(action)
        assert policy_class._get_action_chunk is synthetic_chunk
        policy.reset()
        assert len(policy._queues["action"]) == 0
        assert policy._queues["action"].maxlen == k
    finally:
        policy_class._get_action_chunk = original_chunk
    return recorder, actions, calls


@pytest.mark.parametrize("k", CADENCES)
def test_native_queue_uses_prefix_replans_and_resets(k):
    recorder, actions, calls = native_episode(k)
    assert calls == list(range(0, 79, k))
    assert actions == [(step//k)*1000+step%k for step in range(79)]
    result = validate_cadence(k, recorder.to_dict(), recorder.steps,
                             {"model_calls": [{} for _ in calls]})
    assert result["query_steps"] == calls


@pytest.mark.parametrize("fault", ["query_step", "prefix", "chunk_shape", "cadence", "queue", "extra_call"])
def test_cadence_rejects_wrong_controller_evidence(fault):
    recorder, _, calls = native_episode(20)
    evidence = deepcopy(recorder.to_dict())
    camera = {"model_calls": [{} for _ in calls]}
    if fault == "query_step": evidence["queries"][1]["step"] = 19
    if fault == "prefix": evidence["selections"][0]["action_sha256"] = "wrong prefix"
    if fault == "chunk_shape": evidence["queries"][0]["generated_shape"] = [1, 20, 4]
    if fault == "cadence": evidence["effective_config"]["n_action_steps"] = 50
    if fault == "queue": evidence["selections"][0]["queue_length_after"] = 49
    if fault == "extra_call": camera["model_calls"].append({})
    with pytest.raises(AssertionError):
        validate_cadence(20, evidence, recorder.steps, camera)


def test_selection_prefers_smallest_reliable_cadence():
    rows = [dict(k=k, metrics_available=True, episode_count=10, success_count=10) for k in CADENCES]
    assert select_cadence(rows) == 10
    rows[-1]["success_count"] = 8
    assert select_cadence(rows) == 20
    rows[1]["metrics_available"] = False
    assert select_cadence(rows) == 50
    rows[0]["success_count"] = 8
    assert select_cadence(rows) is None
