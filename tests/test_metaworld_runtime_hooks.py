from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot_metaworld_baseline.runtime_hooks import (
    AuditRecorder,
    capture_error,
    install_runtime_hooks,
)


class FakeEnv:
    task_description = "Push the puck to a goal"
    _max_episode_steps = 500

    def __init__(self) -> None:
        self.result = (
            {
                "pixels": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
                "agent_pos": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
            },
            {"is_success": False},
        )

    def reset(self, seed=None, **kwargs):
        return self.result


class FakePolicy:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.result = torch.tensor([[[0.25, -0.5]]])
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.meta_weight = torch.nn.Parameter(torch.empty(1, device="meta"))
        self.config = SimpleNamespace(robot_state_feature=SimpleNamespace(shape=(6,)))

    def parameters(self):
        yield self.weight
        yield self.meta_weight

    def prepare_images(self, batch):
        real = batch["observation.images.camera1"]
        return (
            [real, torch.full_like(real, -1), torch.full_like(real, -1)],
            [
                torch.tensor([True]),
                torch.tensor([False]),
                torch.tensor([False]),
            ],
        )

    def prepare_state(self, batch):
        return torch.nn.functional.pad(batch["observation.state"], (0, 28))

    def _get_action_chunk(self, batch, noise=None):
        self.events.append("model")
        self.prepare_images(batch)
        self.prepare_state(batch)
        return self.result

    def pop_queued_action(self):
        return self.result[:, 0]


def test_hooks_are_transparent_filter_unseeded_resets_and_classify_model_calls() -> None:
    events: list[str] = []
    times = iter([20.0, 20.05])
    recorder = AuditRecorder("padded_2", 1000, clock=lambda: next(times))
    recorder.record_runtime(cuda_available=True, cuda_device_name="Test CUDA Device")
    env = FakeEnv()
    policy = FakePolicy(events)
    batch = {
        "observation.images.camera1": torch.linspace(0, 1, 24).reshape(1, 3, 2, 4),
        "observation.state": torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
        "observation.language.tokens": torch.tensor([[1, 2, 3]]),
        "observation.language.attention_mask": torch.tensor([[1, 1, 1]]),
    }

    def synchronize() -> None:
        events.append("sync")

    original_env_reset = FakeEnv.reset
    original_chunk = FakePolicy._get_action_chunk
    with install_runtime_hooks(
        FakeEnv, FakePolicy, recorder, synchronize=synchronize
    ):
        assert env.reset() is env.result
        assert env.reset(seed=1000) is env.result
        action_chunk = policy._get_action_chunk(batch)
        queued_action = policy.pop_queued_action()

    assert FakeEnv.reset is original_env_reset
    assert FakePolicy._get_action_chunk is original_chunk
    assert action_chunk is policy.result
    assert queued_action.data_ptr() == policy.result[:, 0].data_ptr()
    assert events == ["sync", "model", "sync"]

    audit = recorder.to_dict()
    assert len(audit["reset_events"]) == 1
    assert audit["reset_events"][0]["seed"] == 1000
    assert audit["prompt"] == {
        "text": "Push the puck to a goal",
        "source": "task_description",
        "task_id_passed_to_model": False,
    }
    assert len(audit["model_calls"]) == 1
    call = audit["model_calls"][0]
    assert call["latency_ms"] == pytest.approx(50.0)
    assert call["visual_inputs"] == {
        "real": 1,
        "masked_placeholders": 2,
        "total": 3,
    }
    assert call["image_mask_values"] == [[True], [False], [False]]
    assert call["image_ranges"] == [[0.0, 1.0], [-1.0, -1.0], [-1.0, -1.0]]
    assert call["raw_state_shape"] == [1, 4]
    assert call["prepared_state_shape"] == [1, 32]
    assert call["model_batch"]["task_id_input_present"] is False
    assert call["model_batch"]["language_token_keys"] == [
        "observation.language.attention_mask",
        "observation.language.tokens",
    ]
    assert call["devices"]["policy_parameter"] == "cpu"
    assert call["devices"]["policy_parameter_devices"] == ["cpu", "meta"]
    assert call["devices"]["model_inputs"] == {
        "observation.images.camera1": "cpu",
        "observation.language.attention_mask": "cpu",
        "observation.language.tokens": "cpu",
        "observation.state": "cpu",
    }
    assert audit["runtime"] == {
        "cuda_available": True,
        "cuda_device_name": "Test CUDA Device",
    }
    assert any("declares 6D state" in warning for warning in audit["warnings"])


def test_recorder_has_failure_safe_runtime_evidence_before_imports() -> None:
    assert AuditRecorder("no_padding", 1000).to_dict()["runtime"] == {
        "cuda_available": False,
        "cuda_device_name": None,
    }


def test_invalid_runtime_contract_is_recorded_without_changing_model_return() -> None:
    recorder = AuditRecorder("no_padding", 1000, clock=iter([1.0, 1.1]).__next__)
    events: list[str] = []
    policy = FakePolicy(events)

    with install_runtime_hooks(FakeEnv, FakePolicy, recorder, synchronize=lambda: None):
        result = policy._get_action_chunk(
            {
                "observation.images.camera1": torch.zeros(1, 3, 2, 4),
                "observation.state": torch.zeros(1, 4),
            }
        )

    assert result is policy.result
    assert recorder.to_dict()["model_calls"][0]["contract_valid"] is False
    assert "expected 1 model images" in recorder.to_dict()["model_calls"][0]["audit_error"]


def test_capture_error_preserves_type_message_and_traceback() -> None:
    try:
        raise RuntimeError("camera count mismatch")
    except RuntimeError as exc:
        captured = capture_error(exc)

    assert captured["type"] == "RuntimeError"
    assert captured["message"] == "camera count mismatch"
    assert "raise RuntimeError(\"camera count mismatch\")" in captured["traceback"]
    assert captured["traceback"].endswith("RuntimeError: camera count mismatch\n")
