from __future__ import annotations

import pytest
import torch

from lerobot_metaworld_baseline.diagnostics import fixed_noise_language_diagnostic


class LanguageSensitivePolicy:
    def __init__(self) -> None:
        self.reset_count = 0
        self.seen_noise: list[torch.Tensor] = []

    def reset(self) -> None:
        self.reset_count += 1

    def predict_action_chunk(self, batch, noise=None):
        self.seen_noise.append(noise.clone())
        prompt_signal = batch["observation.language.tokens"].float().sum()
        return noise + prompt_signal


def _batches() -> dict[str, dict[str, torch.Tensor]]:
    image = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
    state = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    return {
        name: {
            "observation.images.camera1": image.clone(),
            "observation.state": state.clone(),
            "observation.language.tokens": torch.tensor([[token]]),
            "processor.metadata": {"source": "not a model observation tensor"},
        }
        for name, token in (("correct", 1), ("blank", 0), ("wrong", 2))
    }


def test_fixed_noise_language_diagnostic_holds_observation_and_noise_constant() -> None:
    policy = LanguageSensitivePolicy()
    noise = torch.tensor([[[0.25, -0.5]]])
    result = fixed_noise_language_diagnostic(policy, _batches(), noise)

    assert policy.reset_count == 3
    assert all(torch.equal(seen, noise) for seen in policy.seen_noise)
    assert result["observation_hashes_match"] is True
    assert result["noise_reused"] is True
    assert result["actions"]["correct"]["differs_from_correct"] is False
    assert result["actions"]["blank"]["differs_from_correct"] is True
    assert result["actions"]["wrong"]["differs_from_correct"] is True
    assert result["actions"]["blank"]["max_abs_delta_from_correct"] == 1.0
    assert result["actions"]["wrong"]["max_abs_delta_from_correct"] == 1.0


def test_language_diagnostic_rejects_observation_drift() -> None:
    batches = _batches()
    batches["wrong"]["observation.state"][0, 0] = 999
    with pytest.raises(ValueError, match="fixed observation"):
        fixed_noise_language_diagnostic(
            LanguageSensitivePolicy(), batches, torch.zeros(1, 1, 2)
        )
