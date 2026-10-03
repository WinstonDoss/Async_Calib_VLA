from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from lerobot_metaworld_baseline.runner import (
    CommandFailed,
    CommandLogger,
    build_eval_command,
    build_runtime_environment,
    scored_run_specs,
)


def _flags(command: list[str]) -> dict[str, str]:
    return {
        item.split("=", 1)[0]: item.split("=", 1)[1]
        for item in command
        if item.startswith("--") and "=" in item
    }


def test_official_eval_command_is_literal_and_seeded() -> None:
    command = build_eval_command(
        python=Path("/env/bin/python"),
        eval_script=Path("/project/scripts/audited_metaworld_eval.py"),
        checkpoint=Path("/snapshots/checkpoint"),
        condition="padded_2",
        seed=1000,
        output_dir=Path("/run/smoke"),
    )

    assert command[:2] == [
        "/env/bin/python",
        "/project/scripts/audited_metaworld_eval.py",
    ]
    assert _flags(command) == {
        "--policy.path": "/snapshots/checkpoint",
        "--env.type": "metaworld",
        "--env.task": "metaworld-push-v3",
        "--eval.batch_size": "1",
        "--eval.n_episodes": "1",
        "--eval.use_async_envs": "false",
        "--policy.device": "cuda",
        "--rename_map": '{"observation.image":"observation.images.camera1"}',
        "--policy.empty_cameras": "2",
        "--seed": "1000",
        "--output_dir": "/run/smoke",
    }


def test_conditions_only_change_empty_cameras_for_same_seed_and_output() -> None:
    shared = {
        "python": Path("python"),
        "eval_script": Path("eval.py"),
        "checkpoint": Path("checkpoint"),
        "seed": 1004,
        "output_dir": Path("output"),
    }
    padded = _flags(build_eval_command(condition="padded_2", **shared))
    unpadded = _flags(build_eval_command(condition="no_padding", **shared))

    differing = {
        key: (padded[key], unpadded[key])
        for key in padded
        if padded[key] != unpadded[key]
    }
    assert differing == {"--policy.empty_cameras": ("2", "0")}


def test_scored_specs_use_twenty_isolated_seed_directories() -> None:
    specs = scored_run_specs(Path("/run"))

    assert len(specs) == 20
    assert {(spec.condition, spec.seed) for spec in specs} == {
        (condition, seed)
        for condition in ("padded_2", "no_padding")
        for seed in range(1000, 1010)
    }
    assert len({spec.output_dir for spec in specs}) == 20
    assert specs[0].output_dir == Path("/run/episodes/padded_2/1000/upstream")
    assert specs[-1].output_dir == Path("/run/episodes/no_padding/1009/upstream")


def test_runtime_environment_transitions_offline_only_after_download() -> None:
    base = {"PATH": os.environ["PATH"], "HF_HUB_OFFLINE": "stale"}
    online = build_runtime_environment(Path("/project"), base=base, offline=False)
    offline = build_runtime_environment(Path("/project"), base=base, offline=True)

    assert "HF_HUB_OFFLINE" not in online
    assert "TRANSFORMERS_OFFLINE" not in online
    assert offline["HF_HUB_OFFLINE"] == "1"
    assert offline["TRANSFORMERS_OFFLINE"] == "1"
    assert online["HF_HOME"] == "/project/.cache/huggingface"
    assert online["MUJOCO_GL"] == "egl"
    assert online["PYOPENGL_PLATFORM"] == "egl"


def test_command_failure_is_logged_before_exception(tmp_path: Path) -> None:
    def fail(command, **kwargs):
        kwargs["stdout"].write("exact failure\n")
        return subprocess.CompletedProcess(command, 17)

    logger = CommandLogger(tmp_path, executor=fail)
    with pytest.raises(CommandFailed, match="episode_1000.*17"):
        logger.run("episode_1000", ["fake-eval", "--seed=1000"])

    assert (tmp_path / "logs" / "episode_1000.log").read_text() == "exact failure\n"
    assert "fake-eval --seed=1000" in (tmp_path / "commands.sh").read_text()
    assert (tmp_path / "exit-codes.tsv").read_text().splitlines() == [
        "label\texit_code",
        "episode_1000\t17",
    ]
