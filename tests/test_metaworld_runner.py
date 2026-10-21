from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from lerobot_metaworld_baseline.runner import (
    CommandFailed,
    CommandLogger,
    ScoredRunSpec,
    build_eval_command,
    build_runtime_environment,
    canonical_initial_observation,
    select_canonical_attempt,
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


def _write_attempt(
    project_root: Path,
    root: Path,
    *,
    image_hash: str | None,
    state_hash: str | None = "state-1000",
    succeeded: bool = True,
) -> None:
    root.mkdir(parents=True)
    video = root / "upstream" / "episode.mp4"
    video.parent.mkdir()
    video.write_bytes(b"video evidence")
    manifest = {
        "condition": "padded_2",
        "seed": 1000,
        "execution_succeeded": succeeded,
        "metrics_available": succeeded,
        "initial_observation": (
            {"image_sha256": image_hash, "state_sha256": state_hash}
            if image_hash is not None
            else None
        ),
        "video_path": str(video) if succeeded else None,
    }
    (root / "manifest.json").write_text(__import__("json").dumps(manifest))
    (root / "audit.json").write_text('{"raw": "audit"}\n')
    if succeeded:
        (root / "upstream" / "eval_info.json").write_text('{"raw": "result"}\n')
    else:
        (root / "error.json").write_text('{"raw": "error"}\n')


def test_canonical_attempt_selection_copies_hashed_portable_evidence(
    tmp_path: Path,
) -> None:
    canonical = {
        "initial_image_sha256": "canonical-image",
        "initial_state_sha256": "state-1000",
    }
    mismatch = ScoredRunSpec("padded_2", 1000, tmp_path / "attempt1")
    match = ScoredRunSpec("padded_2", 1000, tmp_path / "attempt2")
    _write_attempt(tmp_path, mismatch.root, image_hash="wrong-image")
    _write_attempt(tmp_path, match.root, image_hash="canonical-image")

    record = select_canonical_attempt(
        tmp_path,
        [mismatch, match],
        canonical,
        selected_manifest_path=tmp_path / "selected-manifests/padded_2/1000.json",
        selected_audit_path=tmp_path / "selected-audits/padded_2/1000.json",
    )

    selected = __import__("json").loads(
        (tmp_path / "selected-manifests/padded_2/1000.json").read_text()
    )
    assert canonical_initial_observation(canonical) == {
        "image_sha256": "canonical-image",
        "state_sha256": "state-1000",
    }
    assert [attempt["selected"] for attempt in record["attempts"]] == [False, True]
    assert record["selected_attempt"] == 2
    assert selected["video_path"] == "attempt2/upstream/episode.mp4"
    assert selected["video_evidence"]["size_bytes"] == len(b"video evidence")
    assert len(selected["video_evidence"]["sha256"]) == 64
    assert selected["source_evidence"]["manifest_path"] == "attempt2/manifest.json"
    assert selected["source_evidence"]["audit_path"] == "attempt2/audit.json"
    assert len(selected["source_evidence"]["manifest_sha256"]) == 64
    assert len(selected["source_evidence"]["audit_sha256"]) == 64
    assert (tmp_path / "selected-audits/padded_2/1000.json").read_text() == (
        match.audit_path.read_text()
    )


def test_canonical_attempt_selection_rejects_all_mismatches(tmp_path: Path) -> None:
    attempts = [
        ScoredRunSpec("padded_2", 1000, tmp_path / f"attempt{number}")
        for number in (1, 2)
    ]
    for number, spec in enumerate(attempts, start=1):
        _write_attempt(tmp_path, spec.root, image_hash=f"wrong-{number}")

    with pytest.raises(RuntimeError, match="no canonical attempt.*padded_2/1000"):
        select_canonical_attempt(
            tmp_path,
            attempts,
            {
                "initial_image_sha256": "canonical",
                "initial_state_sha256": "state-1000",
            },
            selected_manifest_path=tmp_path / "selected/manifest.json",
            selected_audit_path=tmp_path / "selected/audit.json",
        )


def test_pre_reset_failure_is_selected_without_hash_retry(tmp_path: Path) -> None:
    failed = ScoredRunSpec("padded_2", 1000, tmp_path / "attempt1")
    _write_attempt(tmp_path, failed.root, image_hash=None, succeeded=False)

    record = select_canonical_attempt(
        tmp_path,
        [failed],
        {
            "initial_image_sha256": "canonical",
            "initial_state_sha256": "state-1000",
        },
        selected_manifest_path=tmp_path / "selected/manifest.json",
        selected_audit_path=tmp_path / "selected/audit.json",
    )

    assert record["selection_reason"] == "execution_failed_before_reset"
    assert record["selected_attempt"] == 1
