"""Command construction and orchestration for the audited MetaWorld baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .protocol import Condition, SCORING_SEEDS, episode_protocol


MAX_CANONICAL_ATTEMPTS = 5


class CommandFailed(RuntimeError):
    def __init__(self, label: str, returncode: int) -> None:
        self.label = label
        self.returncode = returncode
        super().__init__(f"{label} exited with status {returncode}")


class CommandLogger:
    """Run commands while preserving shell-replayable commands, output, and status."""

    def __init__(
        self,
        run_dir: Path,
        *,
        executor: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
    ) -> None:
        self.run_dir = run_dir
        self.logs_dir = run_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.commands_path = run_dir / "commands.sh"
        self.exit_codes_path = run_dir / "exit-codes.tsv"
        self.commands_path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n")
        self.exit_codes_path.write_text("label\texit_code\n")
        self.executor = executor

    def run(
        self,
        label: str,
        command: Sequence[str | os.PathLike[str]],
        *,
        env: Mapping[str, str] | None = None,
        check: bool = True,
    ) -> int:
        if not label or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in label):
            raise ValueError("command label must contain only letters, numbers, '_' or '-'")
        normalized = [str(part) for part in command]
        with self.commands_path.open("a") as commands_file:
            commands_file.write(shlex.join(normalized) + "\n")
        log_path = self.logs_dir / f"{label}.log"
        with log_path.open("w") as log_file:
            completed = self.executor(
                normalized,
                env=dict(env) if env is not None else None,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        returncode = int(completed.returncode)
        with self.exit_codes_path.open("a") as exit_codes_file:
            exit_codes_file.write(f"{label}\t{returncode}\n")
        if check and returncode != 0:
            raise CommandFailed(label, returncode)
        return returncode


@dataclass(frozen=True)
class ScoredRunSpec:
    condition: str
    seed: int
    root: Path

    @property
    def output_dir(self) -> Path:
        return self.root / "upstream"

    @property
    def audit_path(self) -> Path:
        return self.root / "audit.json"

    @property
    def error_path(self) -> Path:
        return self.root / "error.json"

    @property
    def protocol_path(self) -> Path:
        return self.root / "protocol.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"


def scored_run_specs(run_dir: Path) -> list[ScoredRunSpec]:
    return [
        ScoredRunSpec(
            condition=condition.value,
            seed=seed,
            root=run_dir / "episodes" / condition.value / str(seed),
        )
        for condition in (Condition.PADDED_2, Condition.NO_PADDING)
        for seed in SCORING_SEEDS
    ]


def build_eval_command(
    *,
    python: Path,
    eval_script: Path,
    checkpoint: Path,
    condition: Condition | str,
    seed: int,
    output_dir: Path,
) -> list[str]:
    normalized = Condition(condition)
    empty_cameras = 2 if normalized is Condition.PADDED_2 else 0
    return [
        str(python),
        str(eval_script),
        f"--policy.path={checkpoint}",
        "--env.type=metaworld",
        "--env.task=metaworld-push-v3",
        "--eval.batch_size=1",
        "--eval.n_episodes=1",
        "--eval.use_async_envs=false",
        "--policy.device=cuda",
        '--rename_map={"observation.image":"observation.images.camera1"}',
        f"--policy.empty_cameras={empty_cameras}",
        f"--seed={seed}",
        f"--output_dir={output_dir}",
    ]


def build_runtime_environment(
    project_root: Path,
    *,
    base: Mapping[str, str] | None = None,
    offline: bool,
) -> dict[str, str]:
    environment = dict(os.environ if base is None else base)
    environment.pop("HF_HUB_OFFLINE", None)
    environment.pop("TRANSFORMERS_OFFLINE", None)
    cache = project_root / ".cache"
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "HF_HOME": str(cache / "huggingface"),
            "MPLCONFIGDIR": str(cache / "matplotlib"),
            "MUJOCO_GL": "egl",
            "NUMBA_CACHE_DIR": str(cache / "numba"),
            "PYOPENGL_PLATFORM": "egl",
            "TOKENIZERS_PARALLELISM": "false",
            "TORCH_HOME": str(cache / "torch"),
            "WANDB_DISABLED": "true",
            "PYTHONPATH": str(project_root / "src")
            + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""),
        }
    )
    if offline:
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
    return environment


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(project_root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError as error:
        raise ValueError(f"evidence path is outside project root: {path}") from error


def canonical_initial_observation(diagnostic: Mapping[str, Any]) -> dict[str, str]:
    """Extract the exact image/state gate from an independent seeded reset."""
    image_hash = diagnostic.get("initial_image_sha256")
    state_hash = diagnostic.get("initial_state_sha256")
    if not isinstance(image_hash, str) or not image_hash:
        raise ValueError("canonical diagnostic has no initial image hash")
    if not isinstance(state_hash, str) or not state_hash:
        raise ValueError("canonical diagnostic has no initial state hash")
    return {"image_sha256": image_hash, "state_sha256": state_hash}


def _selection_reason(
    manifest: Mapping[str, Any], canonical: Mapping[str, str]
) -> str | None:
    initial = manifest.get("initial_observation")
    if initial == canonical:
        return "canonical_initial_observation"
    if initial is None and manifest.get("execution_succeeded") is False:
        return "execution_failed_before_reset"
    return None


def select_canonical_attempt(
    project_root: Path,
    attempts: Sequence[ScoredRunSpec],
    canonical_diagnostic: Mapping[str, Any],
    *,
    selected_manifest_path: Path,
    selected_audit_path: Path,
    selected_source_dir: Path | None = None,
) -> dict[str, Any]:
    """Select the first canonical attempt and preserve portable source evidence."""
    if not attempts:
        raise ValueError("at least one attempt is required")
    canonical = canonical_initial_observation(canonical_diagnostic)
    records: list[dict[str, Any]] = []
    selected: tuple[int, ScoredRunSpec, dict[str, Any], str] | None = None
    for number, spec in enumerate(attempts, start=1):
        manifest = json.loads(spec.manifest_path.read_text())
        reason = _selection_reason(manifest, canonical)
        is_selected = selected is None and reason is not None
        records.append(
            {
                "attempt": number,
                "condition": spec.condition,
                "seed": spec.seed,
                "manifest_path": _relative_path(project_root, spec.manifest_path),
                "audit_path": _relative_path(project_root, spec.audit_path),
                "initial_observation": manifest.get("initial_observation"),
                "execution_succeeded": manifest.get("execution_succeeded"),
                "success": manifest.get("success"),
                "return": manifest.get("return"),
                "selected": is_selected,
            }
        )
        if is_selected:
            selected = (number, spec, manifest, reason)

    if selected is None:
        identity = f"{attempts[0].condition}/{attempts[0].seed}"
        raise RuntimeError(f"no canonical attempt found for {identity}")

    number, spec, manifest, reason = selected
    source_manifest = spec.manifest_path
    source_audit = spec.audit_path
    source_result = (
        spec.output_dir / "eval_info.json"
        if manifest.get("execution_succeeded") is True
        else spec.error_path
    )
    if selected_source_dir is not None:
        selected_source_dir.mkdir(parents=True, exist_ok=True)
        for source in (source_manifest, source_audit, source_result):
            shutil.copy2(source, selected_source_dir / source.name)
        source_manifest = selected_source_dir / source_manifest.name
        source_audit = selected_source_dir / source_audit.name
        source_result = selected_source_dir / source_result.name
    result_kind = "eval_info" if manifest.get("execution_succeeded") is True else "error"
    source_evidence = {
        "manifest_path": _relative_path(project_root, source_manifest),
        "manifest_sha256": _sha256_file(source_manifest),
        "audit_path": _relative_path(project_root, source_audit),
        "audit_sha256": _sha256_file(source_audit),
        f"{result_kind}_path": _relative_path(project_root, source_result),
        f"{result_kind}_sha256": _sha256_file(source_result),
    }
    if selected_source_dir is not None:
        bundle_root = selected_source_dir.parents[2]
        source_evidence.update(
            {
                "manifest_bundle_path": str(source_manifest.relative_to(bundle_root)),
                "audit_bundle_path": str(source_audit.relative_to(bundle_root)),
                f"{result_kind}_bundle_path": str(
                    source_result.relative_to(bundle_root)
                ),
            }
        )
    video_evidence = None
    video_value = manifest.get("video_path")
    if isinstance(video_value, str) and video_value:
        video = Path(video_value)
        if not video.is_absolute():
            video = project_root / video
        if not video.is_file():
            raise ValueError(f"selected video is missing: {video}")
        portable_video = _relative_path(project_root, video)
        manifest["video_path"] = portable_video
        video_evidence = {
            "path": portable_video,
            "sha256": _sha256_file(video),
            "size_bytes": video.stat().st_size,
        }
    manifest["source_evidence"] = source_evidence
    manifest["video_evidence"] = video_evidence
    _write_json(selected_manifest_path, manifest)
    selected_audit_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(spec.audit_path, selected_audit_path)
    return {
        "condition": spec.condition,
        "seed": spec.seed,
        "canonical_initial_observation": canonical,
        "selected_attempt": number,
        "selection_reason": reason,
        "attempts": records,
    }


def _manifest_command(
    python: Path, spec: ScoredRunSpec, *, succeeded: bool
) -> list[str]:
    command = [
        str(python),
        "-m",
        "lerobot_metaworld_baseline.manifest",
        "--protocol",
        str(spec.protocol_path),
        "--audit",
        str(spec.audit_path),
    ]
    if succeeded:
        command.extend(["--eval-info", str(spec.output_dir / "eval_info.json")])
    else:
        command.extend(["--error", str(spec.error_path)])
    command.extend(["--output", str(spec.manifest_path)])
    return command


def orchestrate(project_root: Path, python: Path, run_id: str) -> Path:
    run_dir = project_root / "artifacts" / "metaworld" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("huggingface", "matplotlib", "numba", "torch"):
        (project_root / ".cache" / name).mkdir(parents=True, exist_ok=True)
    logger = CommandLogger(run_dir)
    online_env = build_runtime_environment(project_root, offline=False)
    inputs_path = run_dir / "inputs.json"
    lerobot_dir = project_root / ".external" / "lerobot"

    logger.run(
        "download_inputs",
        [
            python,
            project_root / "scripts" / "download_metaworld_inputs.py",
            "--project-root",
            project_root,
            "--lerobot-checkout",
            lerobot_dir,
            "--output",
            inputs_path,
        ],
        env=online_env,
    )

    offline_env = build_runtime_environment(project_root, offline=True)
    logger.run(
        "capture_environment",
        [
            project_root / "scripts" / "capture_metaworld_environment.sh",
            project_root,
            run_dir / "environment",
            python,
        ],
        env=offline_env,
    )
    logger.run(
        "source_provenance",
        [
            python,
            project_root / "scripts" / "capture_source_provenance.py",
            "--project-root",
            project_root,
            "--output",
            run_dir / "source-provenance.json",
            "--snapshot-dir",
            run_dir / "source-snapshot",
        ],
        env=offline_env,
    )
    logger.run(
        "unit_tests",
        [python, "-m", "pytest", "-q", "-m", "not live", project_root / "tests"],
        env=offline_env,
    )
    live_env = dict(offline_env) | {"IDL_VLA_RUN_METAWORLD_LIVE": "1"}
    logger.run(
        "live_environment_test",
        [python, "-m", "pytest", "-q", project_root / "tests" / "test_live_metaworld.py"],
        env=live_env,
    )
    logger.run(
        "environment_diagnostic",
        [
            python,
            project_root / "scripts" / "diagnose_metaworld.py",
            "--mode",
            "env",
            "--seed",
            "1000",
            "--output",
            run_dir / "environment-diagnostic.json",
        ],
        env=offline_env,
    )
    canonical_dir = run_dir / "canonical-resets"
    canonical_dir.mkdir()
    shutil.copy2(
        run_dir / "environment-diagnostic.json", canonical_dir / "1000.json"
    )
    for seed in SCORING_SEEDS[1:]:
        logger.run(
            f"canonical_reset_{seed}",
            [
                python,
                project_root / "scripts" / "diagnose_metaworld.py",
                "--mode",
                "env",
                "--seed",
                str(seed),
                "--output",
                canonical_dir / f"{seed}.json",
            ],
            env=offline_env,
        )

    inputs = json.loads(inputs_path.read_text())
    checkpoint = Path(inputs["checkpoint"]["path"])
    logger.run(
        "model_diagnostic",
        [
            python,
            project_root / "scripts" / "diagnose_metaworld.py",
            "--mode",
            "model",
            "--seed",
            "1000",
            "--checkpoint",
            checkpoint,
            "--empty-cameras",
            "2",
            "--output",
            run_dir / "model-diagnostic.json",
        ],
        env=offline_env,
    )

    eval_script = project_root / "scripts" / "audited_metaworld_eval.py"
    smoke_root = run_dir / "official-smoke"
    smoke_env = dict(offline_env) | {
        "IDL_VLA_METAWORLD_CONDITION": "padded_2",
        "IDL_VLA_METAWORLD_SEED": "1000",
        "IDL_VLA_METAWORLD_AUDIT_PATH": str(smoke_root / "audit.json"),
        "IDL_VLA_METAWORLD_ERROR_PATH": str(smoke_root / "error.json"),
    }
    logger.run(
        "official_smoke",
        build_eval_command(
            python=python,
            eval_script=eval_script,
            checkpoint=checkpoint,
            condition="padded_2",
            seed=1000,
            output_dir=smoke_root / "upstream",
        ),
        env=smoke_env,
    )

    failed_specs: list[dict[str, Any]] = []
    selection_records: list[dict[str, Any]] = []
    specs = scored_run_specs(run_dir)
    for initial_spec in specs:
        canonical_diagnostic = json.loads(
            (canonical_dir / f"{initial_spec.seed}.json").read_text()
        )
        canonical = canonical_initial_observation(canonical_diagnostic)
        attempts: list[ScoredRunSpec] = []
        statuses: list[int] = []
        for attempt_number in range(1, MAX_CANONICAL_ATTEMPTS + 1):
            spec = (
                initial_spec
                if attempt_number == 1
                else ScoredRunSpec(
                    condition=initial_spec.condition,
                    seed=initial_spec.seed,
                    root=(
                        run_dir
                        / "retries"
                        / str(initial_spec.seed)
                        / f"attempt{attempt_number}"
                        / initial_spec.condition
                    ),
                )
            )
            spec.root.mkdir(parents=True, exist_ok=False)
            _write_json(
                spec.protocol_path,
                episode_protocol(spec.condition, spec.seed).to_dict(),
            )
            episode_env = dict(offline_env) | {
                "IDL_VLA_METAWORLD_CONDITION": spec.condition,
                "IDL_VLA_METAWORLD_SEED": str(spec.seed),
                "IDL_VLA_METAWORLD_AUDIT_PATH": str(spec.audit_path),
                "IDL_VLA_METAWORLD_ERROR_PATH": str(spec.error_path),
            }
            suffix = "" if attempt_number == 1 else f"_attempt{attempt_number}"
            status = logger.run(
                f"eval_{spec.condition}_{spec.seed}{suffix}",
                build_eval_command(
                    python=python,
                    eval_script=eval_script,
                    checkpoint=checkpoint,
                    condition=spec.condition,
                    seed=spec.seed,
                    output_dir=spec.output_dir,
                ),
                env=episode_env,
                check=False,
            )
            logger.run(
                f"manifest_{spec.condition}_{spec.seed}{suffix}",
                _manifest_command(python, spec, succeeded=status == 0),
                env=offline_env,
            )
            attempts.append(spec)
            statuses.append(status)
            attempt_manifest = json.loads(spec.manifest_path.read_text())
            if _selection_reason(attempt_manifest, canonical) is not None:
                break

        selected_manifest_path = (
            run_dir
            / "selected-manifests"
            / initial_spec.condition
            / f"{initial_spec.seed}.json"
        )
        selected_audit_path = (
            run_dir
            / "selected-audits"
            / initial_spec.condition
            / f"{initial_spec.seed}.json"
        )
        selection = select_canonical_attempt(
            project_root,
            attempts,
            canonical_diagnostic,
            selected_manifest_path=selected_manifest_path,
            selected_audit_path=selected_audit_path,
            selected_source_dir=(
                run_dir
                / "selected-sources"
                / initial_spec.condition
                / str(initial_spec.seed)
            ),
        )
        for attempt, status in zip(selection["attempts"], statuses, strict=True):
            attempt["exit_code"] = status
        selection_records.append(selection)
        selected_manifest = json.loads(selected_manifest_path.read_text())
        if selected_manifest.get("execution_succeeded") is not True:
            selected_number = int(selection["selected_attempt"])
            failed_specs.append(
                {
                    "condition": initial_spec.condition,
                    "seed": initial_spec.seed,
                    "exit_code": statuses[selected_number - 1],
                }
            )

    selection_path = run_dir / "selection.json"
    _write_json(
        selection_path,
        {
            "schema_version": 1,
            "criterion": (
                "first attempt matching a separately recorded seeded-reset image and "
                "state hash; a failure before reset is preserved immediately"
            ),
            "maximum_attempts_per_condition_seed": MAX_CANONICAL_ATTEMPTS,
            "outcomes_used_for_selection": False,
            "records": selection_records,
        },
    )

    padded_manifests = [
        run_dir / "selected-manifests" / "padded_2" / f"{seed}.json"
        for seed in SCORING_SEEDS
    ]
    unpadded_manifests = [
        run_dir / "selected-manifests" / "no_padding" / f"{seed}.json"
        for seed in SCORING_SEEDS
    ]
    comparison_json = run_dir / "comparison-selected.json"
    comparison_markdown = run_dir / "comparison-selected.md"
    logger.run(
        "comparison",
        [
            python,
            "-m",
            "lerobot_metaworld_baseline.compare",
            "--padded",
            *padded_manifests,
            "--no-padding",
            *unpadded_manifests,
            "--output-json",
            comparison_json,
            "--output-markdown",
            comparison_markdown,
        ],
        env=offline_env,
    )

    postrun_hashes = run_dir / "postrun-input-hashes.json"
    logger.run(
        "verify_input_hashes",
        [
            python,
            project_root / "scripts" / "download_metaworld_inputs.py",
            "--verify-existing",
            inputs_path,
            "--output",
            postrun_hashes,
        ],
        env=offline_env,
    )
    evidence_audit_path = run_dir / "evidence-audit.json"
    logger.run(
        "evidence_audit",
        [
            python,
            "-m",
            "lerobot_metaworld_baseline.evidence",
            "--project-root",
            project_root,
            "--run-dir",
            run_dir,
            "--output",
            evidence_audit_path,
        ],
        env=offline_env,
    )

    compact = run_dir / "compact"
    compact.mkdir()
    for source in (
        inputs_path,
        run_dir / "source-provenance.json",
        run_dir / "environment-diagnostic.json",
        run_dir / "model-diagnostic.json",
        selection_path,
        comparison_json,
        comparison_markdown,
        postrun_hashes,
        evidence_audit_path,
        logger.commands_path,
        logger.exit_codes_path,
    ):
        shutil.copy2(source, compact / source.name)
    for evidence_dir in (
        "canonical-resets",
        "environment",
        "selected-manifests",
        "selected-audits",
        "selected-sources",
    ):
        shutil.copytree(run_dir / evidence_dir, compact / evidence_dir)
    smoke_compact = compact / "official-smoke"
    smoke_compact.mkdir()
    shutil.copy2(smoke_root / "audit.json", smoke_compact / "audit.json")
    (smoke_compact / "upstream").mkdir()
    shutil.copy2(
        smoke_root / "upstream" / "eval_info.json",
        smoke_compact / "upstream" / "eval_info.json",
    )
    status_value = {
        "complete": not failed_specs,
        "failed_episodes": failed_specs,
        "raw_run_dir": str(run_dir),
    }
    _write_json(run_dir / "run-status.json", status_value)
    _write_json(compact / "run-status.json", status_value)
    latest = project_root / "artifacts" / "metaworld" / "latest-run.txt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(str(run_dir) + "\n")
    if failed_specs:
        raise RuntimeError(
            f"{len(failed_specs)} scored episodes failed; comparison metrics are unavailable"
        )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument(
        "--run-id",
        default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    args = parser.parse_args()
    run_dir = orchestrate(args.project_root.resolve(), args.python.resolve(), args.run_id)
    print(f"METAWORLD_BASELINE_COMPLETE={run_dir}")


if __name__ == "__main__":
    main()
