"""Command construction and orchestration for the audited MetaWorld baseline."""

from __future__ import annotations

import argparse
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
    for spec in scored_run_specs(run_dir):
        spec.root.mkdir(parents=True, exist_ok=False)
        _write_json(spec.protocol_path, episode_protocol(spec.condition, spec.seed).to_dict())
        episode_env = dict(offline_env) | {
            "IDL_VLA_METAWORLD_CONDITION": spec.condition,
            "IDL_VLA_METAWORLD_SEED": str(spec.seed),
            "IDL_VLA_METAWORLD_AUDIT_PATH": str(spec.audit_path),
            "IDL_VLA_METAWORLD_ERROR_PATH": str(spec.error_path),
        }
        label = f"eval_{spec.condition}_{spec.seed}"
        status = logger.run(
            label,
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
            f"manifest_{spec.condition}_{spec.seed}",
            _manifest_command(python, spec, succeeded=status == 0),
            env=offline_env,
        )
        if status != 0:
            failed_specs.append(
                {"condition": spec.condition, "seed": spec.seed, "exit_code": status}
            )

    specs = scored_run_specs(run_dir)
    padded_manifests = [
        spec.manifest_path for spec in specs if spec.condition == "padded_2"
    ]
    unpadded_manifests = [
        spec.manifest_path for spec in specs if spec.condition == "no_padding"
    ]
    comparison_json = run_dir / "comparison.json"
    comparison_markdown = run_dir / "comparison.md"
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

    compact = run_dir / "compact"
    compact.mkdir()
    for source in (
        inputs_path,
        run_dir / "source-provenance.json",
        run_dir / "environment-diagnostic.json",
        run_dir / "model-diagnostic.json",
        comparison_json,
        comparison_markdown,
        postrun_hashes,
        logger.commands_path,
        logger.exit_codes_path,
    ):
        shutil.copy2(source, compact / source.name)
    manifests_dir = compact / "manifests"
    manifests_dir.mkdir()
    for spec in specs:
        shutil.copy2(
            spec.manifest_path,
            manifests_dir / f"{spec.condition}-{spec.seed}.json",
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
