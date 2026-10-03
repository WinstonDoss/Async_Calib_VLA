#!/usr/bin/env python3
"""Run the unmodified LeRobot evaluator with process-local audit hooks."""

from __future__ import annotations

import json
import os
from pathlib import Path

from lerobot_metaworld_baseline.runtime_hooks import (
    AuditRecorder,
    capture_error,
    install_runtime_hooks,
)


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set")
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    condition = _required_environment("IDL_VLA_METAWORLD_CONDITION")
    seed = int(_required_environment("IDL_VLA_METAWORLD_SEED"))
    audit_path = Path(_required_environment("IDL_VLA_METAWORLD_AUDIT_PATH"))
    error_path = Path(
        os.environ.get(
            "IDL_VLA_METAWORLD_ERROR_PATH", str(audit_path.with_name("error.json"))
        )
    )
    recorder = AuditRecorder(condition, seed)
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        recorder.record_runtime(
            cuda_available=cuda_available,
            cuda_device_name=torch.cuda.get_device_name(0) if cuda_available else None,
        )
        if not cuda_available:
            raise RuntimeError("CUDA is required for scored MetaWorld evaluation")

        from lerobot.envs.metaworld import MetaworldEnv
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.scripts.lerobot_eval import eval_main

        def synchronize() -> None:
            torch.cuda.synchronize()

        with install_runtime_hooks(
            MetaworldEnv, SmolVLAPolicy, recorder, synchronize=synchronize
        ):
            eval_main()
    except BaseException as exc:
        recorder.record_error(exc)
        _write_json(error_path, capture_error(exc))
        raise
    finally:
        recorder.write(audit_path)


if __name__ == "__main__":
    main()
