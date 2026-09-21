#!/usr/bin/env python3
"""Run pinned LeRobot evaluation after recording its fully resolved config."""

from dataclasses import asdict
from enum import Enum
import json
import os
from pathlib import Path
from typing import Any

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.scripts.lerobot_eval import eval_main
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"cannot serialize resolved config value {value!r}")


def _qualified_class_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


@parser.wrap()
def audited_eval_main(cfg: EvalPipelineConfig) -> None:
    output = os.environ.get("IDL_VLA_RESOLVED_CONFIG_PATH")
    if not output:
        raise RuntimeError("IDL_VLA_RESOLVED_CONFIG_PATH is required")
    output_path = Path(output)
    if not output_path.parent.is_dir():
        raise RuntimeError(f"resolved-config parent directory does not exist: {output_path.parent}")
    resolved_config = asdict(cfg)
    resolved_config["runtime_types"] = {
        "env_type": cfg.env.type,
        "env_class": _qualified_class_name(cfg.env),
        "policy_type": cfg.policy.type,
        "policy_class": _qualified_class_name(cfg.policy),
    }
    output_path.write_text(json.dumps(resolved_config, indent=2, default=_json_default) + "\n")
    eval_main.__wrapped__(cfg)


def main() -> None:
    init_logging()
    register_third_party_plugins()
    audited_eval_main()


if __name__ == "__main__":
    main()
