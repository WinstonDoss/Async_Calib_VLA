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


@parser.wrap()
def audited_eval_main(cfg: EvalPipelineConfig) -> None:
    output = os.environ.get("IDL_VLA_RESOLVED_CONFIG_PATH")
    if not output:
        raise RuntimeError("IDL_VLA_RESOLVED_CONFIG_PATH is required")
    output_path = Path(output)
    if not output_path.parent.is_dir():
        raise RuntimeError(f"resolved-config parent directory does not exist: {output_path.parent}")
    output_path.write_text(json.dumps(asdict(cfg), indent=2, default=_json_default) + "\n")
    eval_main.__wrapped__(cfg)


def main() -> None:
    init_logging()
    register_third_party_plugins()
    audited_eval_main()


if __name__ == "__main__":
    main()
