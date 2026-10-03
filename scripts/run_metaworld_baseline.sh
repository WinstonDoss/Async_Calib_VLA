#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${METAWORLD_PYTHON:-/home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python}

if [[ ! -x "$python_bin" ]]; then
    echo "Missing isolated MetaWorld Python: $python_bin" >&2
    echo "Run scripts/bootstrap_metaworld_environment.sh first." >&2
    exit 2
fi

export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -m lerobot_metaworld_baseline.runner \
    --project-root "$project_root" --python "$python_bin" "$@"
