#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 PROJECT_ROOT OUTPUT_DIR" >&2
    exit 2
fi

project_root=$1
output_dir=$2
python_bin=/home/dtc/miniconda3/envs/idl-vla/bin/python
mkdir -p "$output_dir"

conda list -n idl-vla > "$output_dir/conda-list.txt"
conda list -n idl-vla --explicit > "$output_dir/conda-explicit.txt"
"$python_bin" -m pip freeze > "$output_dir/pip-freeze.txt"
nvidia-smi -q > "$output_dir/nvidia-smi-q.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader > "$output_dir/gpu-summary.txt"
uname -a > "$output_dir/uname.txt"
git -C "$project_root/.external/lerobot" rev-parse HEAD > "$output_dir/lerobot-commit.txt"
git -C "$project_root/.external/lerobot" status --short > "$output_dir/lerobot-status.txt"
"$python_bin" -c 'import json,sys,torch; print(json.dumps({"python": sys.version, "torch": torch.__version__, "torch_cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "compute_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None}, indent=2))' > "$output_dir/runtime.json"
env | sort | sed -n '/^CUDA_VISIBLE_DEVICES=/p;/^HF_HOME=/p;/^HF_HUB_OFFLINE=/p;/^LIBERO_CONFIG_PATH=/p;/^MPLCONFIGDIR=/p;/^MUJOCO_GL=/p;/^NUMBA_CACHE_DIR=/p;/^PYOPENGL_PLATFORM=/p;/^TOKENIZERS_PARALLELISM=/p;/^TORCH_HOME=/p;/^TRANSFORMERS_OFFLINE=/p' > "$output_dir/environment.txt"
