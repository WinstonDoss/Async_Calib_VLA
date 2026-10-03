#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_prefix=/home/dtc/miniconda3/envs/idl-vla-metaworld
lerobot_dir="$project_root/.external/lerobot"
lerobot_commit=5aa74557f84c54d4b458f8b9643c5aa2982acfed
lock_export="$project_root/.cache/lerobot-metaworld-requirements.txt"
export UV_CACHE_DIR="$project_root/.cache/uv"

if [[ ! -x "$env_prefix/bin/python" ]]; then
    conda env create --file "$project_root/environment.metaworld.yml"
fi

actual_python=$($env_prefix/bin/python -c 'import platform; print(platform.python_version())')
if [[ "$actual_python" != 3.12.13 ]]; then
    echo "idl-vla-metaworld has Python $actual_python; expected 3.12.13" >&2
    exit 2
fi

"$env_prefix/bin/python" -m pip install uv==0.11.26
if [[ ! -d "$lerobot_dir/.git" ]]; then
    mkdir -p "$project_root/.external"
    git clone https://github.com/huggingface/lerobot.git "$lerobot_dir"
fi
if [[ -n $(git -C "$lerobot_dir" status --short) ]]; then
    echo "Refusing to alter dirty LeRobot checkout: $lerobot_dir" >&2
    exit 3
fi
git -C "$lerobot_dir" fetch origin "$lerobot_commit"
git -C "$lerobot_dir" checkout --detach "$lerobot_commit"
if [[ $(git -C "$lerobot_dir" rev-parse HEAD) != "$lerobot_commit" ]]; then
    echo "LeRobot checkout did not resolve to $lerobot_commit" >&2
    exit 4
fi

mkdir -p "$project_root/.cache"
(
    cd "$lerobot_dir"
    "$env_prefix/bin/uv" export --frozen --no-dev --extra evaluation \
        --extra metaworld --extra smolvla --extra test --no-emit-project \
        --emit-index-url --format requirements.txt --output-file "$lock_export"
)
"$env_prefix/bin/uv" pip sync --python "$env_prefix/bin/python" "$lock_export"
"$env_prefix/bin/uv" pip install --python "$env_prefix/bin/python" --no-deps -e "$lerobot_dir"
"$env_prefix/bin/uv" pip install --python "$env_prefix/bin/python" --no-deps -e "$project_root"
"$env_prefix/bin/python" -m pip check
