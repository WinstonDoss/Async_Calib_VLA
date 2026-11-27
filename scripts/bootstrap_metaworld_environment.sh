#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
env_name=idl-vla-metaworld
lerobot_dir="$project_root/.external/lerobot"
lerobot_commit=5aa74557f84c54d4b458f8b9643c5aa2982acfed
export UV_CACHE_DIR="$project_root/.cache/uv"

# Ask Conda for the prefix so custom envs_dirs and non-default installs work.
find_env_prefix() {
    conda run -n "$env_name" printenv CONDA_PREFIX
}
if ! env_prefix=$(find_env_prefix 2>/dev/null); then
    conda env create -n "$env_name" --file "$project_root/environment.metaworld.yml"
    env_prefix=$(find_env_prefix)
fi

actual_python=$("$env_prefix/bin/python" -c 'import platform; print(platform.python_version())')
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
    UV_PROJECT_ENVIRONMENT="$env_prefix" "$env_prefix/bin/uv" sync --frozen \
        --no-dev --extra evaluation --extra metaworld --extra smolvla \
        --extra test --python "$env_prefix/bin/python"
)
"$env_prefix/bin/uv" pip install --python "$env_prefix/bin/python" --no-deps -e "$project_root"
"$env_prefix/bin/python" -m pip check
