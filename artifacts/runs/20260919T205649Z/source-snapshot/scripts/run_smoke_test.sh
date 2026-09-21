#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=/home/dtc/miniconda3/envs/idl-vla/bin/python
eval_script="$project_root/scripts/audited_lerobot_eval.py"
run_id=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}
run_dir="$project_root/artifacts/runs/$run_id"
if [[ -e "$run_dir" ]]; then
    echo "Refusing to reuse existing run directory: $run_dir" >&2
    exit 2
fi
mkdir -p "$run_dir/logs" "$run_dir/environment"

export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$project_root/.cache/huggingface"
export LIBERO_CONFIG_PATH="$project_root/.cache/libero/config"
export MPLCONFIGDIR="$project_root/.cache/matplotlib"
export MUJOCO_GL=egl
export NUMBA_CACHE_DIR="$project_root/.cache/numba"
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME="$project_root/.cache/torch"
export WANDB_DISABLED=true
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TORCH_HOME" "$LIBERO_CONFIG_PATH"

commands_file="$run_dir/commands.sh"
exit_codes_file="$run_dir/exit-codes.tsv"
: > "$commands_file"
printf 'label\texit_code\n' > "$exit_codes_file"

run_logged() {
    local label=$1
    shift
    {
        printf '%q ' "$@"
        printf '\n'
    } >> "$commands_file"
    set +e
    "$@" 2>&1 | tee "$run_dir/logs/$label.log"
    local status=${PIPESTATUS[0]}
    set -e
    printf '%s\t%s\n' "$label" "$status" >> "$exit_codes_file"
    return "$status"
}

echo "RUN_DIR=$run_dir"
run_logged download_inputs "$python_bin" "$project_root/scripts/download_inputs.py" \
    --project-root "$project_root" --output "$run_dir/inputs.json"
run_logged write_libero_config "$python_bin" "$project_root/scripts/write_libero_config.py" \
    --project-root "$project_root" --inputs "$run_dir/inputs.json" --config-dir "$LIBERO_CONFIG_PATH"

# The downloader has verified and populated all project-local snapshots. From
# this point forward, forbid accidental network fallback or moving Hub refs.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_logged capture_environment "$project_root/scripts/capture_environment.sh" \
    "$project_root" "$run_dir/environment"
run_logged source_provenance "$python_bin" "$project_root/scripts/capture_source_provenance.py" \
    --project-root "$project_root" --output "$run_dir/source-provenance.json" \
    --snapshot-dir "$run_dir/source-snapshot"
run_logged unit_tests "$python_bin" -m pytest -v -m "not live" "$project_root/tests"
run_logged live_egl_test env RUN_LIVE_LIBERO=1 "$python_bin" -m pytest -v \
    "$project_root/tests/test_live_libero.py"
run_logged tensor_diagnostic "$python_bin" "$project_root/scripts/diagnose_live.py" \
    --inputs "$run_dir/inputs.json" --output "$run_dir/tensor-diagnostic.json"

checkpoint_path=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"]["path"])' "$run_dir/inputs.json")

common_eval_args=(
    --policy.path="$checkpoint_path"
    --env.type=libero_fixed_lag
    --env.task=libero_spatial
    --env.task_ids=[0]
    --env.fps=20
    --env.episode_length=280
    --env.obs_type=pixels_agent_pos
    --env.init_states=true
    --env.hard_reset=true
    --env.observation_height=360
    --env.observation_width=360
    --env.control_mode=relative
    --eval.batch_size=1
    --eval.n_episodes=20
    --eval.use_async_envs=false
    --rename_map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
    --policy.device=cuda
    --policy.use_amp=false
    --seed=1000
)

clean_dir="$run_dir/clean"
clean_audit="$run_dir/clean-reset-audit.jsonl"
clean_resolved_config="$run_dir/clean-resolved-config.json"
run_logged clean_eval env IDL_VLA_EPISODE_AUDIT_PATH="$clean_audit" \
    IDL_VLA_RESOLVED_CONFIG_PATH="$clean_resolved_config" \
    "$python_bin" "$eval_script" "${common_eval_args[@]}" \
    --env.visual_lag_steps=0 --output_dir="$clean_dir"
run_logged clean_manifest "$python_bin" "$project_root/scripts/extract_manifest.py" \
    --eval-info "$clean_dir/eval_info.json" --reset-audit "$clean_audit" \
    --resolved-config "$clean_resolved_config" --inputs "$run_dir/inputs.json" \
    --condition clean --visual-lag-steps 0 \
    --output "$run_dir/clean-manifest.json"

clean_successes=$("$python_bin" -c 'import json,sys; print(sum(json.load(open(sys.argv[1]))["successes"]))' "$run_dir/clean-manifest.json")
if (( clean_successes < 10 )); then
    printf '{"clean_successes": %s, "required": 10, "clean_gate_met": false, "lagged_run_started": false}\n' "$clean_successes" > "$run_dir/gate-status.json"
    echo "Clean gate failed ($clean_successes/20); delayed evaluation was not started." | tee "$run_dir/gate-failure.txt"
    exit 20
fi
printf '{"clean_successes": %s, "required": 10, "clean_gate_met": true, "lagged_run_started": true}\n' "$clean_successes" > "$run_dir/gate-status.json"

lagged_dir="$run_dir/lagged"
lagged_audit="$run_dir/lagged-reset-audit.jsonl"
lagged_resolved_config="$run_dir/lagged-resolved-config.json"
run_logged lagged_eval env IDL_VLA_EPISODE_AUDIT_PATH="$lagged_audit" \
    IDL_VLA_RESOLVED_CONFIG_PATH="$lagged_resolved_config" \
    "$python_bin" "$eval_script" "${common_eval_args[@]}" \
    --env.visual_lag_steps=10 --output_dir="$lagged_dir"
run_logged lagged_manifest "$python_bin" "$project_root/scripts/extract_manifest.py" \
    --eval-info "$lagged_dir/eval_info.json" --reset-audit "$lagged_audit" \
    --resolved-config "$lagged_resolved_config" --inputs "$run_dir/inputs.json" \
    --condition lagged --visual-lag-steps 10 \
    --output "$run_dir/lagged-manifest.json"
run_logged compare "$python_bin" -m lerobot_env_fixed_lag.compare \
    --clean "$run_dir/clean-manifest.json" --lagged "$run_dir/lagged-manifest.json" \
    --output-json "$run_dir/comparison.json" --output-markdown "$run_dir/comparison.md"

echo "$run_dir" > "$project_root/artifacts/latest-run.txt"
echo "SMOKE_TEST_COMPLETE=$run_dir"
