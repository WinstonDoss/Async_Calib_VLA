# Reproduction commands

Run from the repository root. The bootstrap creates the isolated `idl-vla-metaworld` environment, checks out the immutable LeRobot commit, syncs its frozen lock with the evaluation/MetaWorld/SmolVLA/test extras, and installs this project without changing the existing LIBERO environment.

```bash
scripts/bootstrap_metaworld_environment.sh
scripts/run_metaworld_baseline.sh --run-id "$(date -u +%Y%m%dT%H%M%SZ)-singlecam"
```

The orchestrator downloads each remote input by immutable revision, then switches to `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. It executes the official one-episode smoke run followed by one independent process for each condition/seed. Every literal subprocess command from the primary run is preserved in [initial-commands.sh](initial-commands.sh); its statuses are in [initial-exit-codes.tsv](initial-exit-codes.tsv).

The primary run's strict comparison intentionally exited nonzero because seeds 1000, 1004, and 1009 did not initially have identical rendered observations. The accepted retry rule and every selected/rejected outcome are in [retry-selection.json](retry-selection.json). A retry used this exact command shape, changing only `condition`, `empty_cameras`, `seed`, and the attempt output path:

```bash
project_root=$PWD
python_bin=/home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python
checkpoint="$project_root/.cache/huggingface/hub/models--lerobot--smolvla_metaworld/snapshots/cd6778d2cfa724c1bf5fc637490548e54d81dc4c"
run_dir="$project_root/artifacts/metaworld/runs/20261003Tsinglecam03"
condition=no_padding
empty_cameras=0
seed=1004
attempt_dir="$run_dir/retries/$seed/attempt1/$condition"

env CUDA_VISIBLE_DEVICES=0 \
  HF_HOME="$project_root/.cache/huggingface" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  MPLCONFIGDIR="$project_root/.cache/matplotlib" \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  NUMBA_CACHE_DIR="$project_root/.cache/numba" \
  TOKENIZERS_PARALLELISM=false TORCH_HOME="$project_root/.cache/torch" \
  WANDB_DISABLED=true PYTHONPATH="$project_root/src" \
  IDL_VLA_METAWORLD_CONDITION="$condition" \
  IDL_VLA_METAWORLD_SEED="$seed" \
  IDL_VLA_METAWORLD_AUDIT_PATH="$attempt_dir/audit.json" \
  IDL_VLA_METAWORLD_ERROR_PATH="$attempt_dir/error.json" \
  "$python_bin" scripts/audited_metaworld_eval.py \
    --policy.path="$checkpoint" \
    --env.type=metaworld \
    --env.task=metaworld-push-v3 \
    --eval.batch_size=1 \
    --eval.n_episodes=1 \
    --eval.use_async_envs=false \
    --policy.device=cuda \
    '--rename_map={"observation.image":"observation.images.camera1"}' \
    --policy.empty_cameras="$empty_cameras" \
    --seed="$seed" \
    --output_dir="$attempt_dir/upstream"

PYTHONPATH=src "$python_bin" -m lerobot_metaworld_baseline.manifest \
  --protocol "$run_dir/episodes/$condition/$seed/protocol.json" \
  --audit "$attempt_dir/audit.json" \
  --eval-info "$attempt_dir/upstream/eval_info.json" \
  --output "$attempt_dir/manifest.json"
```

After selecting only exact-hash pairs, the comparison and independent audit were run with:

```bash
PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python \
  -m lerobot_metaworld_baseline.compare \
  --padded artifacts/metaworld/runs/20261003Tsinglecam03/selected-manifests/padded_2/*.json \
  --no-padding artifacts/metaworld/runs/20261003Tsinglecam03/selected-manifests/no_padding/*.json \
  --output-json artifacts/metaworld/runs/20261003Tsinglecam03/comparison-selected.json \
  --output-markdown artifacts/metaworld/runs/20261003Tsinglecam03/comparison-selected.md

PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python \
  scripts/download_metaworld_inputs.py \
  --verify-existing artifacts/metaworld/runs/20261003Tsinglecam03/inputs.json \
  --output artifacts/metaworld/runs/20261003Tsinglecam03/postrun-input-hashes.json

PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python \
  -m lerobot_metaworld_baseline.evidence \
  --project-root "$PWD" \
  --run-dir artifacts/metaworld/runs/20261003Tsinglecam03 \
  --output artifacts/metaworld/runs/20261003Tsinglecam03/evidence-audit.json
```

The wildcard commands above are for readable reproduction. The committed selected manifest filenames are zero-ambiguity (`condition-seed.json`), and the aggregate rejects anything other than exactly seeds 1000–1009 with matching initial hashes.
