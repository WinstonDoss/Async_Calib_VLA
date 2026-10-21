# Reproduction commands

Run from the repository root. The bootstrap creates the isolated `idl-vla-metaworld` environment, checks out the immutable LeRobot commit, syncs its frozen dependency lock, and installs this project without changing the existing LIBERO environment.

```bash
scripts/bootstrap_metaworld_environment.sh
scripts/run_metaworld_baseline.sh --run-id "$(date -u +%Y%m%dT%H%M%SZ)-singlecam"
```

That single runner command performs the complete workflow:

1. downloads or verifies every remote input at its immutable revision;
2. switches the scored workflow to `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`;
3. captures package, GPU, LeRobot-source, and project-source provenance;
4. runs non-live tests, the live EGL environment test, model/language diagnostics, and the official one-episode padded smoke test;
5. records an independent canonical reset for each seed;
6. runs one isolated upstream evaluation per condition and seed, retrying at most five times until the initial image/state hashes match the pre-recorded reset;
7. preserves every attempt and selects without using success or return;
8. builds strict manifests, compares the selected 10+10 episodes, verifies immutable input hashes, and runs the independent evidence audit.

The scored command shape is the pinned upstream interface:

```bash
/home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python scripts/audited_metaworld_eval.py \
  --policy.path=.cache/huggingface/hub/models--lerobot--smolvla_metaworld/snapshots/cd6778d2cfa724c1bf5fc637490548e54d81dc4c \
  --env.type=metaworld \
  --env.task=metaworld-push-v3 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --eval.use_async_envs=false \
  --policy.device=cuda \
  '--rename_map={"observation.image":"observation.images.camera1"}' \
  --policy.empty_cameras=2 \
  --seed=1000 \
  --output_dir=artifacts/metaworld/runs/RUN_ID/episodes/padded_2/1000/upstream
```

For `no_padding`, only `--policy.empty_cameras=0`, the condition audit environment variable, and the condition-specific output path differ. Seeds span 1000–1009. [commands.sh](commands.sh) contains every literal subprocess from the completed run, including its two automatic hash retries; [exit-codes.tsv](exit-codes.tsv) records that every command exited zero.

To rerun the independent audit against the local raw run:

```bash
PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python \
  -m lerobot_metaworld_baseline.evidence \
  --project-root "$PWD" \
  --run-dir artifacts/metaworld/runs/20261003Tsinglecam04 \
  --output artifacts/metaworld/runs/20261003Tsinglecam04/evidence-audit-rerun.json
```

Videos and full logs are deliberately excluded from Git. Compact selected audits, raw upstream results, manifests, hashes, commands, and environment records are committed here. Each selected manifest includes the local video path, byte size, and SHA-256 digest.
