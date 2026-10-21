# Held-out synchronized baseline validation

[Browser report and rollout videos](index.html) · [Locked configurations](evidence/locked-baselines.json)

| Task | k | Earlier selection seeds | Held-out success | Wilson 95% | Mean return | Mean steps | Mean queries | Verdict |
|---|---|---|---|---|---|---|---|---|
| drawer-close-v3 | 10 | 10/10 | 30/30 (100.0%) | 88.6%–100.0% | 30.801 | 82.9 | 8.8 | confirmed |
| button-press-topdown-v3 | 50 | 10/10 | 30/30 (100.0%) | 88.6%–100.0% | 142.916 | 67.7 | 2.0 | confirmed |

## Decision and uncertainty

Lock drawer-close-v3 at k=10 as the primary synchronized baseline: it met the prespecified ≥28/30 held-out success criterion with every episode passing the execution, camera, and native-queue audits.

Button-press-topdown-v3 at k=50 is confirmed as a complementary synchronized baseline. This validates its existing k=50 setting; no held-out claim is made for button-press at k=10.

The earlier 1000–1009 trials were used for task/cadence selection and are displayed only as context. Held-out estimates use seeds 2000–2029 exclusively. Passing the practical ≥28/30 criterion supports the selected configuration on fresh seeds, but does not statistically prove a population success probability above 90%; the Wilson intervals show the remaining uncertainty.

Both fixed configurations were declared before evaluating the held-out seeds. All 60 scheduled first attempts were run, with no early stopping, replacement trials, outcome filtering, retraining, or temporal-delay injection.

60/60 episodes passed all runtime/input audits. All 323 audited model queries in those episodes used exactly one real image with no placeholders. Each generated chunk retained shape [1,50,4], and executed-action hashes matched its native first-k prefix. Execution/audit errors: 0.

## Protocol and evidence

Fresh seeds: **2000–2029**, checked against prior Meta-World protocols before launch; the preflight report is in `evidence/seed-preflight.json`. These seeds were not used to select tasks or execution cadence. Thirty episodes per fixed configuration were declared in advance. Both tasks are assessed independently; they do not share a pooled success estimate or a paired cross-task comparison.

Checkpoint: `lerobot/smolvla_metaworld@cd6778d2cfa724c1bf5fc637490548e54d81dc4c`. Drawer-close uses `n_action_steps=10`; button-press-topdown uses `n_action_steps=50`. Both retain `chunk_size=50`, `num_steps=10`, `empty_cameras=0`, no RTC, and the same preprocessing and action postprocessing.

One independent CUDA process per task and seed, batch size one, synchronous environments, horizon 500, and fixed external corner2 camera. The renderer supplies one 480×480 image, resized to a real [1,3,512,512] model tensor with a true image mask; live state [1,4] is normalized and padded to [1,32]. Every query occurs at steps 0,k,2k,… and the count is ceil(actual episode length/k). Initial image/state hashes are recorded without reset-hash filtering.

Acceptance: ≥28/30 successes **and all 30 episodes valid**. Policy failures retain their outcomes and denominators. Execution/audit errors are unresolved trials and make confirmation incomplete; no partial mean or complete success rate is substituted. No trial is retried or excluded. Checkpoint/input hashes and all previous result trees were verified before and after; source snapshots, exact commands, subprocess statuses, and environment captures are included.

Known warnings: stale checkpoint metadata declares 6D state although live/normalizer state is 4D; upstream assigns a default job name and emits a torch_dtype deprecation notice. Full per-episode runtime logs retain all notices.

## Timing

Inference time is CUDA-synchronized around chunk generation, excluding model loading and queue pops. Controller wall time spans the first action selection through the last environment step and includes preprocessing, simulation, and audit overhead. Runs have no real-time pacing.

| Task | Cold inference ms | Steady inference ms | Mean inference s/episode | Mean controller wall s |
|---|---|---|---|---|
| drawer-close-v3 | 664.6 | 202.8 | 2.239 | 2.989 |
| button-press-topdown-v3 | 655.5 | 198.9 | 0.854 | 1.444 |

## Failure observations and video inspection

There were no task failures or execution/audit errors in either held-out set. Therefore this experiment supplies no observed failure mode to diagnose. The complete per-seed outcomes are retained rather than pooled with the earlier task-selection episodes.

Representative video inspection sampled five frames from each task on seeds 2000 and 2015. Those samples show the intended drawer-closing and top-down button-pressing behavior from the fixed external camera. This is sampled visual inspection, not a claim that every rollout was watched continuously; all video frames are separately decoded and verified during publication.

Drawer-close at k=10 averages 8.77 model queries over 82.87 executed steps, versus 2.00 queries over 67.70 steps for button-press-topdown at k=50. The drawer-close configuration is preferred for the subsequent temporal-alignment study because its reliable fresh-seed baseline also provides repeated observation-conditioned replanning. No timing perturbation was implemented or evaluated here.

### drawer-close-v3 · k=10

Task failure seeds: none. Execution/audit error seeds: none.

| Seed | Outcome | Return | Steps | Queries | Query steps | Video / evidence |
|---|---|---|---|---|---|---|
| 2000 | Success | 10.861 | 84 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2000.mp4) |
| 2001 | Success | 67.204 | 79 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/drawer-close-v3-2001.mp4) |
| 2002 | Success | 43.430 | 83 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2002.mp4) |
| 2003 | Success | 61.296 | 78 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/drawer-close-v3-2003.mp4) |
| 2004 | Success | 11.776 | 82 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2004.mp4) |
| 2005 | Success | 37.096 | 80 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/drawer-close-v3-2005.mp4) |
| 2006 | Success | 12.711 | 87 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2006.mp4) |
| 2007 | Success | 11.583 | 82 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2007.mp4) |
| 2008 | Success | 44.932 | 87 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2008.mp4) |
| 2009 | Success | 11.269 | 82 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2009.mp4) |
| 2010 | Success | 17.001 | 87 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2010.mp4) |
| 2011 | Success | 19.699 | 85 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2011.mp4) |
| 2012 | Success | 16.332 | 86 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2012.mp4) |
| 2013 | Success | 49.665 | 81 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2013.mp4) |
| 2014 | Success | 10.912 | 88 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2014.mp4) |
| 2015 | Success | 62.764 | 81 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2015.mp4) |
| 2016 | Success | 11.447 | 84 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2016.mp4) |
| 2017 | Success | 11.168 | 80 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/drawer-close-v3-2017.mp4) |
| 2018 | Success | 75.588 | 80 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/drawer-close-v3-2018.mp4) |
| 2019 | Success | 64.255 | 81 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2019.mp4) |
| 2020 | Success | 12.324 | 83 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2020.mp4) |
| 2021 | Success | 12.686 | 85 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2021.mp4) |
| 2022 | Success | 57.918 | 84 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2022.mp4) |
| 2023 | Success | 11.193 | 84 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2023.mp4) |
| 2024 | Success | 27.782 | 80 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/drawer-close-v3-2024.mp4) |
| 2025 | Success | 46.344 | 83 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2025.mp4) |
| 2026 | Success | 11.618 | 85 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2026.mp4) |
| 2027 | Success | 10.918 | 85 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2027.mp4) |
| 2028 | Success | 66.754 | 76 | 8 | 0, 10, 20, 30, 40, 50, 60, 70 | [Watch](videos/drawer-close-v3-2028.mp4) |
| 2029 | Success | 15.509 | 84 | 9 | 0, 10, 20, 30, 40, 50, 60, 70, 80 | [Watch](videos/drawer-close-v3-2029.mp4) |

Contact sheets: [Seeds 2000–2009](contacts/drawer-close-v3-2000-2009.jpg) · [Seeds 2010–2019](contacts/drawer-close-v3-2010-2019.jpg) · [Seeds 2020–2029](contacts/drawer-close-v3-2020-2029.jpg)

### button-press-topdown-v3 · k=50

Task failure seeds: none. Execution/audit error seeds: none.

| Seed | Outcome | Return | Steps | Queries | Query steps | Video / evidence |
|---|---|---|---|---|---|---|
| 2000 | Success | 143.641 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2000.mp4) |
| 2001 | Success | 134.712 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2001.mp4) |
| 2002 | Success | 172.300 | 82 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2002.mp4) |
| 2003 | Success | 175.342 | 75 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2003.mp4) |
| 2004 | Success | 134.054 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2004.mp4) |
| 2005 | Success | 127.813 | 62 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2005.mp4) |
| 2006 | Success | 125.214 | 63 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2006.mp4) |
| 2007 | Success | 135.344 | 65 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2007.mp4) |
| 2008 | Success | 136.726 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2008.mp4) |
| 2009 | Success | 130.265 | 63 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2009.mp4) |
| 2010 | Success | 167.735 | 79 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2010.mp4) |
| 2011 | Success | 151.290 | 71 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2011.mp4) |
| 2012 | Success | 177.412 | 76 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2012.mp4) |
| 2013 | Success | 141.441 | 69 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2013.mp4) |
| 2014 | Success | 126.121 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2014.mp4) |
| 2015 | Success | 135.472 | 63 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2015.mp4) |
| 2016 | Success | 151.303 | 68 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2016.mp4) |
| 2017 | Success | 118.984 | 61 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2017.mp4) |
| 2018 | Success | 126.104 | 59 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2018.mp4) |
| 2019 | Success | 128.286 | 63 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2019.mp4) |
| 2020 | Success | 135.561 | 63 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2020.mp4) |
| 2021 | Success | 143.111 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2021.mp4) |
| 2022 | Success | 155.387 | 73 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2022.mp4) |
| 2023 | Success | 128.471 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2023.mp4) |
| 2024 | Success | 146.667 | 73 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2024.mp4) |
| 2025 | Success | 178.495 | 76 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2025.mp4) |
| 2026 | Success | 135.379 | 64 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2026.mp4) |
| 2027 | Success | 143.337 | 68 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2027.mp4) |
| 2028 | Success | 150.864 | 67 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2028.mp4) |
| 2029 | Success | 130.651 | 66 | 2 | 0, 50 | [Watch](videos/button-press-topdown-v3-2029.mp4) |

Contact sheets: [Seeds 2000–2009](contacts/button-press-topdown-v3-2000-2009.jpg) · [Seeds 2010–2019](contacts/button-press-topdown-v3-2010-2019.jpg) · [Seeds 2020–2029](contacts/button-press-topdown-v3-2020-2029.jpg)

## Videos and reproduction

Saved and verified 60 MP4 files; decoded all 4517 frames. The camera is fixed externally, not mounted on the robot. Files retain the evaluator’s 80 fps encoding; browser playback defaults to 0.25× for inspection. Upstream video omits the terminal post-step/autoreset frame, so success comes from the raw environment flag rather than the last saved image.

In an input-only reproduction workspace, run:

```bash
PYTHONPATH=src /home/dtc/miniconda3/envs/idl-vla-metaworld/bin/python scripts/validate_metaworld_heldout.py --run-id YOUR_RUN_ID
```

The parent driver intentionally rejects a seed set already present in that workspace’s Meta-World protocols. Recorded per-episode commands in `evidence/commands.jsonl` can replay a trial; a replay is not new held-out evidence.

Build the browser report in the existing reporting environment:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/metaworld-heldout-mpl /home/dtc/miniconda3/envs/idl-vla/bin/python scripts/publish_metaworld_heldout.py --run artifacts/metaworld/heldout-validation/YOUR_RUN_ID --output results/YOUR_REPORT
```

Raw run: `artifacts/metaworld/heldout-validation/20261004Theldout01`. Earlier reports and evidence remain unchanged.
