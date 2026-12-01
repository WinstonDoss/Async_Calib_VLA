# Estimating the age of a late camera image

When a camera frame arrives late, a frozen SmolVLA policy in Meta-World plans from that older picture and then plays the plan from the beginning. The estimator reads the late image and the arm's recent state, picks the age of the image, and the policy enters its action sequence at that age.

## Current result

On held-out starts of 34 tasks, the estimate saved 103 of the 112 episodes that failed with no correction and succeeded when the delay was known (92%). At a 200 ms baseline, the share is 40 of 43 (93%). This is not the overall success rate of the robot. The test age error is 3.444 steps, about 43 ms.

The writeup, with the baseline clips, is the [report](results/age_estimator/report.md). The checkpoint is [checkpoints/age-estimator/1731.pt](checkpoints/age-estimator/1731.pt). Training used the [10,200-episode dataset](docs/delay-dataset.md).

From the repository root, with `idl-vla-metaworld` active:

```bash
export PYTHONPATH="$PWD/src"
python scripts/eval_delay_control.py --grid \
  --checkpoint checkpoints/age-estimator/1731.pt \
  --control-out artifacts/delay_control/age-estimator \
  --cadence 16
```

## Earlier experiments

When a camera frame arrives late, the robot may already have moved. This branch tests whether a frozen SmolVLA policy can use a single delayed image by estimating its age from the robot's state and action history. A controller pairs the image with the estimated capture-time state, skips ahead by the estimated delay in SmolVLA's action sequence, and executes the next 16 actions. At 80 Hz, those actions cover 200 ms of simulated time.

Two estimators learn from synchronized `button-press-topdown-v3` rollouts. The position baseline predicts the gripper's 3D position from the image and looks for the closest recorded position. The learned matcher scores 35 possible image ages (0–34 steps) using the image, state history, and previously executed actions. Both use a frozen ResNet-18 image encoder. The [camera path guide](docs/camera-path.md) shows how a received frame becomes the matcher's picture vector, module by module. As an alternative to ResNet-18, the matcher can also use SmolVLA's own frozen SigLIP vision encoder (`--encoder siglip-mw`); see the [SigLIP camera path guide](docs/camera-path-siglip.md) or its [web version](https://claude.ai/artifact/CQfeucQ1QLkZD2tM7BrPS3). It is not trained or evaluated yet.

## What the experiments found

- **Button-press pilot.** At both 200 and 400 ms of delay, each estimator completed 5/5 trials. SmolVLA with no correction completed 1/5 at each delay. [Pilot report](results/delay_estimators_pilot/report.md)
- **Transfer to faucet opening.** With the button-press estimators frozen, the matcher opened the faucet on 22/30 seeds at 200 ms and 23/30 at 400 ms. The position baseline opened it on 15/30 and 19/30, respectively. [Transfer report](results/faucet_transfer/report.md)
- **Switching delay.** Each of 30 fresh faucet seeds ran once in each switch direction (200 → 400 ms and 400 → 200 ms). A fixed 200 ms correction selected on separate validation seeds succeeded on 51/60 trials, the matcher on 47/60, and an oracle given the actual frame age on 54/60. The paired 95% bootstrap interval for matcher minus fixed was −20 to +5 percentage points. [Switch experiment](results/faucet_switch/report.md)

For a closer look at one decision, open the [interactive faucet walkthrough](results/faucet_switch/index.html) locally. It shows the frame the controllers received and the commands they chose after the delay switched.

## Reproduce the earlier experiments

The commands below replay the faucet experiments from their original branch. The age-estimator checkpoint above is already on this branch.

Use Linux with Git, Conda, an NVIDIA GPU with CUDA and EGL support, and internet access for the initial downloads.

```bash
git clone --branch winston-2026-11-21-delay-estimation https://github.com/WinstonDoss/Async_Calib_VLA.git
cd Async_Calib_VLA
scripts/bootstrap_metaworld_environment.sh
```

From the repository root, activate the environment by name and download the pinned model inputs. The download command creates the cache directory used by the estimators and faucet evaluators.

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate idl-vla-metaworld
export PYTHONPATH="$PWD/src"
runtime_root="$PWD/.worktrees/metaworld-single-camera"
python scripts/download_metaworld_inputs.py \
  --project-root "$runtime_root" \
  --lerobot-checkout "$PWD/.external/lerobot" \
  --output "$runtime_root/artifacts/inputs.json"
```

The estimators also load the ImageNet ResNet-18 weights from `~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`. The following command downloads those weights into the expected location.

```bash
TORCH_HOME="$HOME/.cache/torch" python -c 'from torchvision.models import ResNet18_Weights; ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)'
```

- **Replay the faucet experiments** with the [trained estimator heads](checkpoints/delay-estimators/) and [dataset manifest](results/delay_estimators_pilot/dataset.json). The [replay commands](docs/delay-estimators.md#replaying-the-faucet-experiments) cover checkpoint placement, transfer evaluation, fixed-offset selection, and the oracle cross-check.
- **Train the estimators** with the [collection and training guide](docs/delay-estimators.md). It runs `collect`, `train`, `evaluate`, and `pilot` in order. To check one episode before collecting the full dataset, run `python scripts/delay_estimators.py collect --limit 1`.

## Earlier baselines

The [single-camera Meta-World baseline](results/single_camera_metaworld/report.md) documents the policy input used in these experiments. The original [LIBERO fixed-lag smoke test](results/projectstartresult.md) records the earlier clean versus 10-step-delay comparison.
