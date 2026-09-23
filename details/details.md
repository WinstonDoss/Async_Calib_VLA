### IDL details

- Adopt the IDL project: “Learning to Synchronize: Self-Calibrating VLA Policies Under Unknown Temporal Misalignment.”
- The graded IDL result is sensor synchronization; full asynchronous camera/inference/action correction is a stretch goal only.
- Use SmolVLA with LIBERO: first smoke-test the released `lerobot/smolvla_libero` checkpoint on one clean task, then fine-tune one clean-data 450M policy for the selected suite and freeze it. SmolVLA accepts camera views, robot sensorimotor
state, and language; current LeRobot provides the native LIBERO integration. Use a pinned commit of current LeRobot main, not the archived `lerobot-libero` fork. SmolVLA documentation
(https://github.com/huggingface/lerobot/blob/main/docs/source/smolvla.mdx), current LeRobot LIBERO integration (https://github.com/huggingface/lerobot/blob/main/docs/source/libero.mdx)
- Create a simulator wrapper around `LiberoEnv` at the raw-observation boundary, before LeRobot's native LIBERO and SmolVLA processors. It must preserve the standard observation keys while hiding a latent, time-varying visual–proprioceptive offset from the policy. Preserve recent image, proprioception, and
action buffers; expose the true offset only as training supervision for the estimator.
- Record the pinned LeRobot commit, LIBERO and MuJoCo versions, PyTorch/CUDA versions, LIBERO dataset revision, rendering backend, and GPU-driver version. Use hard resets for all reported benchmark results.
- Train an explicit posterior estimator over the offset plus uncertainty. Use its belief to retrieve the camera-time-matched proprioceptive state before
invoking the frozen VLA.
- Be precise in the claim: this synchronizes camera and proprioception; it cannot turn an old image into a new one. In temporally unobservable conditions,
uncertainty must rise and the result must be reported rather than hidden.
- Compare against: perfectly synchronized oracle, naïve stale-camera/current-proprioception policy, true-offset alignment oracle, fixed-offset
calibration, and history without an explicit delay belief.
- Evaluate fixed offsets, step changes, jitter, and longer unseen offsets. Report task success, offset-estimation error, uncertainty calibration, and
failure cases.
- Only after the core result is complete, add a small action/latent correction module for end-to-end stale-camera control. It is optional and must not
jeopardize the report.
- “Fallback: publish the controlled unknown-offset benchmark and estimator analysis without corrective policy training.” That is still a valid, strong course project.


Publication potential is real only if the estimator generalizes to unknown delay patterns and its uncertainty identifies failures better than existing
known-delay methods. Recent VLA latency work is close, so the proposal must position that distinction carefully. VLASH (https://arxiv.org/abs/2512.01031),
TIC-VLA (https://arxiv.org/abs/2602.02459), DreamActVLA (https://dream-act-vla.github.io/), CloudEdgeVLA (https://arxiv.org/abs/2608.00569)
