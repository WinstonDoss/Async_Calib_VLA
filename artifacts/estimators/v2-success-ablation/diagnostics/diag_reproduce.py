"""Diagnostic: does the harness reproduce recorded v2 collection episodes (no correction, baseline 0)?

Run from v2-success-ablation with PYTHONPATH=../../../src:../../../scripts:
    python diag_reproduce.py window-open-v3 100
"""
import io
import sys

import numpy as np
import requests

import experiment as ex

REPO = "https://huggingface.co/datasets/pmishra3/async-calib-vla-delay/resolve/21c0fb475bcb5938b0b0400373022d6fbf027315"


def recorded(task, pos, baseline):
    r = requests.get(f"{REPO}/test/{task}/pos{pos:02d}_k16_b{baseline}.npz", timeout=120)
    r.raise_for_status()
    return np.load(io.BytesIO(r.content))


def main():
    task, baseline = sys.argv[1], int(sys.argv[2])
    ex.setup()
    from lerobot_metaworld_delay.estimator_data import resize
    ctl = ex.make_controller(task)
    try:
        for pos in (16, 17, 18, 19):
            seed = 20000 + pos
            data = recorded(task, pos, baseline)
            if pos == 16:
                print("recorded keys", {k: data[k].shape for k in data.files})
            start = ex.Start(ctl, seed)
            mine = resize(start.pixels)
            image_key = next(k for k in data.files if data[k].ndim == 4)
            theirs = data[image_key][0]
            np.save(f"diag-{task}-{pos}-mine.npy", mine)
            np.save(f"diag-{task}-{pos}-recorded.npy", theirs)
            state_key = next(k for k in ("state", "agent_pos", "states", "proprio") if k in data.files)
            row = ex.rollout(ctl, None, start, task, seed, baseline, "none")
            print(f"pos {pos}: recorded success {bool(data['success'])} steps {len(data[state_key])} | "
                  f"harness success {row['success']} steps {row['steps']} | "
                  f"start pos recorded {np.round(data[state_key][0], 4)} mine {np.round(start.agent_pos, 4)} | "
                  f"first-frame mean abs pixel diff {np.abs(mine.astype(int) - theirs.astype(int)).mean():.2f}", flush=True)
        for seed in (47100, 47101, 47102, 47103):
            start = ex.Start(ctl, seed)
            out = {}
            for base in (0, 100):
                for arm in ("none", "oracle"):
                    r = ex.rollout(ctl, None, start, task, seed, base, arm)
                    out[f"{arm}@{base}"] = (r["success"], r["steps"])
            print("new seed", seed, out, flush=True)
    finally:
        ctl.env.close()


if __name__ == "__main__":
    main()
