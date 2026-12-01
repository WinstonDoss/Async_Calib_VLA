"""Diagnostic: are in-episode renders identical for window-open run fresh and run after another task?

Run from v2-success-ablation with PYTHONPATH=../../../src:../../../scripts:
    python diag_render.py window-open-v3            (fresh)
    python diag_render.py push-v3 window-open-v3    (after push)
"""
import hashlib
import sys

import numpy as np

import experiment as ex


def main():
    keep = ex.setup() if __import__("os").environ.get("KEEP_EST") else ex.setup() and None
    tag = "after" if len(sys.argv) > 2 else "fresh"
    for task in sys.argv[1:]:
        ctl = ex.make_controller(task)
        seen = []
        render = ctl.env.render

        def recording():
            pixels = render()
            seen.append((hashlib.sha256(pixels.tobytes()).hexdigest()[:8], round(float(pixels.std()), 1)))
            if len(seen) <= 3:
                from PIL import Image
                Image.fromarray(pixels).save(f"render-{tag}-{task}-{len(seen)}.png")
            return pixels

        if not __import__("os").environ.get("NO_WRAP"):
            ctl.env.render = recording
        start = ex.Start(ctl, 47100)
        row = ex.rollout(ctl, None, start, task, 47100, 100, "oracle")
        for _ in range(int(__import__("os").environ.get("REPEAT_FIRST", "0")) if task == sys.argv[1] and len(sys.argv) > 2 else 0):
            ex.rollout(ctl, None, start, task, 47100, 100, "oracle")
        env = ctl.env._env
        print(task, row["success"], row["steps"], "renders", len(seen), "first", seen[:4], "at 30", seen[30:32],
              "| hand", np.round(env.data.mocap_pos.ravel(), 3), flush=True)
        ctl.env.close()


if __name__ == "__main__":
    main()
