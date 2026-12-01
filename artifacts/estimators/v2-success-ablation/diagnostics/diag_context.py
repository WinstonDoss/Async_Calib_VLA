"""Diagnostic: does closing one task's environment break rendering for the next task in the same process?

Run from v2-success-ablation with PYTHONPATH=../../../src:../../../scripts:
    python diag_context.py
"""
import numpy as np

import experiment as ex


def frame_stats(task, seed=47100):
    ctl = ex.make_controller(task)
    start = ex.Start(ctl, seed)
    later = ctl.env.render().copy()
    row = ex.rollout(ctl, None, start, task, seed, 100, "oracle")
    return ctl, start.pixels, later, row


def main():
    ex.setup()
    ctl, first_reset, first_render, row = frame_stats("window-open-v3")
    print("fresh window-open: reset std", first_reset.std().round(2), "render std", first_render.std().round(2),
          "oracle@100", row["success"], row["steps"], flush=True)
    ctl.env.close()
    ctl, _, _, _ = frame_stats("button-press-wall-v3")
    print("button-press-wall ran", flush=True)
    ctl.env.close()
    ctl, second_reset, second_render, row = frame_stats("window-open-v3")
    print("window-open after a close: reset std", second_reset.std().round(2), "render std", second_render.std().round(2),
          "oracle@100", row["success"], row["steps"],
          "| reset pixels identical to fresh:", bool(np.array_equal(first_reset, second_reset)),
          "| render identical to fresh:", bool(np.array_equal(first_render, second_render)), flush=True)
    ctl.env.close()


if __name__ == "__main__":
    main()
