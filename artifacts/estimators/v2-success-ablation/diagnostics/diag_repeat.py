"""Diagnostic: replay one episode and show the arm state where a frame repeated.

Run from v2-success-ablation with PYTHONPATH=../../../src:../../../scripts:
    python diag_repeat.py window-open-v3 47106 150 bidir-m0
"""
import sys

import numpy as np

import experiment as ex


def main():
    task, seed, base, arm = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    spec, estimators = ex.setup()
    ctl = ex.make_controller(task)
    group = "heldout" if task in ex.HELDOUT else "seen"
    chunk = ctl.chunk
    log = []

    def logged(frame, state, shift):
        log.append((ex.array_hash(frame)[:8], np.round(ctl.env._env.data.mocap_pos.ravel(), 4)))
        return chunk(frame, state, shift)

    ctl.chunk = logged
    try:
        start = ex.Start(ctl, seed)
        row = ex.rollout(ctl, estimators.get((arm, group)), start, task, seed, base, arm)
        stored = ex.read(ex.BASE / "episodes" / f"{task}-{seed}-{base}-{arm}.json")
        print("replay matches stored:", row["chunks_sha256"] == stored["chunks_sha256"], "repeats", row["repeated_frames"])
        for i in range(1, len(log)):
            if log[i][0] == log[i - 1][0]:
                q = row["queries"]
                print("repeat at decisions", i - 1, i, "t", q[i - 1][0], q[i][0], "src", q[i - 1][0] - q[i - 1][1], q[i][0] - q[i][1])
                for j in range(max(0, i - 2), min(len(log), i + 2)):
                    print("  decision", j, "frame", log[j][0], "hand", log[j][1])
    finally:
        ctl.env.close()


if __name__ == "__main__":
    main()
