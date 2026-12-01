"""Diagnostic: does running a learned estimator change later oracle rollouts in the same process?

Run from v2-success-ablation with PYTHONPATH=../../../src:../../../scripts:
    python diag_estimator.py
"""
import experiment as ex


def main():
    spec, estimators = ex.setup()
    task, seed = "window-open-v3", 47100
    ctl = ex.make_controller(task)
    try:
        start = ex.Start(ctl, seed)
        runs = [("oracle", None), ("bidir-m6", estimators["bidir-m6", "heldout"]), ("oracle", None)]
        for arm, est in runs:
            r = ex.rollout(ctl, est, start, task, seed, 100, arm)
            print(arm, r["success"], r["steps"], r["chunks_sha256"][:12], "shifts", [q[2] for q in r["queries"][:6]],
                  "ages", [q[1] for q in r["queries"][:6]], flush=True)
    finally:
        ctl.env.close()


if __name__ == "__main__":
    main()
