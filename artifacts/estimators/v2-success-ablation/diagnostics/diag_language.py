"""Diagnostic: what instruction does the second controller in a process actually feed SmolVLA?

Run from v2-success-ablation with PYTHONPATH=../../../src:../../../scripts:
    python diag_language.py
"""
import numpy as np

import experiment as ex


def tokens(ctl):
    from lerobot.envs import preprocess_observation
    image = np.zeros((480, 480, 3), np.uint8)
    obs = preprocess_observation({"pixels": image[None], "agent_pos": np.zeros((1, 4), np.float32)})
    obs["task"] = [ctl.env.task_description]
    batch = ctl.pre(obs)
    keys = [k for k in batch if "token" in k or "language" in k]
    ids = batch[keys[0]][0]
    tok = getattr(ctl.policy.model.vlm_with_expert, "processor", None)
    tok = getattr(tok, "tokenizer", tok)
    text = tok.decode(ids[ids != tok.pad_token_id]) if tok is not None else ids.tolist()
    return ctl.env.task_description, keys, text


def main():
    ex.setup()
    for task in ("push-v3", "window-open-v3"):
        ctl = ex.make_controller(task)
        print(task, "| env:", *tokens(ctl), flush=True)
        ctl.env.close()


if __name__ == "__main__":
    main()
