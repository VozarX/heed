"""Does the policy reproduce the demos it was trained on? (row 3.3 diagnosis, no simulator needed)

    python scripts/open_loop_check.py --ckpt /workspace/runs/pick_norm_test/ckpt_final --root /workspace/data/ur5e_pick_v1_v3 --n 128

Takes N recorded frames (the first frame of N episodes spread over the set, and N random frames), gives the policy exactly what it saw in training
(images, state, task string), and compares the 50-step action chunk it predicts with the recorded one. Prints the error per joint in radians for
the first step and for the whole chunk, next to two baselines: "stay at the current state" and "predict the dataset mean".
Reading it: error far below the baselines (first step < ~0.02 rad) = the policy has learned the demos, so a failure in the simulator comes from the closed loop or the
evaluation setup. Error close to the baselines = it has not learned them (train longer, more data, or the inputs are wrong).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

TOLERANCE_S = 0.01


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    policy = SmolVLAPolicy.from_pretrained(a.ckpt)
    policy.config.device = dev
    policy.to(dev).eval()
    pre, post = make_pre_post_processors(policy.config, a.ckpt, preprocessor_overrides={"device_processor": {"device": dev}})
    meta = LeRobotDataset("local/heed", root=a.root, video_backend="pyav", tolerance_s=TOLERANCE_S).meta
    ds = LeRobotDataset("local/heed", root=a.root, video_backend="pyav", tolerance_s=TOLERANCE_S, delta_timestamps=resolve_delta_timestamps(policy.config, meta))
    rng = np.random.default_rng(a.seed)
    starts = ds.meta.episodes["dataset_from_index"]
    first = [int(starts[i]) for i in np.linspace(0, len(starts) - 1, a.n).astype(int)]
    rand = [int(i) for i in rng.integers(0, len(ds), a.n)]
    mean_a = torch.as_tensor(np.asarray(ds.meta.stats["action"]["mean"]), dtype=torch.float32)

    for name, idx in (("first frame of an episode", first), ("random frames", rand)):
        e1, ec, e_stay, e_mean, n_ok = [], [], [], [], 0
        for i in idx:
            item = ds[i]
            gt = item["action"].float()                                  # (50, 7), recorded (raw units)
            valid = ~item["action_is_pad"] if "action_is_pad" in item else torch.ones(len(gt), dtype=torch.bool)
            batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in item.items() if k.startswith("observation.") or k == "task"}
            with torch.inference_mode():
                pred = post(policy.predict_action_chunk(pre(batch)))[0].float().cpu()
            m = int(valid.sum())
            err = (pred[:m, :7] - gt[:m]).abs()
            e1.append(err[0].numpy()); ec.append(err.mean(0).numpy())
            e_stay.append((item["observation.state"].float() - gt[:m]).abs().mean(0).numpy())
            e_mean.append((mean_a - gt[:m]).abs().mean(0).numpy())
            n_ok += 1
        f = lambda xs: np.round(np.mean(xs, axis=0), 3)
        print(f"\n== {name} ({n_ok} samples), mean absolute error per joint in rad (gripper in its own units: 0.02 open .. 0.78 closed)")
        print("  policy, first step  :", f(e1), " mean over joints", round(float(np.mean(e1)), 3))
        print("  policy, whole chunk :", f(ec), " mean over joints", round(float(np.mean(ec)), 3))
        print("  stay at the state   :", f(e_stay), " mean over joints", round(float(np.mean(e_stay)), 3))
        print("  dataset mean        :", f(e_mean), " mean over joints", round(float(np.mean(e_mean)), 3))


if __name__ == "__main__":
    main()
