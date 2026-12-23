"""Row 3.1: a short SmolVLA fine-tuning job to prove that training works on a cloud GPU (same code as scripts/colab/heed_smolvla_test.ipynb).

On Colab, after `pip install "lerobot[smolvla]==0.4.4" av` and unzipping the data (see the notebook):
    python scripts/train_smolvla_test.py --root /content/data/ur5e_pick_v1_v3 --steps 300 --batch 16 --out /content/heed_smolvla_test

It loads lerobot/smolvla_base, trains the unfrozen parameters (the action expert and projections; the VLM is frozen by default) with AdamW,
prints the loss every 10 steps, saves the checkpoint, processors, train_log.json and loss.png into --out, and reloads the checkpoint to
check that it predicts a chunk with 7 action values.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

# v3 packs many episodes into one video; the episode offsets are float32, so at ~6700 s into a file a timestamp is off by up to 0.0005 s: allow a third of a frame (1/30 s apart)
TOLERANCE_S = 0.01
RENAME = {"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="a LeRobot v3.0 dataset folder, e.g. ur5e_pick_v1_v3")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="/content/heed_smolvla_test")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "(no GPU: this will be very slow)")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.config.device = dev
    policy.to(dev).train()
    try:   # our state and action have 7 values, the base model 6: tell the config so that inference returns all 7 (row 3.5)
        from lerobot.configs.types import FeatureType, PolicyFeature
        policy.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(7,))
        policy.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
        print("features set to 7:", policy.config.action_feature, policy.config.robot_state_feature)
    except Exception as e:
        print("could not override the feature shapes:", e)

    root = Path(a.root)
    dts = resolve_delta_timestamps(policy.config, LeRobotDataset("local/heed", root=root, video_backend="pyav", tolerance_s=0.01).meta)
    ds = LeRobotDataset("local/heed", root=root, video_backend="pyav", tolerance_s=0.01, delta_timestamps=dts)
    pre, post = make_pre_post_processors(policy.config, "lerobot/smolvla_base", dataset_stats=ds.meta.stats,
                                         preprocessor_overrides={"device_processor": {"device": dev}, "rename_observations_processor": {"rename_map": RENAME}})
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True)
    params = [p for p in policy.parameters() if p.requires_grad]
    print(len(ds), "frames;", round(sum(p.numel() for p in params) / 1e6, 1), "M trainable parameters", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-10, betas=(0.9, 0.95))
    losses, step, t0 = [], 0, time.time()
    while step < a.steps:
        for batch in dl:
            loss, _ = policy.forward(pre(batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            opt.zero_grad()
            losses.append(float(loss.detach()))
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"step {step:4d}  loss {losses[-1]:.4f}  mean of last 10: {sum(losses[-10:]) / len(losses[-10:]):.4f}  {time.time() - t0:.0f} s", flush=True)
            if step >= a.steps:
                break
    print("mean loss, first 10 steps:", round(sum(losses[:10]) / min(10, len(losses)), 4), "| last 10 steps:", round(sum(losses[-10:]) / min(10, len(losses)), 4))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out)
    pre.save_pretrained(out)
    post.save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps({"steps": a.steps, "batch": a.batch, "lr": a.lr, "dataset": str(root), "losses": losses, "seconds": time.time() - t0}))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 3.5)); plt.plot(losses, lw=0.8); plt.xlabel("step"); plt.ylabel("loss"); plt.tight_layout(); plt.savefig(out / "loss.png", dpi=130)
    except Exception as e:
        print("no plot:", e)
    print("saved to", out)

    p2 = SmolVLAPolicy.from_pretrained(out)
    p2.config.device = dev
    p2.to(dev).eval()
    with torch.no_grad():
        chunk = p2.predict_action_chunk(pre(next(iter(dl))))
    print("reloaded checkpoint predicts an action chunk of shape", tuple(chunk.shape), "(batch, steps, action values)")


if __name__ == "__main__":
    main()
