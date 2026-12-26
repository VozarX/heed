"""Row 3.3: fine-tune SmolVLA on a HEED UR5e dataset (v3.0 format), built for Colab: it saves to Drive and resumes after a disconnect.

On Colab (after `pip install "lerobot[smolvla]==0.4.4" av`, unzipping the data and mounting Drive):
    python scripts/train_smolvla.py --root /content/data/ur5e_pick_v1_v3 --out /content/drive/MyDrive/heed/runs/pick_v1 --steps 20000 --batch 64
Run the same line again after a disconnect: it picks up from <out>/state.pt.

Only the dataset's train split is trained on. The val split (info.json "splits") gives a validation loss every --val-every steps, on the same
frames and the same random draws each time, so the numbers can be compared with each other (no state noise there).

Writes into --out:
  state.pt          trainable weights + optimizer + step + losses, overwritten every --save-every steps (resume point)
  ckpt_<step>/      a full policy (loadable with SmolVLAPolicy.from_pretrained) every --export-every steps and at the end (for the sim evaluation)
  train_log.json    losses and settings
Learning rate: linear warm-up (--warmup) then cosine decay to --lr-end. Precision: bf16 autocast where the GPU supports it (A100, L4), else fp32 (T4).
Stops cleanly after --max-minutes (default none) so that a session limit does not cut a save in half.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

TOLERANCE_S = 0.01   # v3 episode offsets are float32: a timestamp is off by up to 0.0005 s deep into a video file (frames are 1/30 s apart)
RENAME = {"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2",
          "observation.images.target": "observation.images.camera3"}     # the tinted snapshot (smartarm/marking.py), only in marked datasets


def lr_at(step: int, base: float, end: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return end + 0.5 * (base - end) * (1 + math.cos(math.pi * t))


def add_state_noise(state: torch.Tensor, std: float) -> torch.Tensor:
    """Gaussian noise (rad) on the arm joints of the observed state; the gripper (last value) and the action targets stay as recorded.
    The policy then cannot rely on the state to know where it should go, and learns to steer back from a slightly wrong pose."""
    if std <= 0:
        return state
    noisy = state.clone()
    noisy[..., :-1] += torch.randn_like(noisy[..., :-1]) * std
    return noisy


def reuse_video_readers() -> None:
    """lerobot opens the video file again for every sample. Opening a 200k-frame file reads its whole index (~40 ms per camera), which starved the GPU:
    keep one reader per file and process instead. lerobot seeks before it reads, so a reused reader returns the same frames."""
    import torchvision
    make, cache = torchvision.io.VideoReader, {}

    class Kept:
        def __init__(self, path, stream="video"):
            self.reader = make(path, stream)
            self.container = self            # lerobot calls reader.container.close() after every read

        def close(self):
            pass

        def seek(self, *args, **kwargs):
            self.reader.seek(*args, **kwargs)

        def __iter__(self):
            return iter(self.reader)

    def cached(path, stream="video"):
        key = (os.getpid(), str(path), stream)   # per process: a reader must not be shared with a forked loader worker
        if key not in cache:
            cache[key] = Kept(path, stream)
        return cache[key]

    torchvision.io.VideoReader = cached


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True, help="a folder on Drive so that it survives a disconnect")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=2.5e-6)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--export-every", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop cleanly after this long (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--state-noise", type=float, default=0.0, help="std in rad of noise added to the observed arm joints in training (0 = off; try 0.05)")
    ap.add_argument("--val-every", type=int, default=1000, help="validation loss on the val split every this many steps (0 = off)")
    ap.add_argument("--val-batches", type=int, default=10)
    a = ap.parse_args()

    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    reuse_video_readers()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "none"
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    print("device:", dev, gpu, "| precision:", "bf16 autocast" if bf16 else "fp32", flush=True)

    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.config.device = dev
    policy.to(dev).train()
    from lerobot.configs.types import FeatureType, PolicyFeature
    policy.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(7,))
    policy.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    print("features set to 7:", policy.config.action_feature, policy.config.robot_state_feature)

    root = Path(a.root)
    dts = resolve_delta_timestamps(policy.config, LeRobotDataset("local/heed", root=root, video_backend="pyav", tolerance_s=TOLERANCE_S).meta)
    ds = LeRobotDataset("local/heed", root=root, video_backend="pyav", tolerance_s=TOLERANCE_S, delta_timestamps=dts)
    # Loading the processors from "lerobot/smolvla_base" IGNORES dataset_stats: they keep the base model's SO-100 statistics (degrees), which do not
    # contain our keys, so state and action went in unnormalized (checkpoint pick_v1, Dec 23). The stats must be passed as overrides, as lerobot_train does.
    # A joint that never moves (UR5e wrist_2) has std 0: floor the std so that a tiny deviation at run time does not blow up to 1e5.
    import numpy as np
    stats = {k: {kk: (np.asarray(vv) if hasattr(vv, "__len__") else vv) for kk, vv in v.items()} for k, v in ds.meta.stats.items()}
    for k in ("observation.state", "action"):
        stats[k]["std"] = np.maximum(np.asarray(stats[k]["std"], dtype=np.float32), 0.05)
    feats = {**policy.config.input_features, **policy.config.output_features}
    pre, post = make_pre_post_processors(
        policy.config, "lerobot/smolvla_base", dataset_stats=stats,
        preprocessor_overrides={"device_processor": {"device": dev}, "rename_observations_processor": {"rename_map": RENAME},
                                "normalizer_processor": {"stats": stats, "features": feats, "norm_map": policy.config.normalization_mapping}},
        postprocessor_overrides={"unnormalizer_processor": {"stats": stats, "features": policy.config.output_features, "norm_map": policy.config.normalization_mapping}})
    # not verified against the installed lerobot: look at this line at the start of a run. It must list names for "action" and "observation.state"
    # with 7 values (mean ~ -1.6 on joint 1), not "so100..." with 6. If it shows so100, stop: the overrides did not take.
    for step in list(pre.steps) + list(post.steps):
        if hasattr(step, "named_buffers"):
            print("normalizer buffers:", [(n, tuple(b.shape)) for n, b in step.named_buffers()][:8], flush=True)
    # train / val: the val episodes come after the train ones (info.json "splits", e.g. train "0:749", val "749:812"), so their frames are the tail
    n_train, val_dl = len(ds), None
    splits = ds.meta.info.get("splits", {})
    if "val" in splits:
        first_val = int(splits["val"].split(":")[0])
        n_train = int(ds.meta.episodes[first_val]["dataset_from_index"])
        val_frames = n_train + torch.randperm(len(ds) - n_train, generator=torch.Generator().manual_seed(0))[: a.val_batches * a.batch]
        val_dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, val_frames.tolist()), batch_size=a.batch, num_workers=min(2, a.workers))
    else:
        print("no val split in this dataset: training on everything, no validation loss", flush=True)
    train_ds = torch.utils.data.Subset(ds, range(n_train))
    print(f"train frames {n_train}, val frames {len(ds) - n_train}", flush=True)
    dl = torch.utils.data.DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    print(n_train, "training frames;", round(sum(p.numel() for p in params) / 1e6, 1), "M trainable parameters; batch", a.batch,
          "=", round(a.steps * a.batch / n_train, 1), "passes over the data in", a.steps, "steps", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-10, betas=(0.9, 0.95))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    losses, step, spent = [], 0, 0.0
    val_losses: list = []          # [step, loss]
    state_path = out / "state.pt"
    if state_path.exists():
        st = torch.load(state_path, map_location=dev)
        policy.load_state_dict(st["trainable"], strict=False)
        opt.load_state_dict(st["opt"])
        losses, step, spent = st["losses"], st["step"], st.get("seconds", 0.0)
        val_losses = st.get("val_losses", [])
        print(f"RESUMED from step {step} ({spent / 3600:.2f} h already spent)", flush=True)

    def save_state() -> None:
        tmp = out / "state.tmp"
        torch.save({"trainable": {n: p.detach().cpu() for n, p in named}, "opt": opt.state_dict(), "step": step, "losses": losses, "val_losses": val_losses, "seconds": spent + time.time() - t0}, tmp)
        os.replace(tmp, state_path)
        (out / "train_log.json").write_text(json.dumps({"steps_done": step, "steps": a.steps, "batch": a.batch, "lr": a.lr, "dataset": str(root), "state_noise": a.state_noise, "losses": losses, "val_losses": val_losses, "seconds": spent + time.time() - t0}))

    def export(tag: str) -> None:
        d = out / f"ckpt_{tag}"
        policy.save_pretrained(d); pre.save_pretrained(d); post.save_pretrained(d)
        print("exported", d, flush=True)

    def validate() -> None:
        if val_dl is None:
            return
        total, n = 0.0, 0
        with torch.random.fork_rng(devices=[0] if dev == "cuda" else []), torch.no_grad():   # same draws every time; training is not disturbed
            torch.manual_seed(1234)
            for vb in val_dl:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    vloss, _ = policy.forward(pre(vb))
                total, n = total + float(vloss), n + 1
        val_losses.append([step, total / max(n, 1)])
        print(f"step {step:6d}  VALIDATION loss {val_losses[-1][1]:.4f}", flush=True)

    t0 = time.time()
    stopped_early = False
    while step < a.steps and not stopped_early:
        for batch in dl:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.lr, a.lr_end, a.warmup, a.steps)
            batch["observation.state"] = add_state_noise(batch["observation.state"], a.state_noise)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss, _ = policy.forward(pre(batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            opt.zero_grad()
            losses.append(float(loss.detach()))
            step += 1
            if step % 20 == 0 or step == 1:
                print(f"step {step:6d}  loss {losses[-1]:.4f}  mean of last 50: {sum(losses[-50:]) / len(losses[-50:]):.4f}  lr {opt.param_groups[0]['lr']:.2e}  {(spent + time.time() - t0) / 60:.1f} min", flush=True)
            if a.val_every and step % a.val_every == 0 and step < a.steps:
                validate()
            if step % a.save_every == 0:
                save_state()
            if step % a.export_every == 0 and step < a.steps:
                export(str(step))
            if a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes:
                stopped_early = True
            if step >= a.steps or stopped_early:
                break
    if a.val_every:
        validate()
    save_state()
    if step >= a.steps:
        export("final")
        print("DONE", step, "steps. final mean loss (last 50):", round(sum(losses[-50:]) / len(losses[-50:]), 4))
    else:
        print(f"STOPPED at step {step} of {a.steps} (time limit). Run the same command again to continue.")


if __name__ == "__main__":
    main()
