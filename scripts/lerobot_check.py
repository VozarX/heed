"""Row 3.2, stage 0: does the real `lerobot` package load our demo dataset, and does a SmolVLA batch come out right?

Run in a SEPARATE environment (lerobot pins its own torch):

    python3 -m venv ~/lr_venv && . ~/lr_venv/bin/activate
    pip install lerobot                     # large (torch); add  "lerobot[smolvla]"  for step 3
    python3 scripts/lerobot_check.py --root datasets/hero_gt            # steps 1-2
    python3 scripts/lerobot_check.py --root datasets/hero_gt --smolvla  # step 3 (downloads lerobot/smolvla_base, ~1 GB, CPU)

Prints what it finds and stops at the first failure with the error text; paste the whole output back.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def step(name):
    print(f"\n== {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/hero_gt")
    ap.add_argument("--video-backend", default="pyav", choices=["pyav", "torchcodec"], help="pyav works without system FFmpeg; torchcodec needs `sudo apt install ffmpeg` in WSL")
    ap.add_argument("--smolvla", action="store_true", help="also build SmolVLA's pre-processing and run one forward pass on CPU")
    a = ap.parse_args()
    root = Path(a.root).resolve()

    step("0. versions and our dataset's own claim")
    import lerobot
    print("lerobot", getattr(lerobot, "__version__", "?"))
    info = json.loads((root / "meta" / "info.json").read_text())
    print("codebase_version in info.json:", info["codebase_version"], "| fps", info["fps"], "| episodes", info["total_episodes"], "| features", list(info["features"]))

    step("1. load with LeRobotDataset")
    try:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/heed_check", root=root, video_backend=a.video_backend)
        print("OK: len", len(ds), "| fps", ds.fps, "| cameras", getattr(ds.meta, "camera_keys", "?"))
        item = ds[0]
        for k, v in item.items():
            print(f"  {k:32s}", tuple(v.shape) if hasattr(v, "shape") else repr(v)[:60], getattr(v, "dtype", ""))
    except Exception:
        traceback.print_exc()
        print("\nLOAD FAILED. Most likely the dataset format version differs (v2.1 here; this lerobot may want v3.0).")
        print("Look for a converter:  python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 --repo-id local/heed_check --root", root)
        sys.exit(1)

    step("2. a batch the way training sees it")
    import torch
    dl = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)
    batch = next(iter(dl))
    for k, v in batch.items():
        print(f"  {k:32s}", tuple(v.shape) if hasattr(v, "shape") else type(v).__name__)

    if not a.smolvla:
        print("\nSteps 0-2 passed. Re-run with --smolvla for the policy forward pass.")
        return

    step("3. SmolVLA pre-processing and one forward pass (CPU)")
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
    except ImportError:
        traceback.print_exc()
        print("Could not import SmolVLA: install  pip install 'lerobot[smolvla]'")
        sys.exit(1)
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.config.device = "cpu"
    policy.train()
    print("policy loaded; expects images:", list(policy.config.image_features), "| state", policy.config.robot_state_feature, "| action", policy.config.action_feature)
    try:
        # training hands the policy a CHUNK of future actions per sample (chunk_size steps at the dataset's fps): the dataset must be asked for them
        from lerobot.datasets.factory import resolve_delta_timestamps
        dts = resolve_delta_timestamps(policy.config, ds.meta)
        print("delta timestamps:", {k: (len(v), round(v[0], 2), round(v[-1], 2)) for k, v in dts.items()}, "(count, first, last in seconds)")
        ds = LeRobotDataset("local/heed_check", root=root, video_backend=a.video_backend, delta_timestamps=dts)
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)))
        print("batch with action chunks:", {k: tuple(v.shape) for k, v in batch.items() if hasattr(v, "shape") and k in ("action", "observation.state")})
        # SmolVLA's saved config says device=cuda: override to CPU for this check. Its cameras are called camera1..camera3 (the base model was trained
        # with three): ours are overhead and wrist, so rename them; the missing third camera is padded by the policy.
        rename = {"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}
        pre, post = make_pre_post_processors(
            policy.config, "lerobot/smolvla_base", dataset_stats=ds.meta.stats,
            preprocessor_overrides={"device_processor": {"device": "cpu"}, "rename_observations_processor": {"rename_map": rename}})
        b = pre(batch)
        print("after pre-processing:", {k: (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in b.items()})
        loss, out = policy.forward(b)
        print("forward OK, loss", float(loss))
    except Exception:
        traceback.print_exc()
        print("\nFORWARD FAILED: the camera names or shapes probably differ from what the policy expects (see 'expects images' above).")
        sys.exit(1)
    print("\nAll steps passed.")


if __name__ == "__main__":
    main()
