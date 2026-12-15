"""Save PNGs of the overhead camera, the wrist camera and a third-person view.

Headless Linux:  MUJOCO_GL=egl python scripts/render_preview.py   (or xvfb-run + MUJOCO_GL=glfw)
Windows / macOS: just run it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from smartarm.config import REPO_ROOT
from smartarm.sim.world import SimWorld


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO_ROOT / "output"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    world = SimWorld(seed=args.seed)
    for name in ("overhead", "wrist"):
        Image.fromarray(world.render(name).rgb).save(out / f"{name}_seed{args.seed}.png")

    # third-person view for humans (not one of the arm's sensors)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.2, 0.0, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.95, 200, -28
    r = world._renderer(600, 800)
    r.update_scene(world.data, camera=cam)
    Image.fromarray(r.render()).save(out / f"overview_seed{args.seed}.png")
    world.close()
    print("saved to", out)


if __name__ == "__main__":
    main()
