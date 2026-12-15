"""Open the interactive MuJoCo viewer on the tidy-table scene (needs a display).

    python scripts/view_scene.py --seed 3

Drag with the mouse to orbit; the Control panel on the right has a slider per joint.
Press Backspace to reset, close the window to quit.
"""
from __future__ import annotations

import argparse

import mujoco.viewer

from smartarm.sim.world import SimWorld


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    world = SimWorld(seed=args.seed)
    mujoco.viewer.launch(world.model, world.data)


if __name__ == "__main__":
    main()
