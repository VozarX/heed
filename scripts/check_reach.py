"""Where on the table can the SO-101 put its gripper tip, and how upright can the gripper be there?

A 5-joint arm can't choose position and orientation independently, so this maps, for each
table position, the smallest tilt from straight-down it can reach with the tip on target.
Uses the IK in smartarm.kinematics on the simulation model (collisions are not considered).

    python scripts/check_reach.py            # prints a map for pick height and hover height
"""
from __future__ import annotations

import argparse

import numpy as np

from smartarm.kinematics import ArmKinematics
from smartarm.sim.world import SimWorld


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heights", type=float, nargs="+", default=[0.02, 0.08])
    ap.add_argument("--step", type=float, default=0.02)
    args = ap.parse_args()

    world = SimWorld()
    kin = ArmKinematics(world.model)
    rng = np.random.default_rng(0)
    xs = np.arange(0.04, 0.40 + 1e-9, args.step)
    ys_half = np.arange(0.0, 0.28 + 1e-9, args.step)  # the arm is mirror-symmetric about y = 0
    ys = np.concatenate([-ys_half[:0:-1], ys_half])
    for z in args.heights:
        print(f"\nTip height z = {z:.2f} m   (rows: x forward, columns: y; arm base at the bottom)")
        print("  # = gripper within 10 deg of vertical   + = within 30 deg   . = within 60 deg   blank = out of reach\n")
        print("          " + "".join(f"{y * 100:<+4.0f}" if i % 4 == 0 else "" for i, y in enumerate(ys)).ljust(len(ys)) + "   (y in cm)")
        for x in xs[::-1]:
            row = ""
            cells = {}
            for y in ys_half:
                tgt = np.array([x, y, z])
                sol = kin.solve_top_down(tgt, rng)  # falls back to a tilted solution if needed
                cells[round(y, 3)] = None if sol is None else sol[1]
            for y in ys:
                t = cells[round(abs(y), 3)]
                row += " " if t is None else "#" if t <= 10 else "+" if t <= 30 else "." if t <= 60 else "-"
            print(f"  x={x:.2f}  {row}")
    world.close()


if __name__ == "__main__":
    main()
