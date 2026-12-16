"""Where can the full grasp planner pick each object kind, with nothing in the way?

Runs ClassicalSkills._plan_grasp (jaw direction, wrist roll, upright descent; collision check off) over a
polar grid around the shoulder, for every object kind and several orientations. A cell is graspable only if
every orientation of every kind plans. Prints a map and, per azimuth, the largest radius graspable from the
spawn's inner radius outward: the spawn fan in configs/default.yaml should stay inside it.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python scripts/grasp_reach_map.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from smartarm.hardware.sim_arm import SimArm
from smartarm.skills import ClassicalSkills, ObjectEstimate

YAWS = {"sphere": [0.0], "box": [0, 22.5, 45, 67.5], "capsule": [0, 30, 60, 90, 120, 150]}


def kinds(world):
    """One representative per (kind, width): the widest sphere, the box, the capsule."""
    out = {}
    for name, o in world.object_cfg.items():
        size = o["size"]
        key = (o["kind"], round(size[0], 4))
        out.setdefault(key, (name, o))
    return list(out.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", nargs=3, type=float, default=[0.10, 0.27, 0.01], help="min max step (m)")
    ap.add_argument("--az", nargs=3, type=float, default=[-42, 42, 6], help="min max step (deg)")
    ap.add_argument("--out", default="docs/grasp_reach_map.txt")
    ap.add_argument("--cache", default="", help="json file of finished rows; lets a long map run in pieces")
    ap.add_argument("--budget", type=float, default=0, help="stop after this many seconds (0 = no limit)")
    args = ap.parse_args()
    t0 = time.time()
    with SimArm() as arm:
        w = arm.world
        sk = ClassicalSkills(arm)
        ox, oy = w.cfg["sim"]["spawn"]["origin"]
        reps = kinds(w)
        rs = np.arange(args.r[0], args.r[1] + 1e-9, args.r[2])
        azs = np.arange(args.az[0], args.az[1] + 1e-9, args.az[2])
        ok = np.zeros((len(rs), len(azs)), bool)
        why = {}
        cache = json.load(open(args.cache)) if args.cache and os.path.exists(args.cache) else {}
        for i, r in enumerate(rs):
            key = f"{r:.3f}|{args.az}"
            if key in cache:
                ok[i] = cache[key]
                continue
            if args.budget and time.time() - t0 > args.budget:
                print("budget used up: run again to continue", flush=True)
                return
            for j, az in enumerate(azs):
                x, y = ox + r * math.cos(math.radians(az)), oy + r * math.sin(math.radians(az))
                good = True
                for name, o in reps:
                    hh = o["size"][2] if o["kind"] == "box" else o["size"][0]
                    for yaw in YAWS[o["kind"]]:
                        est = ObjectEstimate(name, np.array([x, y, o["_rest_z"]]), math.radians(yaw), o["kind"],
                                             hh, o["_rest_z"], o["size"][0])
                        z = max(est.position[2] - sk.grasp_drop, sk.jaw_clearance + 0.004) + sk.hover
                        if sk._plan_grasp(est, z, check_collisions=False) is None:
                            good = False
                            why[(i, j)] = f"{name}@{yaw:.0f}"
                            break
                    if not good:
                        break
                ok[i, j] = good
            print(f"r={r:.2f} done ({time.time()-t0:.0f} s)", flush=True)
            if args.cache:
                cache[key] = [bool(v) for v in ok[i]]
                json.dump(cache, open(args.cache, "w"))

    sp = w.cfg["sim"]["spawn"]
    lines = [f"Grasp reach map: '#' = every kind and orientation plans, '.' = some fail. Origin {sp['origin']},",
             f"radius rows {args.r[0]}..{args.r[1]} m, azimuth columns {args.az[0]:.0f}..{args.az[1]:.0f} deg.", ""]
    lines.append("   r \\ az " + "".join(f"{a:>4.0f}" for a in azs))
    for i, r in enumerate(rs):
        lines.append(f"   {r:5.2f}   " + "".join(f"{'#' if ok[i, j] else '.':>4}" for j in range(len(azs))))
    lines.append("")
    lines.append("Graspable band per azimuth (contiguous rows of '#'), and the spawn fan for comparison:")
    for j, a in enumerate(azs):
        bands, start = [], None
        for i, r in enumerate(list(rs) + [None]):
            good = r is not None and ok[i, j]
            if good and start is None:
                start = rs[i]
            if not good and start is not None:
                bands.append(f"{start:.2f}-{rs[i-1]:.2f} m")
                start = None
        lines.append(f"   az {a:>4.0f}: {', '.join(bands) or 'none'}")
    lines.append(f"   spawn fan: radius {sp['radius'][0]}-{sp['radius'][1]} m, azimuth {sp['azimuth_deg']} deg")
    txt = "\n".join(lines)
    print(txt)
    with open(args.out, "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
