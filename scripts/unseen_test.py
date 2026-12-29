"""Diverse picking: how many objects that HEED has never met can a method pick up? (step 1 of the plan of Dec 28; the objects: configs/unseen_objects.yaml)

First, once:  python3 scripts/fetch_unseen.py
    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 scripts/unseen_test.py --method camera --split dev --out results/unseen/camera_dev
    ... --method truth     position and size read from the simulator (as a plain box); the difference with `camera` is what perception costs

One trial: the target and two other unseen objects lie on the table at a random place and heading; the arm tries ONCE. Success is judged by the simulator, not by the method:
two seconds after the pick the target is more than 3 cm above where it lay, within 12 cm of the fingertips, pressed
from the side by both finger pads, and the table does not touch it.
A new method (a grasp network, the VLA) is one more entry in METHODS: a function that gets the arm and the target and tries to pick it.
Rules: tune only on --split dev. --split test is for final numbers. Rows go to <out>/trials*.jsonl (one file for each --part) and the run can be stopped and continued.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartarm.hardware.sim_arm import SimArm  # noqa: E402
from smartarm.sim.unseen import CLASSES, load_list, unseen_config  # noqa: E402
from smartarm.stats import wilson  # noqa: E402


def scripted_truth(arm, target: str) -> dict:
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    sk = ClassicalSkills(arm, locate=ShapeTruth(arm.world), depth_pick=False)
    sk.recover({})
    r = sk.pick({"object": target})
    return dict(said=bool(r.succeeded), code=r.failure_code.value if r.failure_code else "", note=(r.visual_diff or "")[:100])


NOISE = [0.0]      # metres of random error on each depth pixel (--noise)


def by_outline(world, finder, name: str, best: list):
    """Which outline is the target: the one that overlaps its true outline most (which object is meant is not the question here)."""
    true, found = world.render_masks("overhead")[name], []
    for c in finder.last_candidates:
        found.append((float((c.mask & true).sum() / max((c.mask | true).sum(), 1)), c))
    iou, c = max(found, key=lambda v: v[0], default=(0.0, None))
    best[0] = best[0] or iou
    return c if iou > 0.1 else None


def scripted_camera(arm, target: str) -> dict:
    """The overhead camera finds outlines from depth, without names or sizes; the object is taken for one box."""
    from smartarm.perception import GenericLocator
    from smartarm.perception.locator import estimate_from_candidate
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    w = arm.world
    finder, best = GenericLocator(w, depth_noise=NOISE[0]), [0.0]

    def locate(name):
        _, _, disc = finder._discover()
        c = by_outline(w, finder, name, best)
        return None if c is None else estimate_from_candidate(name, c, disc.plane)

    sk = ClassicalSkills(arm, locate=ShapeTruth(w), plan_locate=locate, depth_pick=False)
    sk.recover({})
    r = sk.pick({"object": target})
    return dict(said=bool(r.succeeded), code=r.failure_code.value if r.failure_code else "", note=(r.visual_diff or "")[:100], outline_iou=round(best[0], 2))


def depth_grasp(arm, target: str) -> dict:
    """The same outlines, but the fingers go where the depth picture shows room for them (smartarm/skills/depth_grasp.py)."""
    from smartarm.perception import GenericLocator
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    from smartarm.skills.depth_grasp import DepthGraspFinder
    w = arm.world
    loc, best = GenericLocator(w, depth_noise=NOISE[0]), [0.0]
    finder, state = DepthGraspFinder(loc), {}

    def locate(name):
        frame, _, disc = loc._discover()
        c = by_outline(w, loc, name, best)
        if c is None:
            state["why"] = "NOT_DETECTED"
            return None
        t = time.time()
        est = finder.best(name, c.mask, frame, disc)
        state.update(ms=round(1000 * (time.time() - t)), found=len(finder.grasps), why="" if est else ("NO_GRASP" if not finder.grasps else "UNREACHABLE"))
        return est

    sk = finder.skills = ClassicalSkills(arm, locate=ShapeTruth(w), plan_locate=locate, depth_pick=False)
    sk.recover({})
    r = sk.pick({"object": target})
    code = r.failure_code.value if r.failure_code else ""
    g = getattr(finder, "chosen", None)
    return dict(said=bool(r.succeeded), code=state.get("why") or code, note=(r.visual_diff or "")[:100], outline_iou=round(best[0], 2), found=state.get("found", 0),
                ms=state.get("ms", 0), grasp=None if g is None else dict(x=round(g.x, 4), y=round(g.y, 4), low=g.low, az=round(math.degrees(g.az)), width=round(g.width, 3), score=round(g.score, 2), **g.why))


TRIES = [3]        # --tries
RAW = [False]      # --no-repair
REAL = [False]     # --real: depth as a RealSense would give it
CAMERA = [0.0]     # --camera: height above the table, m (0: as configured)


def outlines(arm, target: str) -> dict:
    """`checked`, with the objects' outlines from the one colour picture (perception/outlines.py) instead of a picture of the empty table."""
    from smartarm.perception.outlines import TableColour
    return checked(arm, target, outliner=TableColour())


def checked(arm, target: str, outliner=None) -> dict:
    """`depth`, then "am I holding it?" from the finger position and a second depth picture, and another grasp if not (CheckedPick)."""
    from smartarm.perception import GenericLocator
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    from smartarm.skills.depth_grasp import CheckedPick
    w = arm.world
    real = None
    if REAL[0]:
        from smartarm.sim.realsense import RealDepth
        real = RealDepth(sum(map(ord, target)) + int(1000 * abs(w.object_poses()[target].position[0])))
    loc, best = GenericLocator(w, depth_noise=NOISE[0], outliner=outliner, real_depth=real, repair=not RAW[0]), [0.0]

    def look():
        frame, _, disc = loc._discover()
        return frame, disc

    def locate(name):
        frame, disc = look()
        c = by_outline(w, loc, name, best)
        return None if c is None else (c.mask, frame, disc)

    sk = ClassicalSkills(arm, locate=ShapeTruth(w), depth_pick=False)
    sk.recover({})
    cp, seen = CheckedPick(sk, locate, tries=TRIES[0]), []
    real, z0 = sk.recover, float(w.object_poses()[target].position[2])

    def recover(args):                       # before it lets go: was it right that the object was not held? (for the score only, the pick does not see it)
        seen.append(held(arm, target, z0)[0])
        return real(args)
    sk.recover = recover
    r = cp.pick(target, look)
    sk.recover = real
    return dict(said=r["said"], code=r["why"], note="", outline_iou=round(best[0], 2), tries=r["tries"], log=cp.log, let_go_though_held=sum(seen))


METHODS = {"outlines": outlines, "checked": checked, "truth": scripted_truth, "camera": scripted_camera, "depth": depth_grasp}


def read_rows(out: Path) -> list[dict]:
    """All trials in this folder, each once, whichever window wrote them. A garbled line is left out, so its trial runs again."""
    rows = {}
    for f in sorted(out.glob("trials*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
                rows[(r["target"], r["trial"])] = r
            except (ValueError, KeyError, TypeError):
                if line.strip():
                    print(f"{f.name}: left out a garbled line", flush=True)
    return list(rows.values())


def close(arm) -> None:
    """Free a finished world's pictures at once: left to Python, that happens in the middle of a later render, which then returns nonsense (and the memory fills up)."""
    for r in arm.world._renderers.values():
        r.close()
    arm.world._renderers.clear()
    gc.collect()


def held(arm, target: str, z0: float) -> tuple[bool, float]:
    """The simulator's own verdict, two seconds later."""
    w = arm.world
    arm.wait(2.0)
    z = float(w.object_poses()[target].position[2])
    m, d = w.model, w.data
    body = m.body(f"obj_{target}").id
    on_table, sides = False, set()
    for c in d.contact[: d.ncon]:
        for g, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if m.geom_bodyid[g] != body:
                continue
            on_table |= "table" in (m.geom(other).name or "")
            name = m.body(m.geom_bodyid[other]).name
            if name.endswith("_pad") and abs(c.frame[2]) < 0.7:          # pressed from the side: a ball lying on top of the closed fingers is not held
                sides.add(name)
    near = float(np.linalg.norm(d.subtree_com[body] - arm.get_ee_pose().position))
    return bool(z > z0 + 0.03 and near < 0.12 and not on_table and len(sides) == 2), z - z0


def report(rows: list[dict], title: str) -> str:
    def line(name, rs):
        k, n = sum(r["held"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        codes = defaultdict(int)
        for r in rs:
            if not r["held"]:
                codes[r["code"] or "DROPPED"] += 1
        return f"| {name} | {k} of {n} | {100 * k / max(n, 1):.0f}% | {lo:.0%}-{hi:.0%} | {', '.join(f'{c} {v}' for c, v in sorted(codes.items(), key=lambda t: -t[1]))} |"
    out = [title, "", "| shape | picked | | 95% range | why not |", "|---|---|---|---|---|"]
    out += [line(c, rs) for c in CLASSES if (rs := [r for r in rows if r["shape_class"] == c])] + [line("**all**", rows)]
    by = defaultdict(list)
    for r in rows:
        by[r["target"]].append(r["held"])
    never = sorted(t for t, v in by.items() if not any(v))
    out += ["", f"objects picked at least once: {len(by) - len(never)} of {len(by)}", f"never picked: {', '.join(never) or 'none'}"]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), default="camera")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--trials", type=int, default=2, help="per object, each at another place and heading")
    ap.add_argument("--only", nargs="*", default=[], help="these objects only")
    ap.add_argument("--part", default="1/1", help="k/n: run only the k-th of n parts, to use several windows at once (same --out)")
    ap.add_argument("--tries", type=int, default=3, help="method checked: grasps per object")
    ap.add_argument("--noise", type=float, default=0.0, help="random error on each depth pixel, in mm")
    ap.add_argument("--real", action="store_true", help="depth with a real D435i's errors (sim/realsense.py) instead of --noise")
    ap.add_argument("--no-repair", action="store_true", help="with --real: use that depth as it comes, to see what the repair is worth")
    ap.add_argument("--camera", type=float, default=0.0, help="hang a camera with the D435i's real field of view this high above the table (m)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    NOISE[0], TRIES[0], REAL[0], CAMERA[0], RAW[0] = a.noise / 1000, a.tries, a.real, a.camera, a.no_repair
    if a.split == "test":
        print("TEST objects: these are the final numbers. Do not change a method after looking at them.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / ("trials.jsonl" if a.part == "1/1" else f"trials.{a.part.replace('/', 'of')}.jsonl")      # one file for each window: two that write to one file on a Windows drive garble each other's lines
    read = lambda: read_rows(out)  # noqa: E731
    done = {(r["target"], r["trial"]) for r in read()}
    objects = load_list()
    k, n = map(int, a.part.split("/"))
    todo = [o for o in objects if o["split"] == a.split and (not a.only or o["name"] in a.only)][k - 1::n]
    t0 = time.time()
    for o in todo:
        for trial in range(a.trials):
            if (o["name"], trial) in done:
                continue
            seed, names = 40_000 + 100 * trial + sum(map(ord, o["name"])) % 97, None
            for attempt in range(8):                       # long objects do not fit every draw: draw again
                cfg, target, others = unseen_config(o["name"], seed + 1000 * attempt, distractors=2 if attempt < 5 else 1, objects=objects)
                if CAMERA[0]:
                    cam = cfg["sim"]["cameras"]["overhead"]
                    cam.update(pos=[0.45, 0.0, CAMERA[0]], fovy=2 * math.degrees(math.atan(240 / 613)))
                try:
                    arm = SimArm(cfg=cfg)
                    arm.world.reset(seed + 1000 * attempt, [target, *others])
                    names = others
                    break
                except RuntimeError:
                    close(arm)
                    continue
            if names is None:
                print(f"{o['name']}: no place on the table", flush=True)
                continue
            arm.stop()
            z0, t1 = float(arm.world.object_poses()[target].position[2]), time.time()
            try:
                res = METHODS[a.method](arm, target)
            except Exception as e:  # noqa: BLE001      a crash of the method is a failed pick, not the end of the run
                res = dict(said=False, code="CRASH", note=f"{type(e).__name__}: {e}"[:160])
            ok, lift = held(arm, target, z0)
            row = dict(target=target, trial=trial, shape_class=o["shape_class"], split=a.split, method=a.method, held=ok, lift_m=round(lift, 3), others=others, seconds=round(time.time() - t1, 1), **res)
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            close(arm)
            print(f"{target[:38]:39s} {o['shape_class']:9s} {'PICKED' if ok else 'no    '} {res['code'] or ('' if ok else 'DROPPED'):15s} {row['seconds']:.0f}s", flush=True)
    rows = read()
    text = report(rows, f"Unseen objects, {a.split}, method {a.method}: {len(rows)} trials, " + (f"up to {a.tries} grasps each" if a.method in ("checked", "outlines") else "one try each"))
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(f"\n{text}\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
