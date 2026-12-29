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


TRACER, CLIENT = [], []      # loaded once per run


def eyes(arm, target: str) -> dict:
    """The complete chain: the vision model finds the objects, SAM 2 traces them, depth and grasp finder as in `outlines`. Only WHICH of the found objects is meant
    is still told by the simulator."""
    from smartarm.perception.eyes import Eyes
    w = arm.world
    if STUB[0]:
        from smartarm.perception.eyes_stub import SimTracer, SimVision
        e = Eyes(SimVision(w), SimTracer(w))
    else:
        if not CLIENT:
            import torch
            from smartarm.llm.client import LLMClient
            from smartarm.perception.openvocab import HFBackend
            torch.set_num_threads(2)                  # several windows share the processor
            CLIENT.append(LLMClient.from_config())
            TRACER.append(HFBackend(owl=None))
        e = Eyes(CLIENT[0], TRACER[0], sharp=lambda: w.render_sharp("overhead"))
    first = {}

    def outliner(rgb, height, ignore):
        got = e(rgb, height, ignore)
        if not first:                                 # for the report: did the first look find the target, and how well was it traced?
            true = w.render_masks("overhead")[target]
            y, x = np.nonzero(true)
            t = (x.min(), y.min(), x.max() + 1, y.max() + 1)
            cut = [max(0, min(b[2], t[2]) - max(b[0], t[0])) * max(0, min(b[3], t[3]) - max(b[1], t[1])) for _, b, _ in e.named]
            box = [c / ((b[2] - b[0]) * (b[3] - b[1]) + (t[2] - t[0]) * (t[3] - t[1]) - c) for c, (_, b, _) in zip(cut, e.named)]
            k = int(np.argmax(box)) if box else -1
            first.update(box_iou=round(float(box[k]), 2) if box else 0.0, trace_iou=round(max([float((m & true).sum() / (m | true).sum()) for m in got] + [0.0]), 2),
                         name=e.named[k][0] if box and box[k] > 0.3 else "", size_px=int(true.sum()),
                         invented=0 if not got else sum(not any((m & o).any() for o in w.render_masks("overhead").values()) for m in got))
            if PICTURES[0]:
                keep_picture(rgb, e.named, true, PICTURES[0] / f"{target}_{int(1000 * abs(w.object_poses()[target].position[0]))}.png")
        return got
    outliner.slow, outliner.instances = True, True
    r = checked(arm, target, outliner=outliner)
    return dict(r, **first, looks=len(e.log), find_s=round(sum(v["find_s"] for v in e.log), 1), trace_s=round(sum(v.get("trace_s", 0) for v in e.log), 1), cost=round(sum(v["cost"] for v in e.log), 5))


STUB = [False]     # --stub
PICTURES = [None]  # where method eyes keeps what it saw


def keep_picture(rgb, named, true, path: Path) -> None:
    """The first look: every box and outline with its name, and a white ring round the target."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    im = rgb.copy()
    colours = [(230, 40, 40), (30, 120, 240), (20, 160, 60), (200, 60, 200), (240, 140, 0), (0, 170, 170)]
    for i, (_, _, m) in enumerate(named):
        im[ndimage.binary_dilation(m) & ~m] = colours[i % 6]
    im = Image.fromarray(im).resize((1280, 960), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for i, (n, b, _) in enumerate(named):
        d.rectangle([2 * v for v in b], outline=colours[i % 6])
        d.text((2 * b[0], 2 * b[1] - 14), n, fill=(0, 0, 0))
    y, x = np.nonzero(true)
    d.ellipse([2 * x.min() - 30, 2 * y.min() - 30, 2 * x.max() + 30, 2 * y.max() + 30], outline=(255, 255, 255), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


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

    def look(quick=True):
        frame, _, disc = loc._discover(quick)
        return frame, disc

    def locate(name):
        frame, disc = look(quick=False)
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


def heed(arm, target: str, room: bool = True) -> dict:
    """What HEED does when told "pick it up": its own pick, and when that says the neighbours leave no room, make_room and pick again (twice at most)."""
    from smartarm.perception.outlines import TableColour
    from smartarm.sim.realsense import RealDepth
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    w = arm.world
    sk = ClassicalSkills(arm, locate=ShapeTruth(w), depth_pick=True)
    sk.outliner = TableColour()
    if REAL[0]:
        sk.real_depth = RealDepth(sum(map(ord, target)) + int(1000 * abs(w.object_poses()[target].position[0])))
    if not room:
        sk.cramped_ok = True
    steps, moved = [], []
    for _ in range(3):
        r = sk.pick({"object": target})
        steps.append("pick" if r.succeeded else f"pick {r.failure_code.value}")
        if r.succeeded or r.failure_code.value != "COLLISION" or not room:
            break
        m = sk.make_room({"object": target})
        moved += [k[12:-1] for k in m.post if k.startswith("moved_aside(")]
        steps.append("make_room" if m.succeeded else "make_room failed: " + m.visual_diff[:120])
        if not m.succeeded:
            break
    return dict(said=bool(r.succeeded), code="" if r.succeeded else r.failure_code.value, note="", steps=steps, moved=moved)


def crowd_in(arm, target: str, others: list[str], seed: int, gap: float = 0.010) -> None:
    """Put the others around the target, about a centimetre from it."""
    from scipy import ndimage  # noqa: F401
    w, rng = arm.world, np.random.default_rng([seed, 77])
    x, y, a0 = 0.47 + rng.uniform(-0.03, 0.03), rng.uniform(-0.05, 0.05), rng.uniform(0, 2 * math.pi)
    for n in others:                                       # out of the way first
        w.put_object(n, 0.75, -0.5 + 0.12 * others.index(n))
    w.put_object(target, x, y, yaw=rng.uniform(0, math.pi))
    w.step(0.3)
    m, d = w.model, w.data

    def shape(name):
        b = m.body(f"obj_{name}").id
        pts = [d.geom_xpos[g] + (m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T)
               for g in range(m.ngeom) if m.geom_bodyid[g] == b and (k := m.geom_dataid[g]) >= 0]
        return np.concatenate(pts)[:, :2] if pts else d.xpos[b][None, :2]
    placed = [shape(target)]
    for i, n in enumerate(others):
        a = a0 + 2 * math.pi * i / len(others) + rng.uniform(-0.25, 0.25)
        yaw, u = rng.uniform(0, 2 * math.pi), np.array([math.cos(a), math.sin(a)])
        w.put_object(n, 0.75, 0.45, yaw=yaw)
        w.step(0.02)
        own = shape(n) - np.array([0.75, 0.45])
        for r in np.arange(0.01, 0.30, 0.002):             # slide it out from the middle until it clears everything
            at = np.array([x, y]) + r * u + own
            if all(np.min(np.linalg.norm(at[::3, None] - q[None, ::3], axis=-1)) > gap and not _overlap(at, q) for q in placed):
                w.put_object(n, *(np.array([x, y]) + r * u), yaw=yaw)
                w.step(0.02)
                placed.append(shape(n))
                break
    w.step(0.6)


def _overlap(p: np.ndarray, q: np.ndarray) -> bool:
    """Does the outline (convex) of one lie over the other?"""
    from scipy.spatial import ConvexHull
    for a, b in ((p, q), (q, p)):
        if len(a) >= 3:
            h = ConvexHull(a).equations
            if (b @ h[:, :2].T + h[:, 2] <= 0.0).all(1).any():
                return True
    # crossing outlines without a corner inside: separate them by the edge directions of both
    for h in [ConvexHull(v).equations for v in (p, q) if len(v) >= 3]:
        for n in h[:, :2]:
            if (p @ n).max() < (q @ n).min() or (q @ n).max() < (p @ n).min():
                return False
    return True


CROWD = [0]        # --crowd

METHODS = {"heed": heed, "noroom": lambda arm, t: heed(arm, t, room=False), "eyes": eyes, "outlines": outlines, "checked": checked, "truth": scripted_truth, "camera": scripted_camera, "depth": depth_grasp}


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


def sample(pool: list, n: int) -> list:
    """n trials, the same ones every time, each kind of shape in proportion; no object twice while others are left."""
    rng, by = np.random.default_rng(2912), defaultdict(list)
    for i in rng.permutation(len(pool)):
        by[pool[i][0]["shape_class"]].append(pool[i])
    out = []
    for c in sorted(by):
        seen, first, second = set(), [], []
        for o, t in by[c]:
            (second if o["name"] in seen else first).append((o, t))
            seen.add(o["name"])
        out += [(v, (i + 0.5) / len(by[c])) for i, v in enumerate(first + second)]
    return [v for v, _ in sorted(out, key=lambda v: v[1])[:n]]


def seeing(rows: list[dict]) -> str:
    rs = [r for r in rows if "box_iou" in r]
    if not rs:
        return ""
    n, looks = len(rs), sum(r["looks"] for r in rs)
    small = sorted(r["size_px"] for r in rs if r["box_iou"] < 0.5)
    return "\n".join([
        "Seeing, first look at each scene:",
        f"  the vision model put a box on the target (overlap 0.5 or more): {sum(r['box_iou'] >= 0.5 for r in rs)} of {n}" + (f"; the others cover {small} pixels" if small else ""),
        f"  a good outline of it from SAM 2 (overlap 0.5 / 0.75 or more): {sum(r['trace_iou'] >= 0.5 for r in rs)} / {sum(r['trace_iou'] >= 0.75 for r in rs)} of {n}",
        f"  things it saw where there is nothing: {sum(r['invented'] for r in rs)}",
        f"  time per look: {sum(r['find_s'] for r in rs) / looks:.1f} s finding + {sum(r['trace_s'] for r in rs) / looks:.1f} s tracing; {looks / n:.1f} looks per object; {sum(r['cost'] for r in rs):.3f} USD in all",
    ])


def side_by_side(a: list[dict], b: list[dict], name: str) -> str:
    A, B = ({(r["target"], r["trial"]): r for r in v} for v in (a, b))
    both = sorted(A.keys() & B.keys())
    out = [f"The same {len(both)} trials: {sum(A[k]['held'] for k in both)} picked here, {sum(B[k]['held'] for k in both)} in {name}"]
    for title, x, y in (("only here", A, B), ("only there", B, A)):
        out.append(f"  {title}: " + (", ".join(f"{k[0]} ({A[k]['code'] or 'dropped' if not A[k]['held'] else B[k]['code'] or 'dropped'})" for k in both if x[k]["held"] and not y[k]["held"]) or "none"))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), default="camera")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--trials", type=int, default=2, help="per object, each at another place and heading")
    ap.add_argument("--sample", type=int, default=0, help="only this many trials, drawn at random but always the same ones, spread over the kinds of shape")
    ap.add_argument("--stub", action="store_true", help="method eyes without the internet: the simulator plays the vision model and SAM 2")
    ap.add_argument("--versus", default="", help="a folder with results of another method: the same trials side by side")
    ap.add_argument("--crowd", type=int, default=0, help="this many other objects about 1 cm around the target (methods heed, and noroom: heed without make_room)")
    ap.add_argument("--only", nargs="*", default=[], help="these objects only")
    ap.add_argument("--part", default="1/1", help="k/n: run only the k-th of n parts, to use several windows at once (same --out)")
    ap.add_argument("--tries", type=int, default=3, help="method checked: grasps per object")
    ap.add_argument("--noise", type=float, default=0.0, help="random error on each depth pixel, in mm")
    ap.add_argument("--real", action="store_true", help="depth with a real D435i's errors (sim/realsense.py) instead of --noise")
    ap.add_argument("--no-repair", action="store_true", help="with --real: use that depth as it comes, to see what the repair is worth")
    ap.add_argument("--camera", type=float, default=0.0, help="hang a camera with the D435i's real field of view this high above the table (m)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    NOISE[0], TRIES[0], REAL[0], CAMERA[0], RAW[0], STUB[0] = a.noise / 1000, a.tries, a.real, a.camera, a.no_repair, a.stub
    CROWD[0] = a.crowd
    if a.split == "test":
        print("TEST objects: these are the final numbers. Do not change a method after looking at them.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.method == "eyes":
        PICTURES[0] = out / "pictures"
    log = out / ("trials.jsonl" if a.part == "1/1" else f"trials.{a.part.replace('/', 'of')}.jsonl")      # one file for each window: two that write to one file on a Windows drive garble each other's lines
    read = lambda: read_rows(out)  # noqa: E731
    done = {(r["target"], r["trial"]) for r in read()}
    objects = load_list()
    k, n = map(int, a.part.split("/"))
    pool = [(o, t) for o in objects if o["split"] == a.split and (not a.only or o["name"] in a.only) for t in range(a.trials)]
    if a.sample:
        pool = sample(pool, a.sample)
    todo = pool[k - 1::n]
    t0 = time.time()
    for o, trial in todo:
        if (o["name"], trial) in done:
            continue
        seed, names = 40_000 + 100 * trial + sum(map(ord, o["name"])) % 97, None
        for attempt in range(8):                       # long objects do not fit every draw: draw again
            cfg, target, others = unseen_config(o["name"], seed + 1000 * attempt, distractors=CROWD[0] or (2 if attempt < 5 else 1), objects=objects)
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
        if CROWD[0]:
            crowd_in(arm, target, others, seed)
        arm.stop()
        start = {n: arm.world.object_poses()[n].position.copy() for n in others}
        c0 = float(arm.world.data.time)
        z0, t1 = float(arm.world.object_poses()[target].position[2]), time.time()
        try:
            res = METHODS[a.method](arm, target)
        except Exception as e:  # noqa: BLE001      a crash of the method is a failed pick, not the end of the run
            if type(e).__name__ == "LLMError" or isinstance(e, (ImportError, NameError, AttributeError)):      # the service or our own code, not the method: do not score it
                close(arm)
                if getattr(e, "status", None) in (401, 402, 403) or not type(e).__name__ == "LLMError":
                    raise
                print(f"{o['name']}: no answer from the vision model ({e}); left out, run again to fill it in", flush=True)
                continue
            res = dict(said=False, code="CRASH", note=f"{type(e).__name__}: {e}"[:160])
        ok, lift = held(arm, target, z0)
        if CROWD[0]:                                   # what became of the neighbours that were not moved on purpose?
            now, out_of = arm.world.object_poses(), res.get("moved", [])
            res.update(fell=[n for n in others if now[n].position[2] < -0.02], arm_s=round(float(arm.world.data.time) - c0 - 2.0),
                       shoved=[n for n in others if n not in out_of and now[n].position[2] > -0.02 and np.linalg.norm(now[n].position[:2] - start[n][:2]) > 0.02])
        row = dict(target=target, trial=trial, shape_class=o["shape_class"], split=a.split, method=a.method, held=ok, lift_m=round(lift, 3), others=others, seconds=round(time.time() - t1, 1), **res)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        close(arm)
        print(f"{target[:38]:39s} {o['shape_class']:9s} {'PICKED' if ok else 'no    '} {res['code'] or ('' if ok else 'DROPPED'):15s} {row['seconds']:.0f}s", flush=True)
    rows = read()
    text = report(rows, f"Unseen objects, {a.split}, method {a.method}: {len(rows)} trials, " + (f"up to {a.tries} grasps each" if a.method in ("checked", "outlines", "eyes") else "one try each"))
    if a.crowd:
        text += f"\n\nNeighbours: {sum(len(r.get('fell', [])) for r in rows)} fell off the table, {sum(len(r.get('shoved', [])) for r in rows)} shoved more than 2 cm, in {len(rows)} crowds of {a.crowd}; "
        text += f"room made in {sum(bool(r.get('moved')) for r in rows)}; {np.mean([r.get('arm_s', 0) for r in rows]):.0f} s of arm time per pick\n"
        text += f"picked and nothing knocked off: {sum(r['held'] and not r.get('fell') for r in rows)} of {len(rows)}"
    if a.method == "eyes":
        text += "\n\n" + seeing(rows)
    if a.versus:
        text += "\n\n" + side_by_side(rows, read_rows(Path(a.versus)), a.versus)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(f"\n{text}\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
