"""The final comparison: how good is HEED at picking up things it has never seen, next to the script it started from and a ready-made grasp network?

In WSL, from the project folder (DeepSeek key in .env; the outlines of a scene are asked for once and kept, so the three methods see exactly the same):
    1. practice objects first, to see that everything runs:
       xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 scripts/final_test.py --split dev --sample 4 --out results/final/try
    2. the 100 final objects, two places each:
       for k in 1 2 3 4 5 6; do xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 scripts/final_test.py --part $k/6 > /tmp/final$k.log 2>&1 & sleep 3; done; wait
       python3 scripts/final_test.py --report

The same for all three: scene, object, place, a RealSense's errors in the depth (sim/realsense.py, camera 0.8 m up), outlines from DeepSeek and SAM 2, repair of the depth,
arm, speed, and the simulator's verdict. Only the way to the grasp differs:
    script   as it was on Dec 27: the object is one box, held across its narrow side in the middle. One try, no check.
    net_cam  GR-ConvNet v3 (IROS 2020) with its published weights says where and at which angle; three tries with HEED's grip check
    heed_cam HEED as it is: its own grasp finder and grip check, three tries, makes room when neighbours are in the way
Both see the object only through the camera; `truth_reads` in each row counts how often the pick asked the simulator for a true position (must be 0).
`net` and `heed` are the first runs of Dec 29. There, HEED's check "is it still on the table?" and its fallback to the old script read the TRUE position, and the network
had no such check: not a fair comparison, found the same evening by the calibration test. The second run also does without the simulator's "would the fingers hit
a neighbour?", which all three had. Nothing else was changed.
WHICH object is meant comes from the simulator. Written before the first run on the final objects: HEED is better than another method if more trials are won only by HEED
than only by the other and a sign test on those gives p < 0.05. After this run nothing is tuned on these objects any more.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import unseen_test as U  # noqa: E402
from smartarm.stats import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("script", "net_cam", "heed_cam")
OLD = ("net", "heed")            # the first runs of Dec 29, kept for the record
TITLE = {"script": "Old script", "net": "Grasp network, first run (weaker grip check)", "heed": "HEED, first run (helped by true positions)", "net_cam": "Grasp network (GR-ConvNet)", "heed_cam": "HEED"}
CAMERA = 0.8
FROZEN = ("smartarm/skills/depth_grasp.py", "smartarm/skills/make_room.py", "smartarm/skills/classical.py", "smartarm/perception/discovery.py",
          "smartarm/perception/outlines.py", "smartarm/perception/eyes.py", "smartarm/sim/realsense.py", "configs/arms/ur5e.yaml")
NET = dict(model="grconvnet3_jacquard", side=0.45, reach=0.040)         # the best of 9 settings on 30 practice trials, chosen before any result on the final objects was read


def code_version(method: str) -> str:
    """Changes when any file that decides a pick changes: the report warns when results of different versions are mixed."""
    h = hashlib.sha1()
    for f in FROZEN + (("smartarm/skills/grasp_net.py",) if method.startswith("net") else ()):
        h.update((ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


class SavedEyes:
    """DeepSeek and SAM 2, asked once for each picture: the answer is kept in a folder and used by all three methods."""
    slow, instances = True, True

    def __init__(self, eyes, folder: Path):
        self.eyes, self.folder, self.asked, self.cost, self.looks = eyes, folder, 0, 0.0, 0

    def __call__(self, rgb, height, ignore):
        self.looks += 1
        f = self.folder / (hashlib.sha1(rgb.tobytes() + np.packbits(ignore).tobytes()).hexdigest()[:20] + ".npz")
        if f.exists():
            try:
                return [m.astype(bool) for m in np.load(f)["masks"]]
            except Exception:  # noqa: BLE001      cut off while it was written: ask again
                pass
        masks = self.eyes(rgb, height, ignore)
        self.asked += 1
        self.cost += self.eyes.log[-1]["cost"]
        self.folder.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part.npz")
        np.savez_compressed(part, masks=np.array(masks, bool).reshape(-1, *rgb.shape[:2]), names=np.array([n for n, _, _ in self.eyes.named], str))
        part.replace(f)
        return masks


def make_eyes(world, stub: bool, folder: Path) -> SavedEyes:
    from smartarm.perception.eyes import Eyes
    if stub:
        from smartarm.perception.eyes_stub import SimTracer, SimVision
        return SavedEyes(Eyes(SimVision(world), SimTracer(world)), folder)
    if not U.CLIENT:
        import torch
        from smartarm.llm.client import LLMClient
        from smartarm.perception.openvocab import HFBackend
        torch.set_num_threads(2)
        U.CLIENT.append(LLMClient.from_config())
        U.TRACER.append(HFBackend(owl=None))
    return SavedEyes(Eyes(U.CLIENT[0], U.TRACER[0], sharp=lambda: world.render_sharp("overhead")), folder)


class Seen:
    """Where the camera sees an object now (None: not on the table). The simulator only says which of the outlines is the one with this name."""

    def __init__(self, world, loc):
        self.world, self.loc = world, loc

    def __call__(self, name: str):
        from smartarm.perception.locator import estimate_from_candidate
        _, _, disc = self.loc._discover()
        c = U.by_outline(self.world, self.loc, name, [0.0])
        return None if c is None else estimate_from_candidate(name, c, disc.plane)


def pick_by_camera(arm, target: str, net: bool, eyes, real) -> dict:
    from smartarm.perception import GenericLocator
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    from smartarm.skills.depth_grasp import CheckedPick
    w = arm.world
    loc = GenericLocator(w, outliner=eyes, real_depth=real, use_reference=False)
    seen = Seen(w, loc)
    sk = ClassicalSkills(arm, locate=ShapeTruth(w), plan_locate=seen, scanner=loc, perception_only=True, depth_pick=True)      # perception_only counts what is asked of ShapeTruth
    sk._pad_collision = lambda *a, **k: ""                  # would the fingers hit a neighbour? asked of the true scene; HEED's grasp finder checks that itself in the depth picture
    sk.recover({})
    if net:
        from smartarm.skills.grasp_net import NetGraspFinder
        sk.cramped_ok = True

        def outline(name):
            frame, _, disc = loc._discover()
            c = U.by_outline(w, loc, name, [0.0])
            return None if c is None else (c.mask, frame, disc)

        def on_table(name):                                 # as in ClassicalSkills._pick_by_depth
            e = seen(name)
            return e is not None and e.position[2] < e.resting_z + 0.03
        sk.scanner = None
        cp = CheckedPick(sk, outline, on_table=on_table)
        cp.finder = NetGraspFinder(**NET)
        cp.finder.skills = sk
        r = cp.pick(target, lambda: loc._discover(True)[::2])
        return dict(said=r["said"], code=r["why"], tries=r["tries"], log=cp.log, truth_reads=sk.truth_reads)
    return dict(heed_steps(sk, target), truth_reads=sk.truth_reads)


def pick(arm, target: str, method: str, eyes) -> dict:
    from smartarm.perception import GenericLocator
    from smartarm.perception.locator import estimate_from_candidate
    from smartarm.sim.realsense import RealDepth
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    from smartarm.skills.depth_grasp import CheckedPick
    w = arm.world
    real = RealDepth(sum(map(ord, target)) + int(1000 * abs(w.object_poses()[target].position[0])))
    if method.endswith("_cam"):
        return pick_by_camera(arm, target, method == "net_cam", eyes, real)
    loc, best = GenericLocator(w, outliner=eyes, real_depth=real), [0.0]

    def locate(name):
        frame, _, disc = loc._discover()
        c = U.by_outline(w, loc, name, best)
        return None if c is None else (c, frame, disc)

    if method == "script":
        def place(name):
            seen = locate(name)
            return None if seen is None else estimate_from_candidate(name, seen[0], seen[2].plane)
        sk = ClassicalSkills(arm, locate=ShapeTruth(w), plan_locate=place, depth_pick=False)
        sk.recover({})
        r = sk.pick({"object": target})
        return dict(said=bool(r.succeeded), code="" if r.succeeded else r.failure_code.value, tries=1, outline_iou=round(best[0], 2))
    if method == "net":
        from smartarm.skills.grasp_net import NetGraspFinder
        sk = ClassicalSkills(arm, locate=ShapeTruth(w), depth_pick=False)
        sk.cramped_ok = True
        sk.recover({})

        def outline(name):
            seen = locate(name)
            return None if seen is None else (seen[0].mask, seen[1], seen[2])
        cp = CheckedPick(sk, outline)
        cp.finder = NetGraspFinder(**NET)
        cp.finder.skills = sk
        r = cp.pick(target, lambda: loc._discover(True)[::2])
        return dict(said=r["said"], code=r["why"], tries=r["tries"], outline_iou=round(best[0], 2), log=cp.log)
    sk = ClassicalSkills(arm, locate=ShapeTruth(w), depth_pick=True)
    sk.outliner, sk.real_depth = eyes, real
    sk.recover({})                                  # as the others: the arm stands exactly the same in the first picture, so they share its outlines
    return heed_steps(sk, target)


def heed_steps(sk, target: str) -> dict:
    """What the Executive does: pick, and when that says the neighbours leave no room, make_room and pick again."""
    steps, moved, tries = [], [], 0
    for _ in range(3):
        r = sk.pick({"object": target})
        tries += int(sk.last_depth.get("tries", 0)) or 1
        by_script = not sk.last_depth.get("log")
        steps.append("pick" if r.succeeded else f"pick {r.failure_code.value}")
        if r.succeeded or r.failure_code.value != "COLLISION":
            break
        m = sk.make_room({"object": target})
        moved += [k[12:-1] for k in m.post if k.startswith("moved_aside(")]
        steps.append("make_room" + ("" if m.succeeded else f" failed: {m.visual_diff[:100]}"))
        if not m.succeeded:
            break
    return dict(said=bool(r.succeeded), code="" if r.succeeded else r.failure_code.value, tries=tries, steps=steps, moved=moved, by_script=by_script)


def set_table(o: dict, trial: int, objects: list, crowd: int):
    """The scene of one trial, always the same: (arm, target, others) or None."""
    seed = 40_000 + 100 * trial + sum(map(ord, o["name"])) % 97
    for attempt in range(8):
        cfg, target, others = U.unseen_config(o["name"], seed + 1000 * attempt, distractors=crowd or (2 if attempt < 5 else 1), objects=objects)
        cfg["sim"]["cameras"]["overhead"].update(pos=[0.45, 0.0, CAMERA], fovy=2 * math.degrees(math.atan(240 / 613)))
        arm = None
        try:
            arm = U.SimArm(cfg=cfg)
            arm.world.reset(seed + 1000 * attempt, [target, *others])
        except RuntimeError:
            if arm is not None:
                U.close(arm)
            continue
        if crowd:
            U.crowd_in(arm, target, others, seed)
        arm.stop()
        return arm, target, others
    return None


# ---- the report ------------------------------------------------------------------------------------------------------------------------------------
def read_rows(out: Path) -> dict:
    rows = {}
    for f in sorted(out.glob("trials*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
                rows[(r["method"], r["target"], r["trial"])] = r
            except (ValueError, KeyError, TypeError):
                continue
    return rows


def sign_test(a: int, b: int) -> float:
    """Two-sided: how likely is a split at least this uneven when both methods are equally good?"""
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def report(rows: dict, title: str) -> str:
    keys = {(t, k) for _, t, k in rows}
    have = [m for m in ("script", "net", "heed", "net_cam", "heed_cam") if any(k[0] == m for k in rows)]
    keys = sorted(k for k in keys if all((m, *k) in rows for m in have))
    R = {m: [rows[(m, *k)] for k in keys] for m in have}
    if not keys:
        return "Nothing to compare yet."

    def cell(rs):
        k, n = sum(r["held"] for r in rs), len(rs)
        return f"{k} of {n} ({100 * k / n:.0f}%)" if n else "-"
    out = [f"{title}: {len(keys)} trials with {len({t for t, _ in keys})} objects, each done by every method", "", "| | picked up | 95% range | right at the first try | says it holds it, but does not |", "|---|---|---|---|---|"]
    for m in have:
        rs = R[m]
        lo, hi = wilson(sum(r["held"] for r in rs), len(rs))
        out.append(f"| {TITLE[m]} | {cell(rs)} | {100 * lo:.0f}-{100 * hi:.0f}% | {sum(r['held'] and r['tries'] == 1 for r in rs)} | {sum(r['said'] and not r['held'] for r in rs)} |")
    out += ["", "| shape | " + " | ".join(TITLE[m] for m in have) + " |", "|---|" + "---|" * len(have)]
    for c in U.CLASSES:
        if any(r["shape_class"] == c for r in R[have[0]]):
            out.append(f"| {c} | " + " | ".join(cell([r for r in R[m] if r["shape_class"] == c]) for m in have) + " |")
    best = "heed_cam" if "heed_cam" in have else "heed"
    if best in have:
        out.append("")
        for m in [m for m in have if not m.startswith("heed")]:
            a = sum(h["held"] and not o["held"] for h, o in zip(R[best], R[m]))
            b = sum(o["held"] and not h["held"] for h, o in zip(R[best], R[m]))
            p = sign_test(a, b)
            verdict = "a real difference" if p < 0.05 else "could be chance"
            out.append(f"{TITLE[best]} against {TITLE[m]}: {a} trials won only by HEED, {b} only by the other; p = {p:.2g}: {verdict}")
        out += ["", "HEED's failures: " + (", ".join(f"{r['target']} ({r['code'] or 'dropped'})" for r in R[best] if not r["held"]) or "none")]
        moved = sum(bool(r.get("moved")) for r in R[best])
        if moved:
            out.append(f"HEED made room in {moved} trials, {sum(bool(r.get('moved')) and r['held'] for r in R[best])} of them picked")
    if any("fell" in r for r in R[have[0]]):
        out.append("Neighbours knocked off the table: " + ", ".join(f"{TITLE[m]} {sum(len(r.get('fell', [])) for r in R[m])}" for m in have))
    for m in have:
        versions = sorted({r["version"] for r in R[m]})
        if len(versions) > 1:
            out += ["", f"WARNING: {TITLE[m]}: results of {len(versions)} different versions of the code are mixed here ({', '.join(versions)})."]
    reads = sum(r.get("truth_reads", 0) for m in have if m.endswith("_cam") for r in R[m])
    if any(m.endswith("_cam") for m in have):
        out += ["", f"true positions read during the picks: {reads}"]
    cost = sum(r["cost"] for r in rows.values())
    out += ["", f"DeepSeek: {sum(r['asked'] for r in rows.values())} looks, {cost:.3f} USD"]
    crash = [r for r in rows.values() if r["code"] == "CRASH"]
    if crash:
        out.append(f"CRASHES: {len(crash)}, for example {crash[0]['method']} {crash[0]['target']}: {crash[0].get('note', '')}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--methods", default=",".join(m for m in METHODS if not m.startswith("net") or (ROOT / "smartarm/skills/grasp_net.py").exists()))
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--crowd", type=int, default=0, help="this many neighbours about 1 cm around the target")
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--out", default="")
    ap.add_argument("--stub", action="store_true", help="practice only: the simulator plays DeepSeek and SAM 2")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.stub and a.split == "test":
        raise SystemExit("the final objects are only for the real chain")
    out = Path(a.out or f"results/final/{a.split}{f'_crowd{a.crowd}' if a.crowd else ''}")
    out.mkdir(parents=True, exist_ok=True)
    if not a.report:
        objects = U.load_list()
        version = {m: code_version(m) for m in a.methods.split(",")}
        pool = [(o, t) for o in objects if o["split"] == a.split for t in range(a.trials)]
        k, n = map(int, a.part.split("/"))
        todo, done = (U.sample(pool, a.sample) if a.sample else pool)[k - 1::n], read_rows(out)
        log = out / ("trials.jsonl" if a.part == "1/1" else f"trials.{k}of{n}.jsonl")
        for o, trial in todo:
            for method in a.methods.split(","):
                if (method, o["name"], trial) in done:
                    continue
                scene = set_table(o, trial, objects, a.crowd)
                if scene is None:
                    print(f"{o['name']}: no place on the table", flush=True)
                    break
                arm, target, others = scene
                w, t0 = arm.world, time.time()
                eyes = make_eyes(w, a.stub, out / "looks")
                z0, c0 = float(w.object_poses()[target].position[2]), float(w.data.time)
                try:
                    res = pick(arm, target, method, eyes)
                except Exception as e:  # noqa: BLE001
                    if type(e).__name__ == "LLMError":
                        U.close(arm)
                        if getattr(e, "status", None) in (401, 402, 403):
                            raise
                        print(f"{o['name']}: no answer from DeepSeek ({e}); run the same command again to fill it in", flush=True)
                        continue
                    if isinstance(e, (ImportError, NameError, AttributeError, FileNotFoundError)):
                        raise
                    res = dict(said=False, code="CRASH", tries=1, note=f"{type(e).__name__}: {e}"[:160])
                arm_s = round(float(w.data.time) - c0)
                ok, lift = U.held(arm, target, z0)
                if a.crowd:
                    res["fell"] = [n for n in others if w.object_poses()[n].position[2] < -0.02]
                row = dict(method=method, target=target, trial=trial, shape_class=o["shape_class"], held=ok, lift_m=round(lift, 3), arm_s=arm_s, seconds=round(time.time() - t0, 1), asked=eyes.asked,
                           cost=round(eyes.cost, 5), version=version[method], stub=a.stub, **res)
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                U.close(arm)
                print(f"{target[:38]:39s} {method:7s} {'PICKED' if ok else 'no    '} {res['code'] or ('' if ok else 'DROPPED'):14s} {row['seconds']:.0f}s", flush=True)
    text = report(read_rows(out), f"{'Final' if a.split == 'test' else 'Practice'} objects" + (f", {a.crowd} close neighbours" if a.crowd else ""))
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
