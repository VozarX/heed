"""How exact must the camera calibration be? (checklist 5.5a) HEED picks practice objects while it believes the camera is a little off from where it really hangs.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 scripts/calib_test.py --out results/calib            (--part k/6 for several windows)
    python3 scripts/calib_test.py --out results/calib --report

Three errors, one at a time, each trial in its own fixed direction:
    shift   the camera hangs this many mm to the side of where HEED believes it is
    tilt    it looks this many degrees askew: 1 degree is 14 mm on the table, 0.8 m below
    table   the table is this many mm higher (+) or lower (-) than the arm believes
Everything else as in final_test.py's `heed_cam` (the simulator tells no positions), with the simulator in the place of DeepSeek and SAM 2 (--stub there), on practice objects only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_test as F  # noqa: E402
import unseen_test as U  # noqa: E402
from smartarm.skills import depth_grasp as D  # noqa: E402
from smartarm.stats import wilson  # noqa: E402

CONDITIONS = ["none 0", "shift 2", "shift 5", "shift 10", "shift 15", "tilt 0.25", "tilt 0.5", "tilt 1", "table 2", "table 5", "table -2", "table -5"]


def turn(axis: np.ndarray, a: float) -> np.ndarray:
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def miscalibrate(world, kind: str, size: float, rng) -> None:
    """From now on `world.camera_pose` gives what a wrong calibration would say. The pictures stay true."""
    true, a = world.camera_pose, rng.uniform(0, 2 * math.pi)
    u = np.array([math.cos(a), math.sin(a), 0.0])

    def believed(camera):
        pos, rot = true(camera)
        if camera == "overhead" and kind == "shift":
            pos = pos + u * size / 1000
        if camera == "overhead" and kind == "tilt":
            rot = turn(u, math.radians(size)) @ rot
        return pos, rot
    world.camera_pose = believed


_estimate = D.DepthGraspFinder.estimate


def wrong_table(mm: float) -> None:
    """The table is mm higher than believed: every grasp is that much too low."""
    def estimate(self, name, g):
        e = _estimate(self, name, g)
        return replace(e, position=e.position - np.array([0, 0, mm / 1000]), grasp_z=e.grasp_z - mm / 1000)
    D.DepthGraspFinder.estimate = estimate


def rows_of(out: Path) -> dict:
    rows = {}
    for f in sorted(out.glob("trials*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
                rows[(r["condition"], r["target"], r["trial"])] = r
            except (ValueError, KeyError):
                continue
    return rows


def report(rows: dict) -> str:
    conds = [c for c in CONDITIONS + sorted({k[0] for k in rows} - set(CONDITIONS)) if any(k[0] == c for k in rows)]
    keys = set.intersection(*[{k[1:] for k in rows if k[0] == c} for c in conds])
    out = [f"Calibration errors, practice objects: {len(keys)} trials, each with every error", "", "| error | picked up | 95% range | first try | thinks it holds it, but does not | small, thin | others |", "|---|---|---|---|---|---|---|"]
    for c in conds:
        rs = [rows[(c, *k)] for k in keys]
        n, k = len(rs), sum(r["held"] for r in rs)
        lo, hi = wilson(k, n)
        part = lambda f: "%d of %d" % (sum(r["held"] for r in rs if f(r)), sum(1 for r in rs if f(r)))  # noqa: E731
        fine = lambda r: r["shape_class"] in ("small", "thin")  # noqa: E731
        kind, size = c.split()
        name = "none" if kind == "none" else f"{kind} {size}" + (" deg" if kind == "tilt" else " mm")
        out.append(f"| {name} | {k} of {n} ({100 * k / n:.0f}%) | {100 * lo:.0f}-{100 * hi:.0f}% | {sum(r['held'] and r['tries'] == 1 for r in rs)} | {sum(r['said'] and not r['held'] for r in rs)} "
                   f"| {part(fine)} | {part(lambda r: not fine(r))} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--sample", type=int, default=40)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--out", default="results/calib")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--minutes", type=float, default=1e9, help="stop starting new trials after this long")
    a = ap.parse_args()
    out, t0 = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    if not a.report:
        objects = U.load_list()
        pool = U.sample([(o, t) for o in objects if o["split"] == "dev" for t in range(2)], a.sample)
        k, n = map(int, a.part.split("/"))
        done = rows_of(out)
        log = out / ("trials.jsonl" if n == 1 else f"trials.{k}of{n}.jsonl")
        for cond in a.conditions.split(","):
            kind, size = cond.split()
            wrong_table(float(size) if kind == "table" else 0.0)
            for i, (o, trial) in list(enumerate(pool))[k - 1::n]:
                if (cond, o["name"], trial) in done or time.time() - t0 > 60 * a.minutes:
                    continue
                scene = F.set_table(o, trial, objects, 0)
                if scene is None:
                    continue
                arm, target, _ = scene
                w = arm.world
                miscalibrate(w, kind, float(size), np.random.default_rng([i, 55]))
                z0 = float(w.object_poses()[target].position[2])
                try:
                    res = F.pick(arm, target, "heed_cam", F.make_eyes(w, True, out / "looks"))
                except (ImportError, NameError, AttributeError):
                    raise
                except Exception as e:  # noqa: BLE001
                    res = dict(said=False, code="CRASH", tries=1, note=f"{type(e).__name__}: {e}"[:160])
                ok, _ = U.held(arm, target, z0)
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(condition=cond, target=target, trial=trial, shape_class=o["shape_class"], held=ok, **res)) + "\n")
                U.close(arm)
                print(f"{cond:10s} {target[:36]:37s} {'PICKED' if ok else 'no'} {res['code']}", flush=True)
    text = report(rows_of(out))
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
