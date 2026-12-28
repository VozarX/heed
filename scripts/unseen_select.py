"""Diverse picking, step 1: which scanned objects make up the unseen-objects test (configs/unseen_objects.yaml).

Two questions per candidate, none of which involves HEED's own pick:
  1. does it lie still on a table in the chosen pose?   (the pose it settles in is kept)
  2. can this gripper pick it up at all, straight from above?   A free-floating Robotiq 2F-85 tries up to --tries grasps found on the exact shape, closes and lifts in physics.
     A grasp counts when it also works 4-5 mm and 5 degrees off. An object without two such grasps is no fair question and is left out.
  Scans that hold several loose things are left out too.
Candidates come from a list made by shape only (scripts/unseen_make_list.py). Run once; the result is committed.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartarm.config import REPO_ROOT  # noqa: E402
from smartarm.sim.unseen import files_of  # noqa: E402

GRIPPER = REPO_ROOT / "assets/robotiq_2f85/2f85.xml"
OPEN_MM = 81.5
# how far the pads' lower edge hangs below the pinch point, against the gap between the pads (mm, measured in this model): the fingertips swing down as they close
GAP, HANG = np.array([0, 7, 16, 26, 35, 44, 53, 61, 70, 78, 85.0]), np.array([17.7, 17.9, 17.8, 17.4, 16.6, 15.4, 13.9, 12.0, 9.8, 7.3, 4.6])


def quat_of(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def mat_of(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def vertices(path: Path) -> np.ndarray:
    return np.array([line.split()[1:4] for line in open(path, errors="ignore") if line.startswith("v ")], float)


def flush(V: np.ndarray, R: np.ndarray):
    """Rotation and shift that put the points at rest with their long side along x and the bounding box centred: (R, shift, half sizes)."""
    W = V @ R.T
    a = np.radians(np.arange(0, 180, 1.0))
    ext = np.ptp(W[:, :2] @ np.array([np.cos(a), np.sin(a)]), axis=0)
    t = a[int(ext.argmin())] - np.pi / 2                     # direction of the long side
    c, s = np.cos(-t), np.sin(-t)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    W = V @ R.T
    lo, hi = W.min(0), W.max(0)
    return R, -(lo + hi) / 2, (hi - lo) / 2


def scene(o: dict, root: Path, gripper: bool) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    if gripper:
        spec = mujoco.MjSpec()
        g = mujoco.MjSpec.from_file(str(GRIPPER))
        hand = spec.worldbody.add_body(name="hand", mocap=True)
        hand.add_site(name="mount")
        car = spec.worldbody.add_body(name="carrier")
        car.add_freejoint()
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=3.0, contype=0, conaffinity=0)
        car.gravcomp = 1.0
        site = car.add_site(name="flange")
        site.attach_body(g.body("base_mount"), "g_", "")
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="hand", name2="carrier", objtype=mujoco.mjtObj.mjOBJ_BODY, solref=[0.004, 1], solimp=[0.99, 0.999, 0.0001, 0.5, 2])
        for b in spec.bodies:
            if b.name.startswith("g_"):
                b.gravcomp = 1.0
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.5, 0.025], pos=[0, 0, -0.025])
    body = spec.worldbody.add_body(name="thing", pos=[0, 0, o["size"][2] + 0.002])
    body.add_freejoint(name="free")
    _, _, hulls = files_of(o, root)
    for i, h in enumerate(hulls):
        spec.add_mesh(name=f"h{i}", file=str(h), scale=[o["scale"]] * 3, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
        body.add_geom(name=f"thing{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"h{i}", mass=o["mass"] * o["hull_share"][i], friction=[0.8, 0.01, 0.001], pos=o["rest_shift"], quat=o["rest_quat"])
    m = spec.compile()
    return m, mujoco.MjData(m)


def height_map(P: np.ndarray, cell: float = 0.002):
    """Top surface over the table on a 2 mm grid from a dense point cloud (table frame): (heights, x0, y0)."""
    lo = P[:, :2].min(0) - 0.07
    n = np.ceil((P[:, :2].max(0) + 0.07 - lo) / cell).astype(int) + 1
    H = np.zeros(n)
    ij = ((P[:, :2] - lo) / cell).round().astype(int)
    np.maximum.at(H, (ij[:, 0], ij[:, 1]), P[:, 2])
    return H, lo, cell


def grasps(P: np.ndarray, com: np.ndarray, n: int, rng) -> list[tuple]:
    """Straight-down pinches on the exact shape: (x, y, height of the pads' lower edge once closed, jaw direction, width, score). The fingers must have room beside the part they close on."""
    from scipy.ndimage import map_coordinates
    H, lo, cell = height_map(P)
    top = P[:, 2].max()
    pts = P[rng.choice(len(P), min(900, len(P)), replace=False)]
    s = np.arange(-0.100, 0.1001, 0.002)                     # along the jaws
    across = np.array([-0.010, -0.005, 0, 0.005, 0.010])     # over the pad's width
    out = []
    for x, y, zt in pts:
        for az in rng.choice(np.radians(np.arange(0, 180, 15)), 3, replace=False):
            c, si = np.cos(az), np.sin(az)
            X = x + s[None] * c - across[:, None] * si
            Y = y + s[None] * si + across[:, None] * c
            prof = map_coordinates(H, [(X - lo[0]) / cell, (Y - lo[1]) / cell], order=0, mode="constant").max(0)
            for z in {max(0.001, zt - 0.015), max(0.001, zt - 0.03), max(0.001, zt / 2 - 0.008)}:
                body = prof > z + 0.0015
                mid = len(s) // 2
                if not body[mid]:
                    near = np.nonzero(body)[0]
                    if not len(near) or abs(s[near]).min() > 0.02:
                        continue
                    mid = near[abs(s[near]).argmin()]
                a = b = mid
                while a > 0 and body[a - 1]:
                    a -= 1
                while b < len(s) - 1 and body[b + 1]:
                    b += 1
                if a == 0 or b == len(s) - 1:
                    continue                                 # goes on beyond what was measured
                w = s[b] - s[a]
                centre = (s[a] + s[b]) / 2
                if w > 0.070:
                    continue
                half = OPEN_MM / 2000
                fingers = (abs(s - centre) > half - 0.004) & (abs(s - centre) < half + 0.010)      # where the open fingers go down
                if (prof[fingers] > z - 0.001).any() and (prof[fingers] > 0.001).any():
                    continue
                cx, cy = x + centre * c, y + centre * si
                off = float(np.hypot(cx - com[0], cy - com[1]))
                bite = min(prof[a:b + 1].max() - z, 0.03)
                out.append((cx, cy, z, az, w, bite * 20 - off * 8 - 2 * max(0, w - 0.055) * 20 - (0.3 if prof[a:b + 1].max() < top * 0.3 else 0)))
    out.sort(key=lambda g: -g[5])
    pick: list[tuple] = []
    for g in out:                                             # different grasps first, not fifty copies of the best one
        if all(np.hypot(g[0] - q[0], g[1] - q[1]) > 0.008 or abs((g[3] - q[3] + np.pi / 2) % np.pi - np.pi / 2) > 0.3 or abs(g[2] - q[2]) > 0.006 for q in pick):
            pick.append(g)
        if len(pick) >= n:
            break
    return pick


def try_grasp(m, d, g, rest_z: float) -> bool:
    """Down, close, lift 12 cm, hold: does the object come along?"""
    x, y, low, az, w, _ = g
    z = low + float(np.interp(1000 * w, GAP, HANG)) / 1000
    mujoco.mj_resetData(m, d)
    site = m.site("g_pinch").id
    c, si = np.cos(az), np.sin(az)
    R = np.array([[c, si, 0], [si, -c, 0], [0, 0, -1.0]])     # fingers down (z), closing along x = the jaw direction
    car = m.body("carrier").id
    adr = m.jnt_qposadr[m.body_jntadr[car]]
    mujoco.mj_forward(m, d)
    tip = d.xmat[car].reshape(3, 3).T @ (d.site_xpos[site] - d.xpos[car])

    def put(h):
        p = np.array([x, y, h]) - R @ tip
        d.mocap_pos[0], d.mocap_quat[0] = p, quat_of(R)
        return p
    p = put(z + 0.04)
    d.qpos[adr:adr + 3], d.qpos[adr + 3:adr + 7] = p, d.mocap_quat[0]
    d.ctrl[:] = 0
    mujoco.mj_forward(m, d)
    body = m.body("thing").id
    smooth = lambda t: (lambda u: u * u * (3 - 2 * u))(min(1.0, max(0.0, t)))  # noqa: E731
    for k in range(260):
        put(z + 0.04 * (1 - smooth(k / 200)))
        mujoco.mj_step(m, d)
    for c in d.contact[: d.ncon]:                             # the open fingers must go down beside it, not into it
        pair = {m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name}
        if "thing" in pair and any(b.startswith("g_") for b in pair) and c.dist < -0.001:
            return False
    for k in range(350):
        d.ctrl[:] = 255 * min(1, k / 250)
        mujoco.mj_step(m, d)
    for k in range(450):
        put(z + 0.12 * smooth(k / 350))
        mujoco.mj_step(m, d)
    touching = any({m.geom(c.geom1).name, m.geom(c.geom2).name} & {"table"} for c in d.contact[: d.ncon])
    return bool(d.subtree_com[body][2] > rest_z + 0.05 and not touching)      # it may hang tilted, as a hammer does


def loose_parts(P: np.ndarray, gap: float = 0.004) -> float:
    """Share of the surface that is NOT connected to the largest piece: a set of toys scanned together is several things, not one object."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(P).query_pairs(gap, output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P))), directed=False)
    return 1 - np.bincount(lab).max() / len(P) if n > 1 else 0.0


def check(job) -> dict:
    c, root, tries = job
    rng = np.random.default_rng(sum(map(ord, c["name"])))
    o = dict(name=c["name"], source_name=c["name"], src=c["src"], scale=c["scale"], mass=c["mass"], shape_class=c["cls"])
    try:
        import trimesh
        look, _, hulls = files_of(o, root)
        vol = np.array([max(trimesh.convex.convex_hull(trimesh.load(h, process=False).vertices).volume, 1e-12) for h in hulls])
        o["hull_share"] = (vol / vol.sum()).tolist()
        V = vertices(look) * o["scale"]
        scan = trimesh.load(look, process=False, force="mesh")
        S = np.asarray(trimesh.sample.sample_surface(scan, 30000, seed=0)[0])
        apart = loose_parts(S * (0.25 / np.ptp(S, axis=0).max()), 0.012)          # at a common size of 25 cm
        if apart > 0.04:
            return dict(o, ok=False, why=f"several loose things in one scan ({apart:.0%} apart)")
        R, shift, half = flush(V, np.array(c["T"])[:3, :3])
        o.update(rest_quat=quat_of(R).tolist(), rest_shift=shift.tolist(), size=half.tolist())
        m, d = scene(o, root, False)
        for _ in range(1000):
            mujoco.mj_step(m, d)
        if np.abs(d.qvel).max() > 0.2 or np.hypot(*d.qpos[:2]) > 0.3:
            return dict(o, ok=False, why="does not come to rest")
        R2, shift2, half2 = flush(V, mat_of(d.qpos[3:7]) @ R)
        o.update(rest_quat=quat_of(R2).tolist(), rest_shift=shift2.tolist(), size=half2.tolist())
        if 2 * half2[2] < 0.005 or 2 * max(half2[:2]) > 0.36:
            return dict(o, ok=False, why="too thin or too long once at rest")
        parts = [trimesh.convex.convex_hull(trimesh.load(h, process=False).vertices) for h in hulls]        # what the physics touches, not the finer scan
        P = np.concatenate([np.asarray(trimesh.sample.sample_surface(q, 60000 // len(parts), seed=0)[0]) for q in parts]) * o["scale"] @ R2.T + shift2 + [0, 0, half2[2]]
        com = (np.sum([q.center_mass * v for q, v in zip(parts, o["hull_share"])], axis=0) * o["scale"] @ R2.T + shift2)[:2]
        gs = grasps(P, com, tries, rng)
        m, d = scene(o, root, True)
        good, n = [], 0
        for g in gs:
            n += 1
            # a real grasp also survives a few millimetres and degrees of error; a corner pinched by luck does not
            if all(try_grasp(m, d, (g[0] + dx, g[1] + dy, g[2], g[3] + da, *g[4:]), half2[2]) for dx, dy, da in ((0, 0, 0), (0.004, -0.002, 0.09), (-0.003, 0.004, -0.09))):
                good.append([round(float(v), 4) for v in g[:5]])
                if len(good) >= 2:
                    break
        return dict(o, ok=len(good) >= 2, tried=n, found=len(gs), good=good, why="" if len(good) >= 2 else "no grasp from above lifts it reliably")
    except Exception as e:  # noqa: BLE001
        return dict(o, ok=False, why=f"{type(e).__name__}: {e}"[:200])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    C = json.load(open(a.candidates))
    done = [json.loads(v) for v in open(a.out)] if Path(a.out).exists() else []
    have = {r["name"] for r in done}
    jobs = [(c, Path(a.root), a.tries) for c in C if c["name"] not in have and (not a.only or c["name"] in a.only)]
    with Pool(a.jobs) as pool, open(a.out, "a") as f:
        for r in pool.imap_unordered(check, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['name'][:40]:41s} {r['shape_class']:9s} {'ok ' if r['ok'] else 'OUT'} {r.get('tried', 0):3d} tried  {' x '.join(f'{200 * v:.1f}' for v in r.get('size', []))} cm  {1000 * r['mass']:.0f} g  {r['why']}", flush=True)


if __name__ == "__main__":
    main()
