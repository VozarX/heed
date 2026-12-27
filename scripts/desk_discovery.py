"""Row 5.5, before the arm: find objects from depth in real D435i frames of any flat table.

Same steps as smartarm/perception/discovery.py (table plane, height map, clusters), adapted to what the first real frames showed: a curved table fit,
smoothing, two height thresholds and a work area. What works here goes back into discovery.py for the real camera.

Run it on Windows (the camera is plugged into Windows), from the project folder:
    pip install pyrealsense2 numpy scipy pillow
    python scripts/desk_discovery.py --name empty          # nothing on the table: how noisy and how flat is the depth?
    python scripts/desk_discovery.py --name objects        # put things on it
    python scripts/desk_discovery.py --from-file camera_desk/objects.npz      # the same saved frame again, no camera needed

Thin things (pen, paper) give only a few depth hits. --sam lets SAM2 trace the whole object in the colour image from each hit. SAM2 is installed
in WSL, the camera is on Windows, so capture on Windows, then in WSL:
    python3 scripts/desk_discovery.py --from-file camera_desk/objects.npz --region 40 0 540 480 --sam

Camera above the table, 0.4-0.9 m away, looking down (a tilt is fine). There is no robot yet, so the world frame comes from the table itself:
the fitted table plane is z = 0, the origin is below the camera, x is image-right. Positions are relative to that, not to a robot base.

Writes to --out: <name>.png (colour + depth, each found object outlined and numbered), <name>.json, <name>.npz (raw frame, for --from-file).
Check with a ruler: each object's length x width x height, and the centre-to-centre distances between objects.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "smartarm.perception" not in sys.modules:      # skip the package's __init__: it imports the skills and MuJoCo, which Windows does not have
    pkg = types.ModuleType("smartarm.perception")
    pkg.__path__ = [str(ROOT / "smartarm" / "perception")]
    sys.modules["smartarm.perception"] = pkg
discovery = importlib.import_module("smartarm.perception.discovery")
geometry = importlib.import_module("smartarm.perception.geometry")
from smartarm.hardware.base import CameraFrame  # noqa: E402


def capture(n: int):
    """Median of n aligned depth frames (0 where most frames have no depth), the last colour image, K, the per-pixel depth noise (std, m), and the same
    colour view at 1440x1080 (2.25 times sharper, for the planner). Everything else works on the 640x480 view, as before."""
    import pyrealsense2 as rs
    from PIL import Image
    for size in ((1920, 1080), (640, 480)):
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)       # the D435's best depth mode
        cfg.enable_stream(rs.stream.color, *size, rs.format.rgb8, 30)
        try:
            prof = pipe.start(cfg)
            pipe.wait_for_frames(10000)
            break
        except RuntimeError as err:
            print(f"colour {size[0]}x{size[1]} did not work ({err})" + (", using 640x480" if size[0] > 640 else ""))
            try:
                pipe.stop()
            except RuntimeError:
                pass
            if size[0] == 640:
                raise
    full = size[0] == 1920
    # the 640x480 mode shows the middle 1440x1080 of the full picture, shrunk 2.25 times; rows/cols: the full-picture pixel at the middle of each small one
    rows, cols = ((np.arange(480) + 0.5) * 2.25).astype(int), 240 + ((np.arange(640) + 0.5) * 2.25).astype(int)
    try:
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(45):                       # auto-exposure
            pipe.wait_for_frames(10000)
        stack = []
        for _ in range(n):
            f = align.process(pipe.wait_for_frames(10000))
            dep = np.asanyarray(f.get_depth_frame().get_data())
            stack.append((dep[np.ix_(rows, cols)] if full else dep).astype(np.float32) * scale)
            rgb = np.asanyarray(f.get_color_frame().get_data()).copy()
        i = f.get_color_frame().profile.as_video_stream_profile().intrinsics
    finally:
        pipe.stop()
    K, sharp = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]]), None
    if full:
        sharp = rgb[:, 240:1680].copy()
        rgb = np.asarray(Image.fromarray(sharp).resize((640, 480), Image.BOX))
        K = np.array([[i.fx / 2.25, 0, (i.ppx - 240 + 0.5) / 2.25 - 0.5], [0, i.fy / 2.25, (i.ppy + 0.5) / 2.25 - 0.5], [0, 0, 1.0]])
    s = np.stack(stack)
    s[s == 0] = np.nan
    seen = np.isfinite(s).mean(0) >= 0.5
    depth, noise = np.zeros(s.shape[1:], np.float32), np.full(s.shape[1:], np.nan, np.float32)
    depth[seen], noise[seen] = np.nanmedian(s[:, seen], axis=0), np.nanstd(s[:, seen], axis=0)
    return rgb, depth, K, noise, sharp


def table_pose(frame: CameraFrame):
    """Camera pose in a frame whose z = 0 is the table."""
    P = discovery.world_points(frame, np.zeros(3), np.eye(3))              # camera frame: x right, y up, looking along -z
    n, d = discovery.fit_plane(P.reshape(-1, 3), tol=0.004)
    x = np.array([1.0, 0, 0]) - n[0] * n
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(n, x), n])                                 # rows: table axes in the camera frame = camera -> table rotation
    return np.array([0.0, 0.0, d]), rot


def height_map(h: np.ndarray, blur: float = 2.0) -> np.ndarray:
    """Height above the table with the table's slow bow removed. On the first real frames (Dec 26, 0.58 m) the flat table read as a surface
    bowed by about +-4 mm, so a flat plane alone leaves 6-10 mm things (a notebook) in pieces. Fits a quadratic surface to the table pixels,
    dropping whatever sticks out of it, then smooths over a few pixels."""
    from scipy import ndimage
    v, u = np.mgrid[-1:1:h.shape[0] * 1j, -1:1:h.shape[1] * 1j]
    B = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
    ok, r = np.isfinite(h) & (np.abs(h) < 0.012), h
    for tol in (0.008, 0.005, 0.004, 0.004, 0.004):
        r = h - B @ np.linalg.lstsq(B[ok], h[ok], rcond=None)[0]
        ok = np.isfinite(h) & (np.abs(r) < tol)
    seen = np.isfinite(r)
    w = ndimage.gaussian_filter(seen.astype(float), blur)
    return np.where(w > 0.4, ndimage.gaussian_filter(np.where(seen, r, 0.0), blur) / np.maximum(w, 1e-6), 0.0)


def find_objects(hm: np.ndarray, P: np.ndarray, region, high: float, low: float, min_area: int):
    """Blobs higher than `low` that reach `high` somewhere. Returns (masks of whole objects, masks cut off by the border of the region)."""
    from scipy import ndimage
    x0, y0, x1, y1 = region
    inside = np.zeros(hm.shape, bool)
    inside[y0:y1, x0:x1] = True
    eight = np.ones((3, 3), bool)
    labels, n = ndimage.label(ndimage.binary_opening((hm > low) & inside, structure=eight), structure=eight)
    whole, cut = [], []
    for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        m = labels == i
        if m.sum() < min_area or (hm[m] > high).sum() < 30 or not np.isfinite(P[m]).any():
            continue
        if ys.start <= y0 + 3 or xs.start <= x0 + 3 or ys.stop >= y1 - 3 or xs.stop >= x1 - 3:
            cut.append(m)
        else:
            whole.append(m)
    return sorted(whole, key=lambda m: -m.sum()), cut


def tidy_mask(m: np.ndarray, min_kept: float = 0.75):
    """The mask without stray specks and hairs (its largest solid piece, holes filled), or None if too little is left: a ragged mask is SAM2
    guessing at table texture, not an object (Dec 26: a noise speck beside a mug grew into a 7500 px patch of bare wood)."""
    from scipy import ndimage
    solid = ndimage.binary_opening(m, structure=np.ones((5, 5), bool))
    labels, n = ndimage.label(solid)
    if n == 0:
        return None
    big = labels == 1 + int(np.argmax(ndimage.sum(solid, labels, range(1, n + 1))))
    return ndimage.binary_fill_holes(big) if big.sum() >= min_kept * m.sum() else None


def rises(m: np.ndarray, hm: np.ndarray, min_rise: float = 0.0015) -> bool:
    """Is the traced area as a whole higher than the table around it? Shadows and bare table are not, even if one noisy spot in them is.
    On the first two real scenes (Dec 26) the median rise was 2.8 mm or more for every object and 0 or less for both false ones."""
    from scipy import ndimage
    ring = ndimage.binary_dilation(m, iterations=12) & ~ndimage.binary_dilation(m, iterations=3)
    return bool(np.median(hm[m]) - np.median(hm[ring]) > min_rise)


def trace(rgb: np.ndarray, hits: list, backend, region, hm: np.ndarray, max_share: float = 0.25) -> tuple[list, int]:
    """Whole-object masks from depth hits: SAM2 gets one pixel inside each hit and offers three masks (part, object, more). Take the largest one
    that scores close to the best, covers the hit, is not the table (> max_share of the work area) and is not cut off by the image border.
    Hits that lead to the same object are merged. Two touching objects are one hit: what the first outline leaves uncovered is tried again. Returns (masks, number of hits without a usable mask: noise, or things at the border)."""
    refine = importlib.import_module("smartarm.perception.refine")
    if not hits:
        return [], 0
    H, W = rgb.shape[:2]
    limit = max_share * (region[2] - region[0]) * (region[3] - region[1])
    from scipy import ndimage
    out, lost, todo = [], 0, [(m, 0) for m in hits]
    while todo:
        hit, depth = todo.pop(0)
        masks, scores = backend.segment_options(rgb, [refine.interior_point(hit)])[0]
        good = []
        for m, sc in zip(np.asarray(masks, bool), np.asarray(scores, float)):
            m = tidy_mask(m)
            if m is None:
                continue
            rows, cols = np.nonzero(m)
            both = (m & hit).sum()                      # depth smears a thin object (a pen) wider than it is: then the outline lies inside the hit
            fits = both >= 0.5 * hit.sum() or (both >= 0.5 * m.sum() and both >= 0.3 * hit.sum())
            if len(rows) < 100 or len(rows) > limit or not fits:
                continue
            if rows.min() <= 1 or cols.min() <= 1 or rows.max() >= H - 2 or cols.max() >= W - 2:
                continue
            good.append((sc, m))
        if not good:
            lost += depth == 0
            continue
        best = max(sc for sc, _ in good)
        m = max((m for sc, m in good if sc >= best - 0.10), key=lambda m: m.sum())
        if not rises(m, hm):
            lost += depth == 0
            continue
        if depth < 3:
            rest = ndimage.binary_opening(hit & ~ndimage.binary_dilation(m, iterations=6), structure=np.ones((5, 5), bool))
            labels, n = ndimage.label(rest)
            todo += [(labels == k, depth + 1) for k in range(1, n + 1) if (labels == k).sum() >= 150]
        for i, o in enumerate(out):
            if (m & o).sum() > 0.7 * min(m.sum(), o.sum()):                 # the same object again, or a part of it
                out[i] = m if m.sum() > o.sum() else o
                break
        else:
            out.append(m)
    return sorted(out, key=lambda m: -m.sum()), lost


def outline_xy(m: np.ndarray, z: float, K: np.ndarray, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Table xy of every mask pixel, taking the object's top as flat at height z (depth is often missing around an object's edge)."""
    v, u = np.nonzero(m)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones(len(u))], 1) @ rot.T
    return pos[:2] + ray[:, :2] * ((z - pos[2]) / ray[:, 2])[:, None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="objects")
    ap.add_argument("--out", default="camera_desk")
    ap.add_argument("--frames", type=int, default=30, help="depth frames to take the median of (1 = what a single frame gives)")
    ap.add_argument("--from-file", help="a saved .npz instead of the camera")
    ap.add_argument("--region", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=[0, 0, 640, 480],
                    help="work area in pixels of the colour image; things outside it, or cut off by its border, are ignored")
    ap.add_argument("--high", type=float, default=0.008, help="m: an object must reach this height somewhere (the sim uses 0.006)")
    ap.add_argument("--low", type=float, default=0.005, help="m: and extends as far as it is higher than this")
    ap.add_argument("--min-area", type=int, default=150, help="pixels")
    ap.add_argument("--sam", action="store_true", help="trace whole objects with SAM2 from the depth hits (needs torch + transformers: run in WSL)")
    a = ap.parse_args()

    if a.from_file:
        z = np.load(a.from_file)
        rgb, depth, K, noise = z["rgb"], z["depth"], z["K"], z["noise"]
        a.name = Path(a.from_file).stem
    else:
        rgb, depth, K, noise, sharp = capture(a.frames)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.from_file:
        np.savez_compressed(out / f"{a.name}.npz", rgb=rgb, depth=depth, K=K, noise=noise, **({} if sharp is None else {"rgb_sharp": sharp}))
        print("sharp colour picture:", "none" if sharp is None else f"{sharp.shape[1]}x{sharp.shape[0]}")

    frame = CameraFrame(rgb, depth, K, 0.0)
    pos, rot = table_pose(frame)
    P = discovery.world_points(frame, pos, rot)
    h = P[..., 2]
    hm = height_map(h)
    keep, cut = find_objects(hm, P, a.region, a.high, a.low, a.min_area)
    lost = None
    if a.sam:
        backend = importlib.import_module("smartarm.perception.openvocab").HFBackend(owl=None)
        hits = keep + cut
        keep, lost = trace(rgb, hits, backend, a.region, hm)
        a.name += "_sam"
        np.savez_compressed(out / f"{a.name}_masks.npz", masks=np.array(keep, bool))
    x0, y0, x1, y1 = a.region
    table = np.zeros(h.shape, bool)
    table[y0:y1, x0:x1] = True
    table &= np.isfinite(h) & (np.abs(h) < 0.02) & (hm < a.low)
    tilt = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1))))
    stats = dict(camera_height_m=round(float(pos[2]), 3), tilt_deg=round(tilt, 1), depth_valid_pct=round(100 * float((depth > 0).mean()), 1),
                 table_flatness_mm=round(1000 * float(np.std(h[table])), 2), table_off_by_p99_mm=round(1000 * float(np.percentile(np.abs(h[table]), 99)), 2),
                 frame_noise_mm=round(1000 * float(np.nanmedian(noise[table])), 2))
    rows, centres = [], []
    for i, m in enumerate(keep):
        ok = m & np.isfinite(h)
        xy = outline_xy(m, float(np.percentile(hm[m], 90)), K, pos, rot) if a.sam else P[ok][:, :2]
        mid, _, half = geometry.min_area_rect(xy)
        centres.append(mid)
        rows.append(dict(id=i, x_cm=round(100 * float(mid[0]), 1), y_cm=round(100 * float(mid[1]), 1), length_cm=round(200 * float(max(half)), 1),
                         width_cm=round(200 * float(min(half)), 1), height_cm=round(100 * float(np.percentile(hm[m], 90)), 1), pixels=int(m.sum())))
    dist = {f"{i}-{j}": round(100 * float(np.linalg.norm(centres[i] - centres[j])), 1)
            for i in range(len(keep)) for j in range(i + 1, len(keep))}
    (out / f"{a.name}.json").write_text(json.dumps(dict(table=stats, objects=rows, distances_cm=dist), indent=2))

    from PIL import Image, ImageDraw
    from scipy import ndimage
    vis = np.zeros((*h.shape, 3), np.uint8)                                # depth panel: height above the table, black = no depth
    ok = np.isfinite(h)
    t = np.clip(h[ok] / 0.10, 0, 1)
    vis[ok] = np.stack([60 + 195 * t, 60 + 120 * t, 90 * (1 - t) + 40], -1).astype(np.uint8)
    panels = []
    for base in (rgb.copy(), vis):
        for m in keep:
            base[ndimage.binary_dilation(m, iterations=2) & ~m] = (255, 0, 255)
        im = Image.fromarray(base)
        dr = ImageDraw.Draw(im)
        dr.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 255, 0))
        for i, m in enumerate(keep):
            v, u = np.argwhere(m).mean(0)
            dr.text((u - 3, v - 6), str(i), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        panels.append(np.asarray(im))
    Image.fromarray(np.hstack(panels)).save(out / f"{a.name}.png")

    print("table:", stats)
    print(f"objects: {len(keep)}" + (f" ({len(cut)} more cut off by the border, ignored)" if cut and not a.sam else f" ({lost} depth hits without a usable outline)" if lost else ""))
    for r in rows:
        print("  ", r)
    if dist:
        print("centre distances (cm):", dist)
    print("saved", (out / f"{a.name}.png").resolve())


if __name__ == "__main__":
    main()
