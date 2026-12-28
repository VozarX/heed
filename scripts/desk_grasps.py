"""Where would HEED grip real things? Draws the depth grasp finder's best grip for every object on the RealSense desk photos. Nothing moves.

    python3 scripts/desk_grasps.py                     # all photos that desk_talk.py has already looked at
    python3 scripts/desk_grasps.py objects12 objects13

Needs camera_desk/<photo>.npz (desk_discovery.py: colour + depth) and camera_desk/talk_<photo>.npz + .json (desk_talk.py: outlines and names).
Writes camera_desk/grasps_<photo>.png. The two boxes are the open fingers where they come down, the line is the closing direction.
Green: a good grip by the finder's own score; yellow: a weak one; red: none worth trying (with its short side, where
that is more than the gripper can take). --no-outlines: depth alone, as in the simulator (to see what the outlines add).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import desk_discovery as desk  # noqa: E402
from smartarm.hardware.base import CameraFrame  # noqa: E402
from smartarm.perception import discovery  # noqa: E402
from smartarm.perception.geometry import min_area_rect  # noqa: E402
from smartarm.skills.depth_grasp import HeightMap, Jaws, clean_with_outlines, find_grasps  # noqa: E402

DESK = Path(__file__).resolve().parents[1] / "camera_desk"
WIDE = Jaws(max_width=0.077, side_room=0.002)
GOOD, POOR, S = 0.9, 0.0, 2          # score from which a grip is drawn green, and below which it is not worth trying; size of the drawing


def grips(shot, masks, outlines: bool = True, containers=()):
    """([best Grasp or None for each object], [its short side in mm], camera position, camera rotation) in a frame whose z = 0 is the table."""
    frame = CameraFrame(shot["rgb"], np.where(shot["depth"] > 0, shot["depth"], np.nan), shot["K"], 0.0)
    pos, rot = desk.table_pose(frame)
    P = discovery.world_points(frame, pos, rot)
    h = np.where(np.isfinite(P[..., 2]), desk.height_map(P[..., 2], blur=1.0), np.nan)      # the camera sees a flat desk a little bowed
    if outlines:
        # the rim only of what is too wide to be held around: a closed bottle is a container too
        across = lambda m: 2 * min_area_rect(np.argwhere(m)[:, ::-1].astype(float))[2].min() * pos[2] / shot["K"][0, 0]  # noqa: E731
        containers = [k for k in containers if across(masks[k]) > WIDE.max_width]
        P, h = clean_with_outlines(P, h, masks, shot["K"], pos, rot, containers=containers)
    out, sizes = [], []
    for m in masks:
        seen = m & np.isfinite(h)
        sizes.append(0.0)
        if seen.sum() < 30:
            out.append(None)
            continue
        sizes[-1] = float(2000 * min_area_rect(P[seen][:, :2])[2].min())
        lo, hi = np.percentile(P[seen][:, :2], [1, 99], axis=0)
        Q = np.where(np.isfinite(h)[..., None], P, np.nan)
        # with outlines the edges are known to about 1 mm: more of the 81.5 mm opening can be used
        got = find_grasps(HeightMap(Q, np.nan_to_num(h), seen, (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2 + 0.06)), WIDE if outlines else Jaws(), directions=36)      # every 5 degrees: a thing that only just fits, fits in one direction
        out.append(got[0] if got and got[0].score > POOR else None)
    return out, sizes, pos, rot


def draw(shot, masks, names, found, sizes, pos, rot, title: str):
    from PIL import Image, ImageDraw, ImageFont
    K = shot["K"]

    def px(p):
        c = (np.asarray(p, float) - pos) @ rot
        return S * (K[0, 2] + K[0, 0] * c[0] / -c[2]), S * (K[1, 2] - K[1, 1] * c[1] / -c[2])

    im = Image.fromarray(shot["rgb_sharp"] if "rgb_sharp" in shot.files else shot["rgb"]).resize((640 * S, 480 * S), Image.LANCZOS)
    d = ImageDraw.Draw(im, "RGBA")
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    say = lambda x, y, t, col: d.text((min(max(x, 4), 640 * S - 10 * len(t)), min(max(y, 4), 480 * S - 24)), t, fill=col, font=font, stroke_width=3, stroke_fill="black")  # noqa: E731
    for m, name, g, mm in zip(masks, names, found, sizes):
        v, u = np.nonzero(m)
        if g is None:
            say(S * u.mean() - 40, S * v.mean() - 10, f"{name}: no good grip" + (f" ({mm:.0f} mm)" if mm > 77 else ""), (255, 70, 70))
            continue
        a = np.array([np.cos(g.az), np.sin(g.az)])
        b, c, half, z = np.array([-a[1], a[0]]), np.array([g.x, g.y]), min(0.0815, g.width + 0.018) / 2, g.low
        col = (0, 230, 90) if g.score > GOOD else (255, 190, 0)
        for s in (-1, 1):
            d.polygon([px([*(c + s * a * r + b * t), z]) for r, t in ((half, -0.011), (half, 0.011), (half + 0.014, 0.011), (half + 0.014, -0.011))], fill=(*col, 120), outline=(*col, 255))
        d.line([px([*(c - a * half), z]), px([*(c + a * half), z])], fill=(*col, 255), width=3)
        x, y = px([*c, z])
        say(x + 8, y - 26, name, col)
    say(640 * S - 130, 8, title, (255, 255, 255))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--dir", default=str(DESK))
    ap.add_argument("--no-outlines", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    root = Path(a.dir)
    photos = a.photos or sorted((p.stem[5:] for p in root.glob("talk_objects*.npz")), key=lambda s: int("0" + "".join(ch for ch in s if ch.isdigit())))
    for photo in photos:
        shot, masks = np.load(root / f"{photo}.npz"), np.load(root / f"talk_{photo}.npz")["masks"]
        f = root / f"talk_{photo}.json"
        said = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        names = [str((said.get(str(k + 1)) or {}).get("name") or k + 1) for k in range(len(masks))]
        boxes = [k for k in range(len(masks)) if (said.get(str(k + 1)) or {}).get("container")]
        found, sizes, pos, rot = grips(shot, masks, not a.no_outlines, boxes)
        out = root / f"grasps_{photo}.png"
        draw(shot, masks, names, found, sizes, pos, rot, photo).save(out)
        print(f"{photo}: grip for {sum(g is not None for g in found)} of {len(found)}, weak: {', '.join(n for n, g in zip(names, found) if g and g.score <= GOOD) or '-'}; none: {', '.join(n for n, g in zip(names, found) if g is None) or '-'}")


if __name__ == "__main__":
    main()
