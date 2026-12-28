"""One picture of all objects of the unseen-objects test, each at rest on a table beside a 2 cm red cube:  python3 scripts/unseen_sheet.py --split test --out results/unseen/test_objects.jpg"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartarm.sim.unseen import CLASSES, files_of, load_list  # noqa: E402


def shot(o: dict, px: int = 230) -> Image.Image:
    spec = mujoco.MjSpec()
    look, texture, _ = files_of(o)
    wb = spec.worldbody
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.45] * 3, [0.35] * 3
    wb.add_light(pos=[0.3, -0.3, 1], dir=[-0.3, 0.3, -1], diffuse=[0.5] * 3)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1], rgba=[0.80, 0.72, 0.60, 1])
    spec.add_mesh(name="m", file=str(look), scale=[o["scale"]] * 3, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.add_texture(name="t", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(texture))
    spec.add_material(name="a").textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "t"
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", material="a", pos=np.array(o["rest_shift"]) + [0, 0, o["size"][2]], quat=o["rest_quat"])
    L, W, H = (2 * v for v in o["size"])
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3, pos=[L / 2 - 0.01, -W / 2 - 0.025, 0.01], rgba=[0.85, 0.1, 0.1, 1])
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat, cam.distance, cam.azimuth, cam.elevation = [0, -0.01, H / 3], 1.7 * max(L, W, H) + 0.09, 110, -48
    with mujoco.Renderer(m, px - 26, px) as r:
        r.update_scene(d, cam)
        im = Image.fromarray(r.render())
    page = Image.new("RGB", (px, px), "white")
    page.paste(im, (0, 0))
    g = ImageDraw.Draw(page)
    g.text((3, px - 25), o["name"].replace("_", " ")[:34], fill="black", font_size=12)
    g.text((3, px - 13), f"{o['shape_class']}  {100 * L:.0f} x {100 * W:.0f} x {100 * H:.1f} cm", fill="gray", font_size=11)
    return page


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    objects = sorted((o for o in load_list() if o["split"] == a.split), key=lambda o: CLASSES.index(o["shape_class"]))
    n = 10
    sheet = Image.new("RGB", (230 * n, 230 * -(-len(objects) // n)), "white")
    for i, o in enumerate(objects):
        sheet.paste(shot(o), (230 * (i % n), 230 * (i // n)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=88)
    print(len(objects), "objects ->", a.out)


if __name__ == "__main__":
    main()
