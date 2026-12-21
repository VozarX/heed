"""The robot's view, drawn on the overhead camera: outlines of what discovery finds, a number or name, and the jaw line of the grasp the skills would plan.

Shared by the devlog clip recorder (scripts/record_clip.py) and the app (smartarm/app, row 2.9). One `look()` is a discovery pass (slow), so callers
do it when a skill starts or ends, not at every frame; `overhead()` and `third()` only render.
"""
from __future__ import annotations

import io
import math

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .perception import estimate_from_candidate

FG = (238, 240, 243)
OUTLINE = (255, 255, 255)
AMBIGUOUS = (255, 120, 60)
JAW = (255, 176, 46)


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                    # Pillow < 10.1 has one fixed-size default font
        return ImageFont.load_default()


def project(p, cam_pos, cam_rot, K, sx, sy):
    """World point -> pixel in the (resized) overhead view. Inverse of discovery.world_points."""
    pc = (np.asarray(p) - cam_pos) @ cam_rot          # camera frame; the camera looks along its -z
    dist = -pc[2]
    u = pc[0] / dist * K[0, 0] + K[0, 2]
    v = -pc[1] / dist * K[1, 1] + K[1, 2]
    return (u * sx, v * sy)


def jpeg(img: Image.Image, quality: int = 70) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class RobotView:
    def __init__(self, world, width: int, height: int, labels: str = "none", clean: bool = False):
        self.w, self.W, self.view_h, self.clean = world, width, height, clean
        s = self.W / 720
        self.f_small = font(round(20 * s))
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.17, 0.0, 0.09]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.58, 200, -32
        from .perception import GenericLocator
        namer = None
        if labels == "colour":
            from .perception import CandidateNamer, ColourBackend, LabelSet
            ls = LabelSet.from_config(world.cfg)
            namer = CandidateNamer(ls, ColourBackend.from_config(world.cfg, ls))
        self.locator = GenericLocator(world, namer=namer, use_reference=False)
        self.overlay: Image.Image | None = None             # RGBA, view-sized: outlines and jaw lines from the last look
        self.found = 0

    def look(self) -> None:
        """One discovery pass; draws every candidate's outline, number or label, and jaw direction into self.overlay."""
        frame, cands = self.locator.scan()
        cam_pos, cam_rot = self.w.camera_pose(self.locator.camera)
        K = frame.intrinsics
        h0, w0 = frame.rgb.shape[:2]
        sx, sy = self.W / w0, self.view_h / h0
        ov = Image.new("RGBA", (self.W, self.view_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        self.found = 0
        for c in cands:
            if not c.touch:
                continue
            self.found += 1
            col = AMBIGUOUS if c.ambiguous else OUTLINE
            m = np.asarray(Image.fromarray(c.mask.astype(np.uint8) * 255).resize((self.W, self.view_h), Image.NEAREST)) > 0
            edge = m & ~ndimage.binary_erosion(m, iterations=2)
            ov.paste(Image.new("RGBA", ov.size, (*col, 40)), (0, 0), Image.fromarray(m.astype(np.uint8) * 255))
            ov.paste(Image.new("RGBA", ov.size, (*col, 235)), (0, 0), Image.fromarray(edge.astype(np.uint8) * 255))
            # jaw line: the grasp the skills would plan from this candidate (estimate_from_candidate, 1.7.3): through the grasp
            # point, across the long axis, a little wider than the object
            est = estimate_from_candidate(c.id, c, self.locator.last_plane)
            ctr = np.array([est.position[0], est.position[1], c.top_z])
            a = est.yaw + math.pi / 2
            half = est.half_width + 0.012
            ends = [ctr + s * half * np.array([math.cos(a), math.sin(a), 0.0]) for s in (-1, 1)]
            px = [project(p, cam_pos, cam_rot, K, sx, sy) for p in ends]
            d.line([px[0], px[1]], fill=(*JAW, 255), width=max(3, round(4 * self.W / 720)))
            for p in px:
                r = max(4, round(6 * self.W / 720))
                d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(*JAW, 255))
            if not self.clean:
                name = c.label if c.label and c.label != "unknown" else f"object {self.found}"
                ys, xs = np.nonzero(m)
                tx, ty = int(xs.min()), max(0, int(ys.min()) - round(30 * self.W / 720))
                tw = d.textlength(name, font=self.f_small)
                d.rounded_rectangle([tx - 4, ty - 2, tx + tw + 6, ty + round(24 * self.W / 720)], radius=6, fill=(0, 0, 0, 150))
                d.text((tx + 1, ty), name, fill=(*FG, 255), font=self.f_small)
        self.overlay = ov

    def third(self) -> Image.Image:
        r = self.w._renderer(self.view_h, self.W)
        r.update_scene(self.w.data, camera=self.cam)
        return Image.fromarray(r.render().copy())

    def overhead(self, zoom: float = 1.0) -> Image.Image:
        """The overhead camera with the robot's view on top of it (from the last look)."""
        over = Image.fromarray(self.w.render("overhead").rgb).resize((self.W, self.view_h), Image.BILINEAR)
        if self.overlay is not None:
            over = Image.alpha_composite(over.convert("RGBA"), self.overlay).convert("RGB")
        if zoom > 1:                                         # the table fills the view; the objects sit in its middle
            cw, ch = self.W / zoom, self.view_h / zoom
            cx, cy = self.W / 2, self.view_h * 0.45
            over = over.crop((round(cx - cw / 2), round(cy - ch / 2), round(cx + cw / 2), round(cy + ch / 2))).resize((self.W, self.view_h), Image.BILINEAR)
        return over
