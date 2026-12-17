"""1.7.7: look-only textured meshes for the personal items (phone, keys, wallet, glasses, earbuds case).

    python3 -m scripts.make_personal_items

No scan with a free licence exists for these, so they are built here from boxes, cylinders and rings with painted textures (PIL) that
show what a detector sees from above: a phone's glass face with a lock screen, a leather wallet with stitching, two metal keys on a
ring, glasses with lenses and temples, a white charging case with an LED. The physics stays the simple shape in configs/novel_objects.yaml;
each mesh is built to the same half extents, centred on the body origin, so it rests on the table exactly like its physics shape.
Writes assets/visuals/<name>/{mesh.obj,texture.png}.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
S = 512                                    # atlas size in pixels


class Mesh:
    def __init__(self):
        self.v, self.vt, self.f = [], [], []

    def quad(self, p, uv):
        """Four corners (counter-clockwise seen from outside) with their texture coordinates (u, v in 0..1, v up)."""
        base_v, base_t = len(self.v), len(self.vt)
        self.v += [list(map(float, q)) for q in p]
        self.vt += [list(map(float, t)) for t in uv]
        self.f += [[(base_v, base_t), (base_v + 1, base_t + 1), (base_v + 2, base_t + 2)],
                   [(base_v, base_t), (base_v + 2, base_t + 2), (base_v + 3, base_t + 3)]]

    def tri(self, p, uv):
        base_v, base_t = len(self.v), len(self.vt)
        self.v += [list(map(float, q)) for q in p]
        self.vt += [list(map(float, t)) for t in uv]
        self.f.append([(base_v, base_t), (base_v + 1, base_t + 1), (base_v + 2, base_t + 2)])

    def box(self, c, h, top, side, yaw=0.0):
        """Axis box (half extents h) centred at c, turned by yaw about z. top / side: texture rects (x0, y0, x1, y1) in pixels."""
        cy, sy = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        hx, hy, hz = h

        def P(x, y, z):
            return np.array(c) + R @ np.array([x, y, z])

        def uvr(r, a, b):                      # a, b in 0..1 across the rect
            return [r[0] + a * (r[2] - r[0]), 1 - (r[1] + b * (r[3] - r[1]))]
        c00, c10, c11, c01 = (0, 0), (1, 0), (1, 1), (0, 1)
        self.quad([P(-hx, -hy, hz), P(hx, -hy, hz), P(hx, hy, hz), P(-hx, hy, hz)],
                  [(lambda a, b: [uvr(top, a, 1 - b)[0] / S, uvr(top, a, 1 - b)[1] / S])(a, b) for a, b in (c00, c10, c11, c01)])
        mid = [(side[0] + side[2]) / 2 / S, 1 - (side[1] + side[3]) / 2 / S]
        for p in ([P(-hx, -hy, -hz), P(-hx, hy, -hz), P(hx, hy, -hz), P(hx, -hy, -hz)],
                  [P(-hx, -hy, -hz), P(hx, -hy, -hz), P(hx, -hy, hz), P(-hx, -hy, hz)],
                  [P(hx, -hy, -hz), P(hx, hy, -hz), P(hx, hy, hz), P(hx, -hy, hz)],
                  [P(hx, hy, -hz), P(-hx, hy, -hz), P(-hx, hy, hz), P(hx, hy, hz)],
                  [P(-hx, hy, -hz), P(-hx, -hy, -hz), P(-hx, -hy, hz), P(-hx, hy, hz)]):
            self.quad(p, [mid] * 4)

    def disc(self, c, r, hz, top, side, n=28):
        """Cylinder along z (radius r, half height hz). The top shows the texture rect `top` as a square inscribed in the disc's bounding box."""
        mid = [(side[0] + side[2]) / 2 / S, 1 - (side[1] + side[3]) / 2 / S]
        for i in range(n):
            a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            p0, p1 = (c[0] + r * math.cos(a0), c[1] + r * math.sin(a0)), (c[0] + r * math.cos(a1), c[1] + r * math.sin(a1))
            self.quad([(*p0, c[2] - hz), (*p1, c[2] - hz), (*p1, c[2] + hz), (*p0, c[2] + hz)], [mid] * 4)

            def uv(p):
                a, b = (p[0] - c[0]) / (2 * r) + 0.5, (p[1] - c[1]) / (2 * r) + 0.5
                return [(top[0] + a * (top[2] - top[0])) / S, 1 - (top[1] + (1 - b) * (top[3] - top[1])) / S]
            self.tri([(c[0], c[1], c[2] + hz), (*p0, c[2] + hz), (*p1, c[2] + hz)] if False else [(*p0, c[2] + hz), (*p1, c[2] + hz), (c[0], c[1], c[2] + hz)],
                     [uv(p0), uv(p1), uv(c)])
            self.tri([(c[0], c[1], c[2] - hz), (*p1, c[2] - hz), (*p0, c[2] - hz)], [mid] * 3)

    def ring(self, c, R, r, side, n=36, m=8):
        """Torus lying flat (axis z): ring radius R, tube radius r."""
        mid = [(side[0] + side[2]) / 2 / S, 1 - (side[1] + side[3]) / 2 / S]
        def pt(i, j):
            a, b = 2 * math.pi * i / n, 2 * math.pi * j / m
            return (c[0] + (R + r * math.cos(b)) * math.cos(a), c[1] + (R + r * math.cos(b)) * math.sin(a), c[2] + r * math.sin(b))
        for i in range(n):
            for j in range(m):
                self.quad([pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)], [mid] * 4)

    def recentre_z(self):
        """Centre the mesh on the body origin (rest_z = half the height); returns the half extents."""
        v = np.array(self.v)
        mid = (v.max(0) + v.min(0)) / 2
        for p in self.v:
            p[0] -= mid[0]; p[1] -= mid[1]; p[2] -= mid[2]
        v = np.array(self.v)
        return [round(float(a), 4) for a in ((v.max(0) - v.min(0)) / 2)]

    def write(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "mesh.obj", "w") as f:
            for v in self.v:
                f.write("v %.6f %.6f %.6f\n" % tuple(v))
            for t in self.vt:
                f.write("vt %.6f %.6f\n" % tuple(t))
            for tri in self.f:
                f.write("f " + " ".join(f"{a + 1}/{b + 1}" for a, b in tri) + "\n")


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def noise(img, amount, seed=0, blur=0.0):
    rng = np.random.default_rng(seed)
    a = np.asarray(img).astype(float)
    n = rng.normal(0, amount, a.shape[:2])[..., None]
    if blur:
        n = np.asarray(Image.fromarray(((n[..., 0] + 4 * amount) * 8).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))).astype(float)[..., None] / 8 - 4 * amount
    return Image.fromarray((a + n).clip(0, 255).astype(np.uint8))


def save(name, mesh, tex):
    out = ROOT / "assets" / "visuals" / name
    half = mesh.recentre_z()
    mesh.write(out)
    print(f"  {name}: half extents {half} -> size: {half}, rest_z: {half[2]}")
    tex.save(out / "texture.png")
    print(f"{name}: {len(mesh.f)} triangles -> {out.relative_to(ROOT)}")


# ---------------------------------------------------------------------------------------------------------------------------
def phone():
    hx, hy, hz = 0.025, 0.05, 0.004
    t = Image.new("RGB", (S, S), (30, 30, 34))
    d = ImageDraw.Draw(t)
    face = (0, 0, 256, 512)                                              # top: the glass face (256 x 512 = 1:2)
    for y in range(512):                                                 # lock screen: deep blue to violet gradient
        k = y / 512
        d.line([(0, y), (256, y)], fill=(int(14 + 40 * k), int(18 + 14 * k), int(46 + 60 * k)))
    d.rounded_rectangle((3, 3, 252, 508), radius=26, outline=(8, 8, 10), width=9)      # black bezel
    d.text((128, 96), "9:41", fill=(235, 238, 245), font=font(64), anchor="mm")
    d.text((128, 140), "Thursday 17", fill=(200, 205, 220), font=font(18), anchor="mm")
    for i in range(3):
        d.rounded_rectangle((26, 330 + i * 46, 230, 366 + i * 46), radius=10, fill=(60 + 10 * i, 66 + 8 * i, 96 + 10 * i))
    d.rounded_rectangle((104, 20, 152, 34), radius=7, fill=(4, 4, 6))     # speaker slit / camera
    d.polygon([(0, 0), (120, 0), (0, 210)], fill=(52, 58, 92))           # glass reflection
    t.paste(Image.new("RGB", (256, 512), (0, 0, 0)).convert("RGB"), (0, 0)) if False else None
    t = Image.blend(t, t.filter(ImageFilter.GaussianBlur(0.6)), 0.5)
    d = ImageDraw.Draw(t)
    d.rectangle((300, 20, 500, 120), fill=(168, 170, 176))                # side: brushed aluminium
    m = Mesh()
    m.box((0, 0, 0), (hx, hy, hz), face, (300, 20, 500, 120))
    return "phone", m, t


def wallet():
    hx, hy, hz = 0.045, 0.035, 0.008
    t = Image.new("RGB", (S, S), (94, 56, 30))
    d = ImageDraw.Draw(t)
    for y in range(240):
        d.line([(0, y), (400, y)], fill=(int(104 - 22 * y / 240), int(62 - 14 * y / 240), int(34 - 8 * y / 240)))
    t.paste(noise(t.crop((0, 0, 400, 240)), 7, seed=3, blur=0.8), (0, 0))
    d = ImageDraw.Draw(t)
    d.rounded_rectangle((14, 14, 386, 226), radius=14, outline=(190, 150, 96), width=2)              # stitching
    for x in range(20, 380, 9):
        d.line([(x, 14), (x + 4, 14)], fill=(214, 176, 120), width=2)
        d.line([(x, 226), (x + 4, 226)], fill=(214, 176, 120), width=2)
    for y in range(20, 220, 9):
        d.line([(14, y), (14, y + 4)], fill=(214, 176, 120), width=2)
        d.line([(386, y), (386, y + 4)], fill=(214, 176, 120), width=2)
    d.line([(200, 14), (200, 226)], fill=(48, 26, 12), width=4)                                      # fold crease
    d.rounded_rectangle((330, 96, 372, 128), radius=4, fill=(196, 160, 92))                           # metal brand plate
    d.rectangle((420, 20, 500, 100), fill=(60, 34, 18))
    m = Mesh()
    m.box((0, 0, 0), (hx, hy, hz), (0, 0, 400, 240), (420, 20, 500, 100))
    return "wallet", m, t


def keys():
    t = Image.new("RGB", (S, S), (170, 172, 178))
    d = ImageDraw.Draw(t)
    for y in range(S):
        k = 0.5 + 0.5 * math.sin(y / 9.0)
        d.line([(0, y), (S, y)], fill=(int(150 + 40 * k), int(152 + 40 * k), int(158 + 38 * k)))
    d.rectangle((0, 256, 256, 512), fill=(184, 146, 62))                      # brass key (lower left quadrant)
    for y in range(256, 512):
        k = 0.5 + 0.5 * math.sin(y / 7.0)
        d.line([(0, y), (256, y)], fill=(int(170 + 30 * k), int(132 + 26 * k), int(52 + 18 * k)))
    d.rectangle((256, 256, 512, 512), fill=(60, 62, 68))                      # ring / dark
    silver, brass, dark = (0, 0, 256, 256), (0, 256, 256, 512), (256, 256, 512, 512)
    m = Mesh()
    hz = 0.0015
    m.ring((-0.028, 0, 0), 0.0105, 0.0012, dark)
    for sgn, tex, yaw in ((1, silver, 0.12), (-1, brass, -0.12)):
        ca, sa = math.cos(yaw), math.sin(yaw)
        o = np.array([-0.028, sgn * 0.0035, 0])
        def at(x, y):
            return o + np.array([x * ca - y * sa, x * sa + y * ca, 0])
        m.disc(tuple(at(0.0, 0.0)), 0.0075, hz * 0.9, tex, tex)                 # key head
        m.box(tuple(at(0.022, 0.0)), (0.021, 0.0042, hz * 0.9), tex, tex, yaw)  # blade
        for k in range(4):                                                      # teeth
            m.box(tuple(at(0.017 + k * 0.0075, -0.0058)), (0.0025, 0.0015, hz * 0.9), tex, tex, yaw)
    return "keys", m, t


def glasses():
    hx, hy, hz = 0.05, 0.022, 0.007
    t = Image.new("RGB", (S, S), (30, 28, 30))
    d = ImageDraw.Draw(t)
    for y in range(256):                                                      # lens: pale blue glass with glare
        d.line([(0, y), (256, y)], fill=(int(176 + 20 * y / 256), int(204 + 16 * y / 256), int(222 + 10 * y / 256)))
    d.polygon([(0, 0), (130, 0), (0, 130)], fill=(236, 246, 252))
    for y in range(256, 512):                                                 # frame: tortoise-shell brown
        d.line([(0, y), (256, y)], fill=(int(70 + 28 * ((y // 6) % 2)), int(38 + 16 * ((y // 6) % 2)), 22))
    t.paste(noise(t.crop((0, 256, 256, 512)), 12, seed=5, blur=1.2), (0, 256))
    lens, frame = (0, 0, 256, 256), (0, 256, 256, 512)
    m = Mesh()
    for sx in (-1, 1):
        c = (sx * 0.0235, 0.0, -0.002)
        m.disc(c, 0.0175, 0.0008, lens, frame)
        m.ring(c, 0.0178, 0.0022, frame)
    m.box((0, 0.004, -0.002), (0.007, 0.0016, 0.0016), frame, frame)           # bridge
    for sx, yaw in ((-1, 0.10), (1, -0.10)):                                   # temples folded over the lenses
        m.box((sx * 0.0175, -0.003, 0.0042), (0.0415, 0.0028, 0.0026), frame, frame, yaw if sx < 0 else -yaw)
    return "glasses", m, t


def earbuds():
    hx, hy, hz = 0.03, 0.022, 0.014
    t = Image.new("RGB", (S, S), (236, 236, 238))
    d = ImageDraw.Draw(t)
    for y in range(176):
        d.line([(0, y), (240, y)], fill=(int(246 - 22 * y / 176), int(246 - 22 * y / 176), int(248 - 20 * y / 176)))
    t.paste(noise(t.crop((0, 0, 240, 176)), 3, seed=2, blur=1.0), (0, 0))
    d = ImageDraw.Draw(t)
    d.line([(0, 88), (240, 88)], fill=(150, 150, 156), width=2)               # lid seam
    d.ellipse((112, 118, 128, 134), fill=(80, 220, 130))                       # status LED
    d.ellipse((108, 36, 132, 60), outline=(190, 190, 196), width=2)           # logo ring
    d.rectangle((260, 20, 340, 100), fill=(214, 214, 218))
    m = Mesh()
    m.box((0, 0, 0), (hx, hy, hz), (0, 0, 240, 176), (260, 20, 340, 100))
    return "earbuds_case", m, t


def main() -> None:
    for build in (phone, wallet, keys, glasses, earbuds):
        name, mesh, tex = build()
        save(name, mesh, tex)
    print("physics shapes and prompts: see configs/novel_objects.yaml (tier E)")


if __name__ == "__main__":
    main()
