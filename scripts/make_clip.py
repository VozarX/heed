"""F1.1 / F1.2: render a tidy episode as a devlog clip (mp4) and a README GIF.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.make_clip --seed 2000

Layout: third-person view on the left; the arm's own overhead and wrist cameras stacked on the right; a caption bar with the
skill that is running and how many objects are tidy. The clip plays at 3x real time, the GIF at about 6x.
Writes output/clips/heed_hero.mp4 and docs/media/heed_hero.gif (the one the README shows).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from smartarm.core import Executive, GoalGraph
from smartarm.hardware.sim_arm import SimArm
from smartarm.skills import ClassicalSkills, GroundTruthState

BG, FG, ACCENT = (24, 26, 31), (235, 237, 240), (255, 176, 46)


class ClipMaker:
    def __init__(self, arm, hz: float = 5.0, big=(560, 420), small=(280, 210), max_seconds: float | None = None):
        self.arm, self.w, self.hz, self.big, self.small = arm, arm.world, hz, big, small
        self.frames: list[Image.Image] = []
        self.caption, self.max_seconds = "starting", max_seconds
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.2, 0.0, 0.03]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.72, 200, -30
        try:
            self.font = ImageFont.load_default(size=20)
            self.font_small = ImageFont.load_default(size=14)
        except TypeError:
            self.font = self.font_small = ImageFont.load_default()

    def attach(self) -> None:
        self._orig, self._next = self.arm.wait, float(self.w.data.time)
        self._t0 = self._next
        self.arm.wait = self._wait

    def detach(self) -> None:
        del self.arm.wait

    def _wait(self, seconds: float) -> None:
        end = float(self.w.data.time) + seconds
        while self._next <= end - 1e-9:
            gap = self._next - float(self.w.data.time)
            if gap > 1e-9:
                self._orig(gap)
            self.frames.append(self._compose())
            self._next += 1.0 / self.hz
        rest = end - float(self.w.data.time)
        if rest > 1e-9:
            self._orig(rest)
        if self.max_seconds and self.w.data.time - self._t0 > self.max_seconds:
            raise StopIteration

    def _third(self) -> Image.Image:
        r = self.w._renderer(self.big[1], self.big[0])
        r.update_scene(self.w.data, camera=self.cam)
        return Image.fromarray(r.render().copy())

    def _compose(self) -> Image.Image:
        bw, bh = self.big
        sw, sh = self.small
        W, H = bw + sw, bh + 44
        img = Image.new("RGB", (W, H), BG)
        img.paste(self._third(), (0, 0))
        for i, cam in enumerate(("overhead", "wrist")):
            f = Image.fromarray(self.w.render(cam).rgb).resize((sw, sh))
            img.paste(f, (bw, i * sh))
        d = ImageDraw.Draw(img)
        d.text((14, bh + 10), self.caption, fill=FG, font=self.font)
        tidy = sum(self.w.tidy_state().values())
        d.text((W - 190, bh + 13), f"tidy {tidy}/{len(self.w.object_cfg)}", fill=ACCENT, font=self.font)
        d.text((bw + 8, 6), "overhead", fill=FG, font=self.font_small)
        d.text((bw + 8, sh + 6), "wrist", fill=FG, font=self.font_small)
        d.text((10, 8), "HEED", fill=ACCENT, font=self.font)
        return img

    def wrap_skills(self, skills: dict) -> dict:
        def make(name, fn):
            def run(args):
                self.caption = f"{name}({', '.join(str(v) for v in args.values())})"
                r = fn(args)
                self.caption += "  ok" if r.succeeded else f"  {r.failure_code.value if r.failure_code else 'failed'}"
                return r
            return run
        return {k: make(k, f) for k, f in skills.items()}


def save_mp4(frames, path: Path, fps: int) -> None:
    import imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                            ffmpeg_params=["-crf", "20"]) as wr:
        for f in frames:
            wr.append_data(np.asarray(f))


def save_gif(frames, path: Path, every: int, fps: int, scale: float, colours: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pick = frames[::every]
    size = (int(pick[0].width * scale) // 2 * 2, int(pick[0].height * scale) // 2 * 2)
    small = [f.resize(size, Image.LANCZOS) for f in pick]
    pal = small[len(small) // 2].quantize(colors=colours, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in small]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--hz", type=float, default=5.0, help="samples per simulated second")
    ap.add_argument("--mp4", default="output/clips/heed_hero.mp4")
    ap.add_argument("--gif", default="docs/media/heed_hero.gif")
    ap.add_argument("--gif-every", type=int, default=3, help="use every Nth sample for the GIF (3 at 5 Hz and 10 fps = about 6x real time)")
    ap.add_argument("--gif-scale", type=float, default=0.8)
    ap.add_argument("--gif-colours", type=int, default=96)
    ap.add_argument("--max-seconds", type=float, default=None, help="stop after this much simulated time (quick tests)")
    a = ap.parse_args()
    t0 = time.time()
    with SimArm() as arm:
        w = arm.world
        w.reset(a.seed)
        sk = ClassicalSkills(arm)
        clip = ClipMaker(arm, hz=a.hz, max_seconds=a.max_seconds)
        ex = Executive(clip.wrap_skills(sk.as_dict()), GroundTruthState(w))
        goal = GoalGraph.from_dict({"goal": [{"rel": "inside", "obj": n, "to": o["goal"]} for n, o in w.object_cfg.items()]},
                                   objects=set(w.object_cfg), containers=set(w.containers))
        sk.recover({})
        clip.attach()
        try:
            rep = ex.run(goal)
            clip.caption = "done: table tidy" if rep.success else "not finished"
        except StopIteration:
            pass
        for _ in range(int(a.hz * 2)):                       # hold the last frame for two seconds
            clip.frames.append(clip._compose())
        clip.detach()
    n = len(clip.frames)
    print(f"{n} frames sampled ({time.time() - t0:.0f} s)")
    save_mp4(clip.frames, Path(a.mp4), fps=int(a.hz * 3))
    save_gif(clip.frames, Path(a.gif), every=a.gif_every, fps=10, scale=a.gif_scale, colours=a.gif_colours)
    for p in (a.mp4, a.gif):
        print(p, f"{Path(p).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
