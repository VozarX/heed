"""F1.1: render a tidy episode as a vertical (9:16) devlog clip with "what the robot sees" drawn on the camera view.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.record_clip --seed 2000
    MUJOCO_GL=egl python3 -m scripts.record_clip --seed 2000 --clean          # no text, for titles added in CapCut

Layout, top to bottom: a title bar, the third-person view, the overhead camera with the robot's view on top of it, and a
caption bar with the skill that is running. The robot's view comes from geometry-first discovery (1.7.1): every object
found from depth gets its outline, a number and the direction the jaws close in. With --labels colour the no-model colour
namer adds names; by default objects stay unnamed, which is the point of the v2 pipeline.

The overlay is refreshed whenever a skill starts or ends and every --look-every simulated seconds (a discovery pass at every
frame would be far too slow), so the outlines show the table as the robot last looked at it. The jaw line is the grasp the
skills would plan from that look: for a curved object, the middle of its curve, not its centroid.

Writes the mp4 and, beside it, a chapters .txt: the video time at which each skill starts, for cutting in CapCut.
The sim motion is driven by the ground-truth skills, as in make_clip.py; only the overlay uses perception.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from smartarm.core import Executive, GoalGraph
from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import estimate_from_candidate
from smartarm.skills import ClassicalSkills, GroundTruthState

BG, FG, DIM, ACCENT = (18, 20, 24), (238, 240, 243), (150, 156, 166), (255, 176, 46)
OUTLINE = (255, 255, 255)
AMBIGUOUS = (255, 120, 60)
JAW = (255, 176, 46)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                    # Pillow < 10.1 has one fixed-size default font
        return ImageFont.load_default()


class _Stop(BaseException):
    """--max-seconds reached. A BaseException, so the Executive's error handling doesn't turn it into a skill failure."""


class FrameStream:
    """Writes frames straight to an H.264 mp4, so a long episode never sits in memory. Keeps the last frame for the end hold."""

    def __init__(self, path: Path, fps: int, crf: int = 20):
        import imageio
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.fps, self.count, self.last = path, fps, 0, None
        self._w = imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=2,
                                     ffmpeg_params=["-crf", str(crf), "-preset", "veryfast"])

    def append(self, img: Image.Image) -> None:
        self._w.append_data(np.asarray(img))
        self.count, self.last = self.count + 1, img

    def close(self) -> None:
        self._w.close()


class VerticalClip:
    """Samples the sim at `hz` while the skills run (by wrapping arm.wait, as make_clip.py does) and composes 9:16 frames."""

    def __init__(self, arm, stream: FrameStream, width: int = 720, hz: float = 10.0, title: str = "HEED devlog",
                 clean: bool = False, labels: str = "none", max_seconds: float | None = None, look_every: float = 2.0,
                 zoom: float = 1.4):
        self.arm, self.w, self.stream, self.hz = arm, arm.world, stream, hz
        self.W = width // 2 * 2
        self.H = round(self.W * 16 / 9) // 2 * 2
        self.view_h = round(self.W * 3 / 4) // 2 * 2         # both views are 4:3
        self.bar_top = (self.H - 2 * self.view_h) * 2 // 5   # whatever is left: 2/5 above, 3/5 below
        self.title, self.clean, self.max_seconds, self.look_every = title, clean, max_seconds, look_every
        self._last_look = -1e9
        self.zoom = zoom
        self.caption, self.chapters = "starting", []
        s = self.W / 720
        self.f_big, self.f_mid, self.f_small = _font(round(34 * s)), _font(round(26 * s)), _font(round(20 * s))
        from smartarm.viz import RobotView
        self.view = RobotView(self.w, self.W, self.view_h, labels, clean)      # the robot's view lives in smartarm/viz.py (shared with the app)
        self.locator = self.view.locator

    # ---- sampling ----------------------------------------------------------------------------------------------------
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
            if self.look_every and self.w.data.time - self._last_look >= self.look_every:
                self.look()
            self.stream.append(self.compose())
            self._next += 1.0 / self.hz
        rest = end - float(self.w.data.time)
        if rest > 1e-9:
            self._orig(rest)
        if self.max_seconds and self.w.data.time - self._t0 > self.max_seconds:
            raise _Stop

    def wrap_skills(self, skills: dict) -> dict:
        def make(name, fn):
            def run(args):
                self.caption = f"{name}({', '.join(str(v) for v in args.values())})"
                self.chapters.append((self.stream.count / self.stream.fps, self.caption))
                self.look()
                r = fn(args)
                self.caption += "  ok" if r.succeeded else f"  {r.failure_code.value if r.failure_code else 'failed'}"
                self.look()
                return r
            return run
        return {k: make(k, f) for k, f in skills.items()}

    # ---- the robot's view --------------------------------------------------------------------------------------------
    def look(self) -> None:
        """One discovery pass (smartarm.viz.RobotView.look): outlines, numbers or labels and jaw lines of what the robot finds."""
        self._last_look = float(self.w.data.time)
        self.view.look()

    @property
    def found(self) -> int:
        return self.view.found

    # ---- composing ---------------------------------------------------------------------------------------------------
    def _third(self) -> Image.Image:
        return self.view.third()

    def compose(self) -> Image.Image:
        img = Image.new("RGB", (self.W, self.H), BG)
        y1 = self.bar_top
        y2 = y1 + self.view_h
        img.paste(self._third(), (0, y1))
        over = self.view.overhead(self.zoom)
        img.paste(over, (0, y2))
        if self.clean:
            return img
        d = ImageDraw.Draw(img)
        pad = round(24 * self.W / 720)
        d.text((pad, (y1 - 34 * self.W / 720) / 2), self.title, fill=ACCENT, font=self.f_big)
        d.text((pad, y2 + pad // 2), f"robot's view · {self.found} objects found from depth", fill=FG, font=self.f_small,
               stroke_width=2, stroke_fill=(0, 0, 0))
        yb = y2 + self.view_h
        d.text((pad, yb + pad), self.caption, fill=FG, font=self.f_mid)
        tidy = sum(self.w.tidy_state().values())
        d.text((pad, yb + pad + round(42 * self.W / 720)), f"tidy {tidy}/{len(self.w.object_cfg)}", fill=ACCENT, font=self.f_mid)
        return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--out", default="", help="mp4 path (default output/clips/devlog_seed<seed>.mp4)")
    ap.add_argument("--width", type=int, default=720, help="720 -> 720x1280; 1080 -> 1080x1920 (slower)")
    ap.add_argument("--hz", type=float, default=10.0, help="frames sampled per simulated second")
    ap.add_argument("--speed", type=float, default=3.0, help="playback speed: fps = hz x speed")
    ap.add_argument("--title", default="HEED devlog")
    ap.add_argument("--labels", choices=["none", "colour"], default="none", help="none: objects stay unnamed; colour: no-model colour namer")
    ap.add_argument("--clean", action="store_true", help="no text at all (the outlines and jaw lines stay), for titles added in CapCut")
    ap.add_argument("--look-every", type=float, default=2.0, help="refresh the robot's view every N simulated seconds as well (0: only when a skill starts or ends)")
    ap.add_argument("--zoom", type=float, default=1.4, help="crop the overhead view this much around the table's middle (1: whole table)")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds of video to hold the last frame")
    ap.add_argument("--max-seconds", type=float, default=None, help="stop after this much simulated time (quick tests)")
    a = ap.parse_args()

    out = Path(a.out or f"output/clips/devlog_seed{a.seed}.mp4")
    fps = max(1, round(a.hz * a.speed))
    t0 = time.time()
    stream = FrameStream(out, fps)
    try:
        with SimArm() as arm:
            w = arm.world
            w.reset(a.seed)
            sk = ClassicalSkills(arm)
            clip = VerticalClip(arm, stream, width=a.width, hz=a.hz, title=a.title, clean=a.clean, labels=a.labels,
                                max_seconds=a.max_seconds, look_every=a.look_every, zoom=a.zoom)
            ex = Executive(clip.wrap_skills(sk.as_dict()), GroundTruthState(w))
            goal = GoalGraph.from_dict({"goal": [{"rel": "inside", "obj": n, "to": o["goal"]} for n, o in w.object_cfg.items()]},
                                       objects=set(w.object_cfg), containers=set(w.containers))
            sk.recover({})
            clip.look()
            clip.attach()
            try:
                rep = ex.run(goal)
                clip.caption = "done: table tidy" if rep.success else "not finished"
            except _Stop:
                clip.caption = "stopped (--max-seconds)"
            clip.detach()
            clip.look()
            last = clip.compose()
            for _ in range(round(a.hold * fps)):
                stream.append(last)
    finally:
        stream.close()
    chapters = out.with_suffix(".chapters.txt")
    chapters.write_text("".join(f"{int(t // 60)}:{t % 60:05.2f}  {c}\n" for t, c in clip.chapters))
    print(f"{stream.count} frames, {stream.count / fps:.1f} s of video at {fps} fps ({time.time() - t0:.0f} s to render)")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")
    print(chapters)


if __name__ == "__main__":
    main()
