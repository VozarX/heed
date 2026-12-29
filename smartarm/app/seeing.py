"""The app's stack with the HEED of today: the UR5e, DeepSeek finds and names the things, SAM 2 traces them, the depth picture says where to grip.

    seeing_stack("hero", seed)              # the objects of the tidy-table scene
    seeing_stack("unseen:6", seed)          # six scanned things from the practice set, others for another seed
    seeing_stack("hero", seed, stub=True)   # without the internet: the simulator plays DeepSeek's eyes and SAM 2

The simulator is the table, the arm and the camera; HEED is not told where anything is (`truth_reads` stays 0). What the simulator thinks of the result is only shown.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ..viz import FG, RobotView, font, project
from .runtime import Stack

GRIP = (255, 90, 60)
COLOURS = [(90, 200, 255), (255, 200, 60), (120, 230, 140), (240, 140, 240), (255, 150, 90), (150, 170, 255)]


class SightView(RobotView):
    """The live pictures, with what HEED saw in its last look and the grip it has chosen. Drawing never costs a look."""

    def __init__(self, world, width: int, height: int, sight):
        super().__init__(world, width, height)
        self.locator, self.sight, self.grip, self.f_name = sight, sight, None, font(12)
        self.cam.lookat[:] = [0.38, 0.0, 0.12]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.75, 205, -28

    def look(self) -> None:
        last = self.sight._last
        if last is None:
            return
        frame, cands, _ = last
        h, w = frame.rgb.shape[:2]
        sx, sy = self.W / w, self.view_h / h
        ov = Image.new("RGBA", (self.W, self.view_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        taken: list = []
        for i, c in enumerate(cands):
            col = COLOURS[i % len(COLOURS)]
            m = np.asarray(Image.fromarray(c.mask.astype(np.uint8) * 255).resize((self.W, self.view_h), Image.NEAREST)) > 0
            if not m.any():
                continue
            edge = m & ~ndimage.binary_erosion(m, iterations=2)
            ov.paste(Image.new("RGBA", ov.size, (*col, 45)), (0, 0), Image.fromarray(m.astype(np.uint8) * 255))
            ov.paste(Image.new("RGBA", ov.size, (*col, 240)), (0, 0), Image.fromarray(edge.astype(np.uint8) * 255))
            y, x = np.nonzero(m)
            name = "?" if c.label == "unknown" else c.label.replace("_", " ")
            tw = d.textlength(name, font=self.f_name)
            tx = int(np.clip(x.mean() - tw / 2, 4, self.W - tw - 6))
            for ty in (int(y.min()) - 19, int(y.max()) + 5, int(y.min()) - 36, int(y.max()) + 22):       # above, or below where another name is in the way
                box = [tx - 4, ty - 1, tx + tw + 4, ty + 15]
                if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken):
                    break
            taken.append(box)
            d.rounded_rectangle(box, radius=5, fill=(10, 12, 18, 185))
            d.text((tx, ty), name, fill=(*FG, 255), font=self.f_name)
        if self.grip is not None:
            g, pos, rot = self.grip, *self.w.camera_pose("overhead")
            u = np.array([np.cos(g.az), np.sin(g.az), 0.0]) * (g.width + g.spare) / 2
            ends = [project(np.array([g.x, g.y, g.low + 0.02]) + s * u, pos, rot, frame.intrinsics, sx, sy) for s in (-1, 1)]
            d.line(ends, fill=(*GRIP, 255), width=4)
            for p in ends:
                d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=(*GRIP, 255))
        self.overlay = ov


def _objects(cfg: dict, objects: str | None, seed: int) -> dict:
    """The world's list of objects: the tidy-table ones, or `unseen:N` scans from the practice set (never the final test's)."""
    if not (objects or "").startswith("unseen"):
        return cfg
    from ..sim.unseen import entry, load_list
    n = int((objects.split(":") + ["5"])[1])
    pool = [o for o in load_list() if o["split"] == "dev" and max(o["size"][:2]) < 0.09]
    pick = np.random.default_rng([seed, 29]).choice(len(pool), min(n, len(pool)), replace=False)
    cfg = copy.deepcopy(cfg)
    cfg["sim"]["objects"] = [entry(pool[i]) for i in pick]
    return cfg


def seeing_stack(objects: str | None = None, seed: int = 9600, provider: str | None = None, replans: int = 2, order: str = "strategy", stub: bool = False,
                 real: bool = True, client=None) -> Stack:
    """Called on the worker thread. real: depth with a RealSense's errors. client: another planner model (tests)."""
    from ..config import load_config
    from ..core import Dossier, Executive, check_truth
    from ..core.guard import Guard
    from ..hardware.sim_arm import SimArm
    from ..llm import LLMClient
    from ..llm.scene import SceneDescription
    from ..perception.eyes import Eyes
    from ..perception.things import Sight
    from ..perception.worldmodel import PerceptionState, WorldModel
    from ..session import Session
    from ..sim.realsense import RealDepth
    from ..skills import ClassicalSkills

    arm = SimArm(cfg=_objects(load_config(arm="ur5e"), objects, seed))
    world = arm.world
    client = client or LLMClient.from_config(name=provider)
    if stub:
        from ..perception.eyes_stub import SimTracer, SimVision
        eyes = Eyes(SimVision(world), SimTracer(world))
    else:
        from ..perception.openvocab import HFBackend
        eyes = Eyes(client, HFBackend(owl=None), sharp=lambda: world.render_sharp("overhead"))
    sight = Sight(world, eyes, real_depth=RealDepth(seed) if real else None)
    sight.watch(arm)
    sk = ClassicalSkills(arm, plan_locate=sight, scanner=sight, perception_only=True, depth_pick=True)
    sk.things = sight
    model = WorldModel(world, sight, look=lambda: None if sight.clear() or sk.held is not None else sk.recover({}))
    model.free_look = True
    sk.world_model = model
    state = PerceptionState(model)
    skills = {k: v for k, v in sk.as_dict().items() if k != "nudge"}          # nudge was made for the SO-101 and asks the simulator; make_room pushes when it must
    ex = Executive(skills, state, dossier=Dossier(state, locate=sk.plan_locate, holding=sk.holding, reach=sk.can_reach), max_replans=replans)
    who: dict[str, str] = {}                                                  # HEED's name -> the simulator's, for the verdict that is only shown
    names = {"list": None}

    def on_look(s):
        true = world.render_masks("overhead")
        for c in s.last_candidates:
            n = max(true, key=lambda k: int((true[k] & c.mask).sum()), default=None)
            if n is not None and (true[n] & c.mask).any():
                who.setdefault(c.label, n)
    sight.on_look = on_look

    def scene_fn():
        d = SceneDescription.from_perception(model)
        d.steps = (0.38, 0.52)
        return d

    def fresh():
        sk.recover({})
        sight.look_again()
        model._snap = None

    def layout(seed_, names_):
        if names_ and names_[0].startswith("unseen"):
            names_ = None                                                     # which scans there are is fixed at the start
        names["list"] = names_
        world.reset(seed_, names_)
        world.step(0.5)
        sight.forget()
        who.clear()
        for d in (model.placed, model.area, model.top, model.xy, model.stack):
            d.clear()
        model._snap = None
        sk.recover({})

    layout(seed, [o.strip() for o in objects.split(",")] if objects and objects not in ("all", "hero") and not objects.startswith("unseen") else None)
    view = SightView(world, 640, 480, sight)

    def truth_fn(goal):
        out = {}
        for r in goal.relations:
            true = replace(r, obj=who.get(r.obj, r.obj), to=who.get(r.to, r.to), objs=tuple(who.get(o, o) for o in r.objs))
            try:
                out[r.key()] = bool(check_truth(true, world)[0])
            except KeyError:
                out[r.key()] = False
        return out

    def attach(publish):
        def on_grasp(name, g, k):
            view.grip = g
            view.look()
            publish("grip", object=name, attempt=k, width_mm=round(1000 * g.width), score=round(float(g.score), 2), height_mm=round(1000 * g.low))
        sk.on_grasp = on_grasp
        inner, pick = sight.on_look, ex.skills

        def looked(s):
            inner(s)
            view.look()
            last = s.eyes.log[-1] if s.eyes.log else {}
            publish("look", names=[c.label for c in s.last_candidates], find_s=last.get("find_s", 0), trace_s=last.get("trace_s", 0))
        sight.on_look = looked

        def with_check(fn, name):
            def run(args):
                r = fn(args)
                view.grip = None
                view.look()
                if name in ("pick", "make_room") and sk.last_depth.get("log"):
                    publish("grip_check", object=args.get("object", ""), tries=[dict(held=t["held"], gap_mm=t["gap_home"], still_there=t["there"]) for t in sk.last_depth["log"]])
                return r
            return run
        for k in list(pick):
            pick[k] = with_check(pick[k], k)

    session = Session(client, ex, scene_fn, truth_fn, now=lambda: world.data.time, positions_fn=lambda: {k: tuple(v) for k, v in model.xy.items()}, order=order,
                      after_stop=lambda: sk.recover({}), guard=Guard(sight), fresh=fresh)
    st = Stack(session, layout, lambda: sk.recover({}), arm, lambda: (view.overhead(zoom=1.15), view.third()), view.look, None, tuple(world.containers),
               {"seed": seed, "objects": objects or "hero", "mode": "camera only", "arm": "UR5e", "eyes": "stand-in" if stub else "DeepSeek + SAM 2"}, eyes=eyes if not stub else None, attach=attach)
    st.skills, st.sight, st.who = sk, sight, who
    return st
