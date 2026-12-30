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
from PIL import Image

from ..viz import project
from .runtime import Stack

VIEWS = ("top", "wrist", "three")
SIZE = {"top": (1280, 960), "wrist": (768, 504), "three": (1280, 960)}


SHADOWS = 0                                            # in the live pictures only


class Views:
    """The pictures the page asks for, and only those (each costs time that the arm waits for). Names and outlines go to the page as numbers, and it draws them."""

    def __init__(self, world):
        import mujoco
        self.w, self.want = world, ["top", "wrist"]
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.40, 0.0, 0.12]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.45, 205, -26

    def choose(self, views) -> None:
        self.want = [v for v in VIEWS if v in views]

    def __call__(self) -> dict:
        import mujoco
        out = {}
        for v in self.want:
            w, h = SIZE[v]
            r = self.w._renderer(h, w)
            r.update_scene(self.w.data, camera={"top": "overhead", "wrist": "wrist", "three": self.cam}[v])
            f = r.scene.flags
            was, f[mujoco.mjtRndFlag.mjRND_SHADOW] = int(f[mujoco.mjtRndFlag.mjRND_SHADOW]), SHADOWS       # HEED's own pictures share this renderer: put it back
            try:
                out[v] = Image.fromarray(r.render().copy())
            finally:
                f[mujoco.mjtRndFlag.mjRND_SHADOW] = was
        return out

    def pixel(self, p) -> list[int]:
        """Where a point of the world is in the top picture."""
        w, h = SIZE["top"]
        K = self.w.render("overhead").intrinsics if not hasattr(self, "_K") else self._K
        self._K = K
        c = self.w.cfg["sim"]["cameras"]["overhead"]
        return [round(float(v)) for v in project(np.asarray(p, float), *self.w.camera_pose("overhead"), K, w / c["width"], h / c["height"])]


def _thin(p: np.ndarray, tol: float) -> np.ndarray:
    """Leave out the corners of a line that lie closer than tol to the straight way (Douglas-Peucker)."""
    if len(p) < 3:
        return p
    a, b = p[0].astype(float), p[-1].astype(float)
    n = np.array([a[1] - b[1], b[0] - a[0]])
    off = np.abs((p - a) @ n) / np.linalg.norm(n) if np.linalg.norm(n) > 0 else np.linalg.norm(p - a, axis=1)
    k = int(off.argmax())
    return np.concatenate([_thin(p[: k + 1], tol)[:-1], _thin(p[k:], tol)]) if off[k] > tol else p[[0, -1]]


def outline(mask: np.ndarray, scale: float, tol: float = 0.7) -> list:
    """The outline of a thing as a polygon in pixels of the top picture: walks along the edges between its pixels and the others, keeps the longest round."""
    m = np.pad(mask.astype(bool), 1)
    nxt: dict = {}
    for (dy, dx), (a, b) in {(-1, 0): ((0, 0), (0, 1)), (0, 1): ((0, 1), (1, 1)), (1, 0): ((1, 1), (1, 0)), (0, -1): ((1, 0), (0, 0))}.items():      # clockwise
        for y, x in np.argwhere(m & ~np.roll(m, (-dy, -dx), (0, 1))):
            nxt.setdefault((y + a[0], x + a[1]), []).append((y + b[0], x + b[1]))
    best: list = []
    while nxt:
        start = p = next(iter(nxt))
        walk = [p]
        while p in nxt:
            q = nxt[p].pop()
            if not nxt[p]:
                del nxt[p]
            p = q
            walk.append(p)
            if p == start:
                break
        best = max(best, walk, key=len)
    w = np.array(best)
    k = int(np.linalg.norm(w - w[0], axis=1).argmax())
    c = np.concatenate([_thin(w[: k + 1], tol)[:-1], _thin(w[k:], tol)])
    return [[round((int(x) - 1) * scale), round((int(y) - 1) * scale)] for y, x in c]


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
    from ..core.relations import Relation
    from ..llm.scene import _where
    from ..perception.memory import Diary
    from ..core.guard import Guard
    from ..core.results import FailureCode, SkillResult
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
    sight.gripping = lambda: abs(float(arm.get_joint_targets()[-1]) - arm.gripper_open) > 0.05 and sk._gap_mm(float(arm.get_joint_state().position[-1])) > 1.2
    model = WorldModel(world, sight, look=lambda: None if sight.clear() or sk.held is not None else sk.recover({}))
    model.free_look = True
    model.believed = sight.believed
    sk.trust_fingers = True
    x, y, r = 0.30, 0.45, 0.62                                                # where a row may lie: the part of the table where the arm grasps from above
    sk.row_area = (x, 0.56, -y, y)
    sk.in_reach = lambda xy: 0.28 <= float(np.hypot(*np.asarray(xy, float)[:2])) <= r and float(np.asarray(xy)[0]) > 0.15
    sk.world_model = model
    state = PerceptionState(model)
    skills = {k: v for k, v in sk.as_dict().items() if k != "nudge"}          # nudge was made for the SO-101 and asks the simulator; make_room pushes when it must
    ex = Executive(skills, state, dossier=Dossier(state, locate=sk.plan_locate, holding=sk.holding, reach=sk.can_reach), max_replans=replans)

    def precheck(rel):
        if rel.rel != "inside" or rel.to not in world.containers:
            return None
        model.snapshot()
        _, above = model.free_spot(rel.to, sk._size(rel.obj)["_extent"])
        if above <= sk.full_above:
            return None
        return SkillResult.fail("place", {"object": rel.obj, "container": rel.to}, FailureCode.CONTAINER_FULL, visual_diff=f"the {rel.to} is full: {rel.obj} would lie above its rim and fall out",
                                retry_suggestion=f"another container for {rel.obj}, or take something out of the {rel.to} first")
    ex.precheck = precheck
    diary = Diary()
    cut_off: list = []
    who: dict[str, str] = {}                                                  # HEED's name -> the simulator's, for the verdict that is only shown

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
        model._snap, model.new_eyes = None, True

    def layout(seed_, names_):
        if names_ and names_[0].startswith("unseen"):
            names_ = None                                                     # which scans there are is fixed at the start
        world.reset(seed_, names_)
        world.step(0.5)
        sight.forget()
        who.clear()
        for d in (model.placed, model.filled, model.rise, model.level, model.area, model.top, model.xy, model.stack, model.spot, model.seq):
            d.clear()
        diary.clear()
        cut_off.clear()
        sk.dug.clear()
        sk.notes.clear()
        for r in [r for r in world.regions if r.startswith("where_")]:
            del world.regions[r]
        model._snap = None
        sk.recover({})

    layout(seed, [o.strip() for o in objects.split(",")] if objects and objects not in ("all", "hero") and not objects.startswith("unseen") else None)
    views = Views(world)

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
            u = np.array([np.cos(g.az), np.sin(g.az), 0.0]) * (g.width + g.spare) / 2
            at = np.array([g.x, g.y, g.low + 0.02])
            publish("grip", object=name, attempt=k, width_mm=round(1000 * g.width), score=round(float(g.score), 2), fingers=[views.pixel(at - u), views.pixel(at + u)])
            publish("step", box="move")
        sk.on_grasp = on_grasp
        sk.on_step = lambda box, **facts: publish("step", box=box, **facts)
        inner = sight.on_look

        def looked(s):
            inner(s)
            frame = s._last[0]
            scale = SIZE["top"][0] / frame.rgb.shape[1]
            last = s.eyes.log[-1] if s.eyes.log else {}
            things = [dict(id=c.label, outline=outline(c.mask, scale)) for c in s.last_candidates if c.label != "unknown" and c.mask.any()]
            boxes = []
            for n, c in world.containers.items():
                x, y = c["center"]
                r = np.full(2, c["inner_radius"]) if c["shape"] == "circle" else np.asarray(c["inner_half"], float)
                p = [views.pixel([x + i * r[0], y + j * r[1], c["rim_z"]]) for i, j in ((-1, -1), (1, 1))]
                boxes.append(dict(id=n, x0=min(p[0][0], p[1][0]), y0=min(p[0][1], p[1][1]), x1=max(p[0][0], p[1][0]), y1=max(p[0][1], p[1][1])))
            publish("look", names=[t["id"] for t in things], things=things, containers=boxes, size=SIZE["top"], find_s=last.get("find_s", 0), trace_s=last.get("trace_s", 0))
        sight.on_look = looked

        def told(fn, name):
            first = {"pick": "grip", "make_room": "room"}.get(name)

            def run(args):
                if first:
                    publish("step", box=first, object=args.get("object", ""))
                elif name.startswith("place") or name == "push_to":
                    publish("step", box="move", placing=True)
                r = fn(args)
                if name in ("pick", "make_room") and sk.last_depth.get("log"):
                    publish("grip_check", object=args.get("object", ""), tries=[dict(held=t["held"], gap_mm=t["gap_home"], still_there=t["there"]) for t in sk.last_depth["log"]])
                publish("step", box="others")
                return r
            return run
        for k in list(ex.skills):
            if k != "recover":
                ex.skills[k] = told(ex.skills[k], k)

    sight.hidden = model.inside_estimate

    def state():
        """{name: (place, (x, y))} of what the camera knows now, for the diary."""
        _, table, _ = model.snapshot()
        out = {c.label: ("table", (float(c.centroid[0]), float(c.centroid[1]))) for c in table if c.label and c.label != "unknown"}
        out.update({o: (box, None) for o, box in model.believed.items()})
        return out

    def words(place, xy):
        if place != "table":
            return f"the {place}"
        where = _where(xy, (0.38, 0.52))
        return f"the table ({where})"

    def old_places(now):
        for r in [r for r in world.regions if r.startswith("where_")]:
            del world.regions[r]
        out = {}
        for name, (n, xy) in diary.old_places(now).items():
            region = f"where_{name}_was"
            world.regions[region] = (xy[0] - 0.035, xy[0] + 0.035, xy[1] - 0.035, xy[1] + 0.035)
            out[region] = f"{name} stood there, {_where(xy, (0.38, 0.52))}, before command {n}"
        return out

    def scene_with_memory():
        now = state()
        old = old_places(now)
        d = scene_fn()
        d.history, d.old_places = tuple(diary.lines(words)), old
        return d

    def fresh_with_memory():
        fresh()
        sk.dug.clear()
        sk.notes.clear()
        now = state()
        if cut_off:                                           # stopped half way: what has moved since is HEED's doing
            diary.ended(now, cut_off.pop())
            cut_off.clear()
        diary.began(now)

    def after_run(sentence):
        now = state()
        for n, box in sk.dug:                                  # said only as far as the camera confirms it
            back = now.get(n, ("",))[0] == box
            sk.notes.append(f"I lifted the {n.replace('_', ' ')} out of the {box} to get at what was under it" + (", and put it back." if back else "; it is still out."))
        sk.dug.clear()
        diary.ended(now, sentence)
        notes, sk.notes = list(sk.notes), []
        return notes

    def afterwards(goal):
        mine = {r.obj for r in goal.relations}
        sk.dug[:] = [(n, box) for n, box in sk.dug if n not in mine]
        return [Relation("inside", n, box) for n, box in sk.dug]
    ex.afterwards = afterwards

    session = Session(client, ex, scene_with_memory, truth_fn, now=lambda: world.data.time, positions_fn=lambda: {k: tuple(v) for k, v in model.xy.items()}, order=order,
                      after_stop=arm.stop, guard=Guard(sight), fresh=fresh_with_memory)
    session.after_run = after_run
    session.on_stopped = cut_off.append
    st = Stack(session, layout, lambda: sk.recover({}), arm, views, None, None, tuple(world.containers),
               {"seed": seed, "objects": objects or "hero", "mode": "camera only", "arm": "UR5e", "eyes": "stand-in" if stub else "DeepSeek + SAM 2"}, eyes=eyes if not stub else None, attach=attach, views=views.choose)
    st.skills, st.sight, st.who = sk, sight, who
    return st
