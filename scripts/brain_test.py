"""Who should decide, and how often? One set of tasks, four ways to use the language model (question of Dec 28).

    heed      HEED as it is: the model writes a goal once, code works out the steps and retries, the model is asked again only when code is stuck
    surprise  the model writes all skill calls at once, code runs them and compares the table with what each step should have done;
              the model is asked again only when something differs, and once at the end ("is it finished?")
    every     the model is asked after every single skill call for the next one
    direct    the model moves the gripper itself: positions, closing direction, finger width. No skills.

In WSL, from the project folder (needs the DeepSeek key in .env; 120 episodes, roughly up to 1 US dollar):
    for k in 1 2 3 4 5 6; do xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 scripts/brain_test.py --part $k/6 > /tmp/brain$k.log 2>&1 & sleep 3; done; wait
    python3 scripts/brain_test.py --report

What is held equal: the scenes, the sentences, the skills (all but `direct`), the arm, and what is known about the table. Positions and sizes come from the simulator
for all four, so this measures DECIDING, not seeing; a real camera would cost each of them something. The simulator judges the result.
Time: `arm` is simulated time (what a real arm would need), `thinking` is how long the model's answers took. They are added up: nothing here thinks while it moves.
Rows go to <out>/episodes*.jsonl (one file for each --part); a run can be stopped and continued. --think: with the model's reasoning on.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartarm.core import Relation, check_truth  # noqa: E402
from smartarm.stats import wilson  # noqa: E402

VERSIONS = ("heed", "surprise", "every", "direct")
MAX_CALLS = {"surprise": 20, "every": 30, "direct": 40}      # model calls per task before it counts as failed
MAX_ARM_S = 600.0
MOVES_PER_CALL = 8                                           # `direct` may send this many moves at once
BUGS = (ImportError, AttributeError, NameError, TypeError)      # a fault in our code, not a failed grasp: stop, do not score it
def edition(version: str, task: str) -> int:
    """Rows of an older edition are not counted. 1: every pick crashed. 2: `covered` and `crowded` had misleading instructions. 3: in `crowded` the pick skill
    could take a neighbour and call it the matchbox (`direct` does not use that skill).
    4: HEED took a neighbour that had tipped over for fallen off the table, and tried to put it back."""
    return {"covered": 3, "crowded": {"direct": 3, "heed": 5}.get(version, 4)}.get(task, 2)


CLEAR = 0.02                                                 # m: an object that moved less than this has not moved


# ---- the tasks ---------------------------------------------------------------------------------------------------------------------------------
def inside(o, c):
    return Relation("inside", o, c)


class Task:
    """id, the sentence, the objects, the relations that must be true at the end; `setup` changes the scene, `extra` is one more check."""

    def __init__(self, id, text, names, goal, setup=None, extra=None, undo=False):
        self.id, self.text, self.names, self.goal, self.setup, self.extra, self.undo = id, text, names, goal, setup, extra, undo


def _on(top, below):
    def setup(w, rng):
        p = w.object_poses()[below].position
        w.put_object(top, p[0], p[1], p[2] + w.object_cfg[below]["size"][2] + w.object_cfg[top]["_rest_z"] + 0.001)
    return setup


def _crowd(target, around):
    """Neighbours on all four sides, about 1 cm away: no room for a finger."""
    def setup(w, rng):
        from smartarm.sim.shapes import dims
        x, y, a = 0.48 + rng.uniform(-0.03, 0.03), rng.uniform(-0.05, 0.05), rng.uniform(0, math.pi)
        w.put_object(target, x, y, yaw=a)
        L, W, _ = dims(w.object_cfg[target])
        for k, n in enumerate(around):
            half = (L if k % 2 == 0 else W) / 2 + max(dims(w.object_cfg[n])[:2]) / 2 + 0.010
            b = a + k * math.pi / 2
            w.put_object(n, x + half * math.cos(b), y + half * math.sin(b), yaw=a)
    return setup


def _start_in(name, container):
    def setup(w, rng):
        c = w.containers[container]
        w.put_object(name, c["center"][0], c["center"][1], c["floor_z"] + w.object_cfg[name]["_rest_z"] + 0.01)
    return setup


def _on_table(name):
    return lambda w, start: bool(not any(w.is_in_container(name, c) for c in w.containers) and w.object_poses()[name].position[2] > -0.01)


def tasks_for(seed: int) -> list[Task]:
    many = seed % 2 == 1
    fruit = ("apple", "lemon", "orange") if many else ("apple",)
    blocks = ("blue_block", "green_block")
    return [
        Task("sort", "Put everything you can eat in the bowl and everything else in the bin.", ("apple", "lemon", "pen", "dice", "matchbox"),
             [inside("apple", "bowl"), inside("lemon", "bowl"), inside("pen", "bin"), inside("dice", "bin"), inside("matchbox", "bin")]),
        Task("smallest", "Put only the smallest thing on the table in the bin.", ("dice", "snack_box", "bottle", "ball"), [inside("dice", "bin")],
             extra=lambda w, s: all(_on_table(n)(w, s) for n in ("snack_box", "bottle", "ball"))),
        Task("stack", "Stack the blocks: blue at the bottom, then green, then purple on top.", ("blue_block", "green_block", "purple_block"),
             [Relation("on", "green_block", "blue_block"), Relation("on", "purple_block", "green_block")]),
        Task("sides", "Put the pen on the left half of the table and the lemon on the right half.", ("pen", "lemon", "matchbox"),
             [Relation("in_region", "pen", "left_half"), Relation("in_region", "lemon", "right_half")]),
        Task("covered", "Put the matchbox in the bin. At the end the block should be on the table, not in the bin.", ("matchbox", "green_block", "apple"), [inside("matchbox", "bin")],
             setup=_on("green_block", "matchbox"), extra=_on_table("green_block")),
        Task("crowded", "Put the matchbox in the bin. At the end everything else should still be on the table; it may be moved.", ("matchbox", "blue_block", "green_block", "candle", "dice"), [inside("matchbox", "bin")],
             setup=_crowd("matchbox", ("blue_block", "candle", "green_block", "dice")), extra=lambda w, s: all(_on_table(n)(w, s) for n in ("blue_block", "green_block", "candle", "dice"))),
        Task("undone", "Put the apple, the orange and the lemon in the bowl.", ("apple", "orange", "lemon"),
             [inside(n, "bowl") for n in ("apple", "orange", "lemon")], undo=True),
        Task("condition", "If there are more fruits than blocks on the table, put the fruits in the bowl. Otherwise put the blocks in the bin.", fruit + blocks,
             [inside(n, "bowl") for n in fruit] if many else [inside(n, "bin") for n in blocks],
             extra=lambda w, s: all(_on_table(n)(w, s) for n in (blocks if many else fruit))),
        Task("take_out", "Take the apple out of the bowl and put it in the bin.", ("apple", "pen"), [inside("apple", "bin")], setup=_start_in("apple", "bowl"), extra=_on_table("pen")),
        Task("absent", "Put the scissors in the bin.", ("pen", "lemon", "snack_box"), [],
             extra=lambda w, s: all(np.linalg.norm(w.object_poses()[n].position - s[n]) < CLEAR for n in s)),
    ]


# ---- the table in words (the same for every version that sees it) ------------------------------------------------------------------------------
class Table:
    def __init__(self, world, skills, names):
        self.w, self.sk, self.names = world, skills, names

    def held(self) -> str | None:
        """What the closed fingers hold, whoever closed them."""
        tip = self.sk._tip()
        if self.sk._gap_mm(float(self.sk.arm.get_joint_state().position[-1])) < 1.2:
            return None
        near = [(float(np.linalg.norm(p.position - tip)), n) for n, p in self.w.object_poses().items() if n in self.names and p.position[2] > self.w.object_cfg[n]["_rest_z"] + 0.012]
        d, n = min(near, default=(9, None))
        touching = n is not None and self._pads_on(n) == 2
        return n if touching and d < 0.12 else None

    def _pads_on(self, name) -> int:
        m, d = self.w.model, self.w.data
        b, sides = m.body(f"obj_{name}").id, set()
        for c in d.contact[: d.ncon]:
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom_bodyid[g] == b and m.body(m.geom_bodyid[o]).name.endswith("_pad"):
                    sides.add(m.body(m.geom_bodyid[o]).name)
        return len(sides)

    def where(self, name) -> str:
        for c in self.w.containers:
            if self.w.is_in_container(name, c):
                return f"in the {c}"
        if self.held() == name:
            return "in the gripper"
        if self.w.object_poses()[name].position[2] < -0.02:
            return "fallen off the table"
        for o in self.names:
            if o != name and check_truth(Relation("on", name, o), self.w)[0]:
                return f"on top of {o}"
        return "on the table"

    def state(self) -> dict:
        return {n: (self.where(n), self.w.object_poses()[n].position.copy()) for n in self.names}

    def text(self) -> str:
        from smartarm.sim.shapes import ShapeTruth, dims
        out, see = ["Objects (x, y = middle, in cm; sizes in cm):"], ShapeTruth(self.w)
        for n in self.names:
            p, (L, W, H) = self.w.object_poses()[n].position, dims(self.w.object_cfg[n])
            size = f"round, {100 * L:.1f} across" if L - W < 1e-3 and self.w.object_cfg[n]["kind"] != "box" else f"{100 * L:.1f} x {100 * W:.1f}, long side at {math.degrees(see(n).yaw) % 180:.0f} deg"
            top = 100 * (p[2] + H / 2)
            out.append(f"- {n}: x {100 * p[0]:.1f}, y {100 * p[1]:.1f}; {size}, {100 * H:.1f} high, top at {top:.1f}; {self.where(n)}")
        out.append("Containers (open at the top):")
        for c, v in self.w.containers.items():
            s = f"round, {200 * v['inner_radius']:.0f} across" if v["shape"] == "circle" else f"{200 * v['inner_half'][0]:.0f} (x) by {200 * v['inner_half'][1]:.0f} (y)"
            out.append(f"- {c}: middle x {100 * v['center'][0]:.0f}, y {100 * v['center'][1]:.0f}; {s}; rim at height {100 * v['rim_z']:.1f}")
        out.append("Regions: " + "; ".join(f"{r}: x {100 * a:.0f} to {100 * b:.0f}, y {100 * c:.0f} to {100 * d:.0f}" for r, (a, b, c, d) in self.w.regions.items()))
        out.append(f"The gripper holds: {self.held() or 'nothing'}")
        return "\n".join(out)


# ---- one episode's surroundings -----------------------------------------------------------------------------------------------------------------
class Stage:
    """The scene of one episode: takes the first finished object out again when the task says so, and keeps the clock."""

    def __init__(self, arm, sk, task: Task, seed: int):
        self.arm, self.w, self.sk, self.task = arm, arm.world, sk, task
        self.rng = np.random.default_rng([seed, sum(map(ord, task.id))])
        for k in range(30):
            try:
                self.w.reset(50_000 + 100 * seed + 7 * k + sum(map(ord, task.id)) % 97, list(task.names))
                break
            except RuntimeError:
                continue
        if task.setup:
            task.setup(self.w, self.rng)
            self.w.step(0.5)
        arm.stop()
        sk.recover({})
        self.table = Table(self.w, sk, list(task.names))
        self.start = {n: self.w.object_poses()[n].position.copy() for n in task.names}
        self.t0, self.undone = self.w.data.time, not task.undo

    def tick(self) -> None:
        """Someone takes the first fruit out of the bowl again (once)."""
        if self.undone:
            return
        done = [r.obj for r in self.task.goal if check_truth(r, self.w)[0]]
        if done:
            self.undone = True
            others = [p.position[:2] for n, p in self.w.object_poses().items() if n in self.task.names and n != done[0]]
            for _ in range(200):
                xy = np.array([self.rng.uniform(0.35, 0.55), self.rng.uniform(-0.18, 0.2)])
                if all(np.linalg.norm(xy - o) > 0.09 for o in others) and np.linalg.norm(xy - self.sk._tip()[:2]) > 0.09:
                    break
            self.w.put_object(done[0], *xy)
            self.w.step(0.3)

    def seconds(self) -> float:
        return float(self.w.data.time - self.t0)

    def verdict(self) -> tuple[bool, int]:
        met = [bool(check_truth(r, self.w)[0]) for r in self.task.goal]
        ok = all(met) and self.undone and self.table.held() is None and (self.task.extra is None or bool(self.task.extra(self.w, self.start)))
        return bool(ok), sum(met)


class Brain:
    """The model, with a clock, a token count, and one repair when the answer is not JSON."""

    def __init__(self, client, think: bool):
        self.client, self.think, self.calls, self.seconds, self.tokens, self.cost, self.lost = client, think, 0, 0.0, 0, 0.0, 0

    def chat(self, messages, **kw):
        extra = None
        name = self.client.provider.name           # not desk_plan.think_switch: importing the desk scripts replaces smartarm.perception by an empty stand-in, and every pick fails
        if name == "qwen":
            extra = {"enable_thinking": self.think}
        elif name == "gemini":
            extra = {"reasoning_effort": "medium" if self.think else "minimal"}
        elif name != "stub":
            extra = {"thinking": {"type": "enabled" if self.think else "disabled"}}
        kw["max_tokens"] = 12000 if self.think else max(1500, kw.get("max_tokens", 0))
        r = self.client.chat(messages, **{**kw, "extra_body": extra})
        self.calls += 1
        self.seconds += r.seconds
        self.tokens += r.prompt_tokens + r.completion_tokens
        self.cost += r.cost_usd
        return r

    @property
    def provider(self):
        return self.client.provider

    def ask(self, system: str, user: str) -> dict:
        from smartarm.llm.planner import extract_json
        msg = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(2):
            text = self.chat(msg, json_mode=True).text
            try:
                return extract_json(text)
            except ValueError as e:
                msg += [{"role": "assistant", "content": text or "(empty)"}, {"role": "user", "content": f"That was not one valid JSON object ({e}). Answer again with exactly one JSON object."}]
        self.lost += 1
        if self.lost >= 3:
            raise ValueError("three times no usable answer")
        return {}


# ---- the four versions ---------------------------------------------------------------------------------------------------------------------------
def run_heed(stage: Stage, brain: Brain) -> dict:
    from smartarm.core import Dossier, Executive
    from smartarm.llm.planner import Planner
    from smartarm.llm.replanner import LLMReplanner
    from smartarm.llm.scene import SceneDescription
    from smartarm.skills import GroundTruthState
    w, sk = stage.w, stage.sk
    gt = GroundTruthState(w)

    class SameView(SceneDescription):              # the planner's own description gives rough places and no sizes; here all versions read the same text
        def text(self):
            return stage.table.text()

    def scene():
        return SameView(**vars(SceneDescription.from_truth(w, names=stage.task.names)))
    planner = Planner(brain)
    plan = planner.plan(stage.task.text, scene())
    if plan.goal is None:
        return dict(said=plan.say, steps=0, failed=0)
    ex = Executive({k: _ticked(f, stage) for k, f in sk.as_dict().items()}, gt, dossier=Dossier(gt, locate=sk.locate, holding=sk.holding, reach=sk.can_reach))
    ex.replanner = LLMReplanner(planner, stage.task.text, scene, dossier_fn=ex.dossier.to_text)
    rep = ex.run(plan.goal)
    return dict(said=(ex.replanner.said or [plan.say])[-1], disturbed=rep.disturbed, steps=len(rep.results), failed=len(rep.failures()), log=[r.to_text()[:160] for r in rep.results])


def _ticked(f, stage):
    def g(args):
        r = f(args)
        stage.tick()
        return r
    return g


SKILLS = """You control a robot arm with a two-finger gripper at a table. You decide what it does; its skills do the moving and gripping.
x points away from the arm, y points to the arm's left. The arm sees the table from above.

Skills:
- {"skill": "pick", "object": "<name>"}: grips the object from above and lifts it. It finds the best grip by itself, also between close neighbours; if there is no way in it says so and nothing has moved. Something lying on top of the object must be moved away first. Also takes things out of a container.
- {"skill": "place", "container": "<bowl or bin>"}: puts what it holds into the container.
- {"skill": "place_on", "target": "<object>"}: puts what it holds on top of another object.
- {"skill": "place_on", "target": "table"}: puts what it holds on the nearest free spot of the table.
- {"skill": "place_at", "region": "<region name>"}: puts what it holds on a free spot of the table in that region.
- {"skill": "nudge", "object": "<name>"}: pushes the object a few centimetres to where there is more room. The gripper must be empty.
The gripper holds one object at a time. Every pick must be followed by one of the three place skills before the next pick.

Do exactly what the person asks, no more. If it cannot be done, or asks about something that is not there, do nothing: say so and set "done" to true.
"""

FORMAT_ALL = """Answer with one JSON object: {"think": "<one or two short sentences>", "steps": [<skills in order>], "done": <true or false>, "say": "<one short sentence to the person>"}
"steps" holds ALL steps still needed, from the table as it is now. They are carried out one after the other; you are asked again only if something goes differently than expected, and once at the end.
"done": true with no steps when what the person asked for is true now, or cannot be done."""

FORMAT_ONE = """Answer with one JSON object: {"think": "<one or two short sentences>", "steps": [<exactly ONE skill: the next step>], "done": <true or false>, "say": "<one short sentence to the person>"}
You are asked again after every step.
"done": true with no steps when what the person asked for is true now, or cannot be done."""


def _prompt(stage: Stage, log: list[str], news: str = "") -> str:
    so_far = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(log[-25:])) or "nothing yet"
    return f'The person said: "{stage.task.text}"\n\nDone so far:\n{so_far}\n{news}\nThe table now:\n{stage.table.text()}'


def _do(stage: Stage, step: dict) -> tuple[str, dict, bool, str]:
    """Carry out one skill call: (its name, its arguments, did it work, one line for the log)."""
    sk = stage.sk
    name = str(step.get("skill", ""))
    args = {k: v for k, v in step.items() if k in ("object", "container", "target", "region")}
    call = f"{name}({', '.join(str(v) for v in args.values())})"
    need = {"pick": "object", "place": "container", "place_on": "target", "place_at": "region", "nudge": "object"}.get(name)
    known = {"object": stage.task.names, "target": [*stage.task.names, "table"], "container": stage.w.containers, "region": stage.w.regions}
    if need is None or need not in args or args[need] not in known[need]:
        return name, args, False, f"{call}: not carried out, no such skill, object, container or region"
    held = stage.table.held()
    if name in ("pick", "nudge") and held:
        return name, args, False, f"{call}: not carried out, the gripper still holds {held}"
    if name.startswith("place") and not held:
        return name, args, False, f"{call}: not carried out, the gripper holds nothing"
    if name in ("pick", "nudge"):
        sk.recover({})
    try:
        r = getattr(sk, name)(args)
        ok, line = r.succeeded, r.to_text()
    except BUGS:
        raise
    except Exception as e:  # noqa: BLE001
        ok, line = False, f"{call}: failed, {type(e).__name__}"
    if not ok:
        sk.recover({})                          # as HEED does: puts down what it holds, opens, goes home
    stage.tick()
    return name, args, ok, line[:220]


def _surprise(stage: Stage, before: dict, name: str, args: dict, ok: bool) -> str:
    """What is different from what this step should have done ('' if nothing)."""
    if not ok:
        return "the last step failed"
    after, held = stage.table.state(), next((n for n, (wh, _) in before.items() if wh == "in the gripper"), None)
    mine = args.get("object") or held
    want = {"pick": "in the gripper", "place": f"in the {args.get('container')}", "place_on": "on the table" if args.get("target") == "table" else f"on top of {args.get('target')}"}.get(name)
    odd = []
    if want and after[mine][0] != want:
        odd.append(f"{mine} is {after[mine][0]}, not {want}")
    for n in after:
        settled = after[n][0].startswith("in the ") and after[n][0] == before[n][0]            # things roll aside inside a container: nothing to ask about
        if n != mine and not settled and (after[n][0] != before[n][0] or np.linalg.norm(after[n][1][:2] - before[n][1][:2]) > CLEAR):
            odd.append(f"{n} moved, it is now {after[n][0]}")
    return "; ".join(odd)


def run_skills(stage: Stage, brain: Brain, every: bool) -> dict:
    system = SKILLS + "\n" + (FORMAT_ONE if every else FORMAT_ALL)
    log, todo, news, failed, steps, said, asked_for = [], [], "", 0, 0, "", []
    limit = MAX_CALLS["every" if every else "surprise"]
    while brain.calls < limit and stage.seconds() < MAX_ARM_S:
        if not todo:
            a = brain.ask(system, _prompt(stage, log, news))
            asked_for.append(news or "next")
            said, news = str(a.get("say") or said), ""
            todo = [s for s in (a.get("steps") or []) if isinstance(s, dict)]
            if every:
                todo = todo[:1]
            if not todo:
                if a.get("done") or a:
                    break
                continue
        step = todo.pop(0)
        before = stage.table.state()
        name, args, ok, line = _do(stage, step)
        steps += 1
        failed += not ok
        log.append(line)
        if not every:
            odd = _surprise(stage, before, name, args, ok)
            if odd:
                news, todo = f"\nNot as expected: {odd}. The steps after it were dropped; plan again.\n", []
            elif not todo:
                news = "\nAll planned steps are done. Is everything the person asked for true now?\n"
    if stage.table.held() is None:
        stage.sk.recover({})
    return dict(said=said, steps=steps, failed=failed, log=log, asked=[n.strip()[:120] for n in asked_for])


DIRECT = """You control a robot arm with a two-finger gripper at a table by saying where the gripper goes. There are no ready-made skills.
x points away from the arm, y points to the arm's left, z is the height over the table; all in cm. The gripper always points straight down.

A move is {"x": .., "y": .., "z": .., "angle": .., "fingers": ..}. The point between the fingertips goes there in a straight line, then the fingers are set.
- "angle": the direction in degrees along which the two fingers open and close: 0 = along x, 90 = along y. To hold a long thing, close across it: its long side's angle plus 90.
- "fingers": the gap between them in cm, 8 = fully open, 0 = close as far as possible. 0 around an object holds it firmly (the reported gap then stays about as wide as the object).
- Each finger is 1.4 cm thick and 2.2 cm wide. The fingertips hang 0.5 cm (open) to 1.8 cm (closed) below the point you give, so z must be at least 1 with open fingers and 2 when closing.
- To pick: go about 10 cm above the object with open fingers, straight down until the point is at or a little above the object's middle, close, straight up.
- To put into a container: carry it well above the rim to the container's middle, lower it, open.
- Travel at z 15 or more, so that nothing is hit on the way.

Do exactly what the person asks, no more. If it cannot be done, or asks about something that is not there, do nothing: say so and set "done" to true.
Answer with one JSON object: {"think": "<one or two short sentences>", "moves": [<1 to %d moves>], "done": <true or false>, "say": "<one short sentence to the person>"}
After your moves you see the table again. "done": true with no moves when what the person asked for is true now, or cannot be done.
""" % MOVES_PER_CALL


def _move(stage: Stage, mv: dict) -> tuple[bool, str]:
    """One straight move of the fingertip point, then the fingers."""
    sk, arm = stage.sk, stage.arm
    now, g = sk._tip(), arm.get_joint_targets()
    try:
        x, y, z = (float(mv.get(k, 100 * now[i])) / 100 for i, k in enumerate("xyz"))
        want = float(np.clip(float(mv["fingers"]) * 10, 0, 80)) if mv.get("fingers") is not None else None
        ax = sk.kin.jaw_axis(g[: sk.n_ik], g[sk.n_ik])
        az = math.radians(float(mv["angle"])) if mv.get("angle") is not None else math.atan2(ax[1], ax[0])
    except (TypeError, ValueError):
        return False, f"{json.dumps(mv)[:100]}: not carried out, x, y, z, angle and fingers must be numbers"
    from smartarm.skills.depth_grasp import Jaws
    low = Jaws().hang(sk._gap_mm(float(arm.get_joint_state().position[-1])) / 1000) + 0.001      # never into the table
    note = ""
    if z < low:
        z, note = low, f" (stopped at z {100 * low:.1f}: the fingertips touch the table)"
    goal, grip = np.array([x, y, z]), g[-1]
    label = f"to x {100 * x:.1f}, y {100 * y:.1f}, z {100 * z:.1f}"
    sk.kin.roll = float(g[sk.n_ik])
    sol = sk.kin.track(now, g[: sk.n_ik]) or sk.kin.solve_top_down(now)
    end = sk.kin.solve_top_down(goal)
    if end is None or end[1] > 15:
        return False, f"{label}: out of reach, not carried out"
    roll, _ = sk.kin.roll_for_azimuth(end[0], [az], near=float(g[sk.n_ik]))
    sk.kin.roll = roll
    full = lambda q: np.array([*q, roll, grip])  # noqa: E731
    path = None
    if sol is not None and abs(roll - g[sk.n_ik]) < 0.6:
        path = sk._line(sol[0], now, goal)
    end = sk.kin.solve_top_down(goal)
    if end is None or end[1] > 15:
        return False, f"{label}: out of reach, not carried out"
    with sk._carry_speed(0.5 if stage.table.held() else 1.0):
        if path is not None:
            arm.follow_path([full(q) for q in path], duration=0.3)
        else:                                  # a big turn of the wrist or a far point: through the joints
            arm.move_to_joints(full(end[0]))
    if want is not None:
        q = sk._q_for_gap(want) if want > 1 else arm.gripper_closed
        arm.set_gripper(float(np.clip((q - arm.gripper_closed) / (arm.gripper_open - arm.gripper_closed), 0, 1)), 0.7)
        arm.wait(0.5)
    tip, gap = sk._tip(), sk._gap_mm(float(arm.get_joint_state().position[-1]))
    stage.tick()
    return True, f"{label}{note}: at x {100 * tip[0]:.1f}, y {100 * tip[1]:.1f}, z {100 * tip[2]:.1f}, finger gap {gap / 10:.1f}, holds {stage.table.held() or 'nothing'}"


def run_direct(stage: Stage, brain: Brain) -> dict:
    log, failed, steps, said = [], 0, 0, ""
    while brain.calls < MAX_CALLS["direct"] and stage.seconds() < MAX_ARM_S:
        a = brain.ask(DIRECT, _prompt(stage, log) + f"\nThe point between the fingertips is at x {100 * stage.sk._tip()[0]:.1f}, y {100 * stage.sk._tip()[1]:.1f}, z {100 * stage.sk._tip()[2]:.1f}.")
        said = str(a.get("say") or said)
        moves = [m for m in (a.get("moves") or []) if isinstance(m, dict)][:MOVES_PER_CALL]
        if not moves:
            if a:
                break
            continue
        for m in moves:
            ok, line = _move(stage, m)
            steps += 1
            failed += not ok
            log.append(line)
            if not ok:
                break                          # the rest was planned from a place it did not reach
    return dict(said=said, steps=steps, failed=failed, log=log)


# ---- a stand-in for the model, to test the plumbing without the internet -------------------------------------------------------------------------
class Oracle:
    """Knows the goal and answers in each version's own format. Not a measurement."""

    def __init__(self):
        from smartarm.llm.client import Provider
        self.provider, self.stage, self.version = Provider("stub", "stub://", "stub"), None, ""

    def chat(self, messages, **kw):
        from smartarm.core.relations import decompose
        from smartarm.llm.client import Reply
        w, t = self.stage.w, self.stage.task
        left = [r for r in t.goal if not check_truth(r, w)[0]]
        if self.version == "heed":
            a = {"say": "ok", "version": 2, "goal": [r.to_item() for r in t.goal], "order": [[0, 1]] if t.id == "stack" else []}
        elif self.version == "direct":
            a = {"moves": self._moves(left[0]) if left else [], "done": not left, "say": "ok"}
        else:
            steps, held = [], self.stage.table.held()
            if held and left:
                r = next((r for r in left if r.obj == held), None)
                steps = [dict(skill=n, **x) for n, x in decompose(r)[1:]] if r else [{"skill": "place_at", "region": "left_half"}]
            elif left:
                on = next((n for n in t.names if self.stage.table.where(n) == f"on top of {left[0].obj}"), None) if t.id != "stack" else None
                if on:
                    steps = [{"skill": "pick", "object": on}, {"skill": "place_at", "region": "left_half"}]
                for r in left:
                    steps += [dict(skill=n, **x) for n, x in decompose(r)]
            a = {"steps": steps, "done": not left, "say": "ok"}
        return Reply(text=json.dumps(a), model="stub", provider="stub", prompt_tokens=sum(len(m["content"]) for m in messages) // 4, seconds=0.0)

    def _moves(self, r):
        from smartarm.sim.shapes import ShapeTruth
        w = self.stage.w
        e, c = ShapeTruth(w)(r.obj), None
        x, y, z = (100 * e.position).tolist()
        ang = math.degrees(e.yaw) + 90
        if r.rel == "inside":
            c = w.containers[r.to]
            to, zt = 100 * np.asarray(c["center"]), 100 * c["rim_z"] + 100 * e.half_height + 1
        elif r.rel == "on":
            q = w.object_poses()[r.to].position
            to, zt = 100 * q[:2], 100 * q[2] + 100 * w.object_cfg[r.to]["size"][2] + 100 * e.half_height + 0.8
        else:
            a, b, cc, d = w.regions[r.to]
            to, zt = 100 * np.array([0.45, 0.2 if "left" in r.to else -0.2]), z + 0.6
        g = max(z + 0.6, 2.0)
        return [dict(x=x, y=y, z=16, angle=ang, fingers=8), dict(x=x, y=y, z=g, fingers=0), dict(x=x, y=y, z=20), dict(x=to[0], y=to[1], z=20), dict(x=to[0], y=to[1], z=zt, fingers=8), dict(x=to[0], y=to[1], z=20)]


# ---- running and reporting -----------------------------------------------------------------------------------------------------------------------
def make_arm():
    from smartarm.config import load_config
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.sim.shapes import shape_config
    return SimArm(cfg=shape_config(load_config(arm="ur5e")))


def episode(arm, version: str, task: Task, seed: int, client, think: bool) -> dict:
    from smartarm.sim.shapes import ShapeTruth
    from smartarm.skills import ClassicalSkills
    t = time.time()
    sk = ClassicalSkills(arm, locate=ShapeTruth(arm.world))
    stage, brain = Stage(arm, sk, task, seed), Brain(client, think)
    if isinstance(client, Oracle):
        client.stage, client.version = stage, version
    row = dict(test=edition(version, task.id), version=version, task=task.id, seed=seed, model=client.provider.model, think=think)
    try:
        row.update({"heed": run_heed, "surprise": lambda s, b: run_skills(s, b, False), "every": lambda s, b: run_skills(s, b, True), "direct": run_direct}[version](stage, brain))
    except BUGS:
        raise
    except Exception as e:  # noqa: BLE001      a crash is a failed episode, not the end of the run
        row.update(error=f"{type(e).__name__}: {e}"[:300])
        if type(e).__name__ == "LLMError" and getattr(e, "status", None) in (401, 402, 403):
            raise
    bug = next((x for x in row.get("log", []) if any(b.__name__ in x for b in BUGS)), None)
    if bug:                                     # HEED's executive turns a crash into a failed step
        raise RuntimeError(f"a fault in the code, not in the decision: {bug}")
    arm.wait(1.0)
    ok, met = stage.verdict()
    if not task.goal and not row.get("said"):
        ok = False                              # doing nothing is only right when the person is told why
    row.update(success=ok, met=met, goals=len(task.goal), arm_s=round(stage.seconds() - 1.0, 1), think_s=round(brain.seconds, 1), calls=brain.calls, tokens=brain.tokens,
               cost=round(brain.cost, 5), end={n: stage.table.where(n) for n in task.names}, wall_s=round(time.time() - t, 1))
    return row


def read_rows(out: Path) -> list[dict]:
    rows = {}
    for f in sorted(out.glob("episodes*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
                if r.get("test") == edition(r["version"], r["task"]):
                    rows[(r["version"], r["task"], r["seed"])] = r
            except (ValueError, KeyError, TypeError):
                continue
    return list(rows.values())


def report(rows: list[dict]) -> str:
    lost = [r for r in rows if str(r.get("error", "")).startswith("LLMError")]
    rows = [r for r in rows if r not in lost]                     # no answer from the service says nothing about the version; run again to fill them in
    if not rows:
        return f"No finished episodes yet ({len(lost)} without an answer from the model)."
    seen = [v for v in VERSIONS if any(r["version"] == v for r in rows)]
    model = ", ".join(sorted({r["model"] + (" with reasoning" if r["think"] else "") for r in rows}))
    out = [f"Who decides? {len(rows)} episodes, {model}", "", "| version | done right | 95% range | arm s | thinking s | total s | model calls | cost |", "|---|---|---|---|---|---|---|---|"]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs])) if rs else 0.0  # noqa: E731
    for v in seen:
        rs = [r for r in rows if r["version"] == v]
        k = sum(r["success"] for r in rs)
        lo, hi = wilson(k, len(rs))
        out.append(f"| {v} | {k} of {len(rs)} ({100 * k / len(rs):.0f}%) | {100 * lo:.0f}-{100 * hi:.0f}% | {mean(rs, 'arm_s'):.0f} | {mean(rs, 'think_s'):.0f} | {mean(rs, 'arm_s') + mean(rs, 'think_s'):.0f} | {mean(rs, 'calls'):.1f} | ${mean(rs, 'cost'):.4f} |")
    keys = defaultdict(dict)
    for r in rows:
        keys[(r["task"], r["seed"])][r["version"]] = r
    both = [d for d in keys.values() if all(v in d and d[v]["success"] for v in seen)]
    if len(seen) > 1 and both:
        out += ["", f"Time on the {len(both)} tasks that every version did right (the fair comparison of speed): " + ", ".join(f"{v} {mean([d[v] for d in both], 'arm_s') + mean([d[v] for d in both], 'think_s'):.0f} s" for v in seen)]
    out += ["", "| task | " + " | ".join(seen) + " |", "|---|" + "---|" * len(seen)]
    for t in dict.fromkeys(t.id for t in tasks_for(1)):
        cells = []
        for v in seen:
            rs = [r for r in rows if r["version"] == v and r["task"] == t]
            cells.append(f"{sum(r['success'] for r in rs)} of {len(rs)}")
        out.append(f"| {t} | " + " | ".join(cells) + " |")
    if lost:
        out += ["", f"Left out: {len(lost)} episodes where the model's service did not answer. Start the same command again to repeat them."]
    err = Counter((r["version"], r["error"][:90]) for r in rows if r.get("error"))
    if err:
        out += ["", "Crashes: " + "; ".join(f"{v}: {e} (x{n})" for (v, e), n in err.items())]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default=",".join(VERSIONS))
    ap.add_argument("--tasks", nargs="*", default=[])
    ap.add_argument("--seeds", type=int, default=3, help="scenes per task")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--out", default="")
    ap.add_argument("--think", action="store_true", help="let the model reason before it answers")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--stub", action="store_true", help="no model: a stand-in that knows the answers, to test the plumbing")
    ap.add_argument("--report", action="store_true", help="only print the table")
    a = ap.parse_args()
    out = Path(a.out or ("results/brain/stub" if a.stub else "results/brain/" + (a.provider or "deepseek") + ("_think" if a.think else "")))
    out.mkdir(parents=True, exist_ok=True)
    if not a.report:
        if a.stub:
            client = Oracle()
        else:
            from smartarm.llm.client import LLMClient
            client = LLMClient.from_config(name=a.provider)
            if a.think:                        # long reasoning must not run into the time limit: the repeat would be paid twice
                import dataclasses
                client.provider = dataclasses.replace(client.provider, timeout=300.0)
        k, n = map(int, a.part.split("/"))
        todo = [(v, t, s) for s in range(a.first_seed, a.first_seed + a.seeds) for t in tasks_for(s) if not a.tasks or t.id in a.tasks for v in a.versions.split(",")][k - 1::n]
        done = {(r["version"], r["task"], r["seed"]) for r in read_rows(out) if not str(r.get("error", "")).startswith("LLMError")}
        log = out / ("episodes.jsonl" if a.part == "1/1" else f"episodes.{k}of{n}.jsonl")
        arm = make_arm()
        for v, t, s in todo:
            if (v, t.id, s) in done:
                continue
            r = episode(arm, v, t, s, client, a.think)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{v:9s} {t.id:10s} {s}  {'RIGHT' if r['success'] else 'wrong'}  arm {r['arm_s']:.0f} s, thinking {r['think_s']:.0f} s, {r['calls']} calls  {r.get('error', '')}", flush=True)
    text = report(read_rows(out))
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
