"""Row 2.9: the part of the app that is not a web server. One worker thread owns the simulator (MuJoCo and its renderers must stay on one thread);
the web server only puts jobs on its queue and reads events from the bus.

`AppRuntime(factory)`: `factory()` is called ON the worker thread and returns a `Stack` (the session, how to reset the table, how to draw frames).
The real factory builds the simulator (`sim_stack` below); the tests give it a fake table, so the whole event flow is tested without a simulator.
"""
from __future__ import annotations

import dataclasses
import os
import queue
import subprocess
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from ..core import Dossier, GoalGraph
from ..session import Session, Stopped
from .events import EventBus, Scrubber
from .hooks import FrameSampler, RecordingClient, StopFlag, wrap_skills


class Busy(RuntimeError):
    pass


@dataclass
class Stack:
    session: Session
    layout: object = None              # (seed, names or None) -> None: scatter the objects again
    recover: object = None             # () -> None: arm home, gripper open
    arm: object = None                 # something with .world and .wait, for frame sampling
    frame_fn: object = None            # () -> (overhead image, third-person image)
    look: object = None                # () -> None: one robot's-view pass (outlines), done when a skill starts or ends
    leftovers_fn: object = None        # () -> [{"id", "label", "destination"}]: objects the naming policy left alone
    containers: tuple = ()
    info: dict = field(default_factory=dict)      # shown in the status bar: {"seed": ..., "objects": ...}
    eyes: object = None                # perception/eyes.py Eyes: its looks are model calls too, and are counted with the others
    views: object = None               # (names) -> None: which pictures the page is looking at, so that no others are drawn
    attach: object = None              # (publish) -> None: called once, so that the stack can tell the page what it sees and how it grips


def goal_view(goal) -> dict:
    d = goal.to_dict()
    rels = [{"index": i, "key": r.key(), "after": sorted(a for a, b in goal.order if b == i)} for i, r in enumerate(goal.relations)]
    return {"relations": rels, "goal": d, "hints": {o: list(t) for o, t in goal.hints}}


class AppRuntime:
    def __init__(self, factory, bus: EventBus | None = None, audio_dir=None, stt=None, vocabulary=()):
        self.factory, self.audio_dir, self.stt, self.vocabulary = factory, audio_dir, stt, list(vocabulary)
        self.bus = bus or EventBus()
        self.stop = StopFlag()
        self.jobs: queue.Queue = queue.Queue()
        self.stack: Stack | None = None
        self.client: RecordingClient | None = None
        self.sampler: FrameSampler | None = None
        self.busy = False
        self.ready = threading.Event()
        self.error: str | None = None
        self._approval = {"event": threading.Event(), "run": False}
        self._last_goal = None                # (goal, sentence, say) of the last command, for "carry on" after a stop
        self._stt_lock = threading.Lock()
        self.stt_state = "off" if stt is None else "loading"
        self._thread = threading.Thread(target=self._main, name="heed-worker", daemon=True)

    # ---- start / status ----------------------------------------------------------------------------------------------
    def start(self) -> "AppRuntime":
        self._thread.start()
        if self.stt is not None:
            threading.Thread(target=self._load_stt, name="heed-stt-load", daemon=True).start()
        if self.audio_dir and self.stt is not None:
            threading.Thread(target=self._watch_clips, name="heed-clips", daemon=True).start()
        return self

    def status(self) -> dict:
        s = {"sim": "ready" if self.ready.is_set() else ("error" if self.error else "starting"), "stt": self.stt_state, "busy": self.busy,
             "error": self.error, "info": getattr(self.stack, "info", {}) if self.stack else {}}
        if self.client is not None:
            s.update(self.client.status())
        return s

    def publish_status(self) -> None:
        self.bus.publish("status", **self.status())

    def _load_stt(self) -> None:
        try:
            self.stt._load()
            self.stt_state = "loaded"
        except Exception as e:                   # no faster-whisper, no network for the weights: the page still works by typing
            self.stt_state = "missing"
            self.bus.publish("error", where="speech", message=f"speech model not available: {e}")
        self.publish_status()

    # ---- the worker ---------------------------------------------------------------------------------------------------
    def _main(self) -> None:
        try:
            self.stack = self.factory()
            s = self.stack
            self.client = RecordingClient(s.session.planner.client, self.bus)
            s.session.planner.client = self.client
            if s.eyes is not None:
                s.eyes.client = self.client
            if s.attach is not None:
                s.attach(self.bus.publish)
            ex = s.session.ex
            ex.skills = wrap_skills(ex.skills, self.bus, self.stop, after_step=None)
            ex.on_event = self._on_exec_event
            orig_after = s.session.after_stop

            def after_stop():                  # clear the flag first, or the arm's trip home would be stopped too
                self.stop.clear()
                if orig_after is not None:
                    orig_after()
            s.session.after_stop = after_stop
            if s.arm is not None and s.frame_fn is not None:
                self.sampler = FrameSampler(s.arm, self.bus, s.frame_fn, stop=self.stop)
                self.sampler.attach()
            self.ready.set()
            self.bus.publish("scene", text=s.session.scene_fn().text(), **s.info)
            if self.sampler:
                self.sampler.publish()
            self.publish_status()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.bus.publish("error", where="startup", message=self.error, trace=traceback.format_exc()[-1500:])
            self.publish_status()
            return
        while True:
            job = self.jobs.get()
            if job[0] == "quit":
                return
            if job[0] == "frame":                    # only a new picture: nobody has to wait for that
                try:
                    self._job_frame()
                except Exception:
                    pass
                continue
            self.busy = True
            self.publish_status()
            try:
                getattr(self, "_job_" + job[0])(*job[1:])
            except Stopped:                       # stopped outside a plan: while looking, or on the way back to rest
                if self.stack.session.after_stop is not None:
                    self.stack.session.after_stop()
                self.bus.publish("outcome", reply="Stopped.", stopped=True)
            except Exception as e:                # a bug or a network error ends the command, never the app
                self.bus.publish("error", where=job[0], message=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
                self.bus.publish("outcome", reply=f"Something went wrong: {type(e).__name__}.", error=True)
            finally:
                self.busy = False
                self.stop.clear()
                self.publish_status()

    def _submit(self, *job) -> None:
        if not self.ready.is_set():
            raise Busy("the simulator is still starting")
        if self.busy or any(j[0] != "frame" for j in list(self.jobs.queue)):
            raise Busy("a command is running")
        self.jobs.put(job)

    # ---- what the page can ask ----------------------------------------------------------------------------------------
    def say(self, text: str, source: str = "typed", approve: bool = False) -> None:
        self._submit("say", text.strip(), source, bool(approve))

    def answer_tidy(self, obj: str, destination: str) -> None:
        self._submit("tidy_it", obj, destination)

    def reset(self, seed: int | None = None, objects: str | None = None) -> None:
        self._submit("reset", seed, objects)

    def resume(self) -> None:
        """Carry on with the plan that was stopped. What is already done stays done."""
        if self._last_goal is None:
            raise Busy("there is no plan to carry on with")
        self._submit("resume")

    def home(self) -> None:
        self._submit("home")

    def look_at(self, views: list) -> None:
        """The page shows these pictures now. Drawn at once when nothing is running."""
        if self.stack is not None and self.stack.views is not None:
            self.stack.views(views)
            if not self.busy and self.ready.is_set():
                self.jobs.put(("frame",))

    def approve(self, run: bool) -> bool:
        if not self.busy:
            return False
        self._approval["run"] = bool(run)
        self._approval["event"].set()
        return True

    def request_stop(self) -> None:
        self.stop.set()
        self._approval["run"] = False
        self._approval["event"].set()           # also ends a wait for approval
        self.bus.publish("stopping")

    def close(self) -> None:
        self.jobs.put(("quit",))

    # ---- jobs (worker thread) ----------------------------------------------------------------------------------------
    def _job_say(self, text: str, source: str, approve: bool) -> None:
        s = self.stack
        self.bus.new_turn()
        self.stop.clear()
        self.bus.publish("heard", text=text, source=source)
        plan, out = s.session.plan(text)
        if plan.goal is None:
            if out.question:
                self.bus.publish("question", kind="model", text=out.reply, options=[])      # the person answers a model question by typing or speaking
            self._finish(out)
            return
        self._last_goal = (plan.goal, text, plan.say)
        self.bus.publish("plan", say=plan.say, needs_approval=approve, **goal_view(plan.goal))
        if self.sampler:
            self.sampler.publish()

        def ask(_plan) -> bool:
            if not approve:
                return True
            self._approval["event"].clear()
            self._approval["event"].wait(timeout=900)
            return bool(self._approval["run"]) and not self.stop.is_set()

        out = s.session.execute(plan, out, approve=ask)
        self._finish(out)

    def _job_frame(self) -> None:
        if self.sampler:
            self.sampler.publish()

    def _job_home(self) -> None:
        self._last_goal = None
        self.bus.publish("moving", text="Going back to the rest position")
        if self.stack.recover is not None:
            self.stack.recover()
        self._job_frame()
        self.bus.publish("rested")

    def _job_resume(self) -> None:
        s, (goal, sentence, say) = self.stack, self._last_goal
        self.stop.clear()
        self.bus.publish("moving", text="Going back to look at the table again")
        if s.session.fresh is not None:
            s.session.fresh()                 # goes to the rest position first, then looks
        elif s.recover is not None:
            s.recover()
        self.bus.publish("plan", say=say, needs_approval=False, resumed=True, **goal_view(goal))
        self._finish(s.session.run_goal(goal, sentence, say))

    def _job_tidy_it(self, obj: str, destination: str) -> None:
        s = self.stack
        self.bus.new_turn()
        self.stop.clear()
        sentence = f"Tidy the {obj.replace('_', ' ')}."
        self.bus.publish("heard", text=sentence, source="button")
        scene = s.session.scene_fn()
        goal = GoalGraph.from_dict({"goal": [{"rel": "inside", "obj": obj, "to": destination}]}, scene.objects | {obj}, set(scene.containers))
        say = f"You asked me to tidy the {obj.replace('_', ' ')}: into the {destination}."
        self.bus.publish("plan", say=say, needs_approval=False, by="you", **goal_view(goal))
        self._finish(s.session.run_goal(goal, sentence, say))

    def _job_reset(self, seed, objects) -> None:
        s = self.stack
        info = dict(s.info)
        if seed is not None:
            info["seed"] = int(seed)
        if objects:
            info["objects"] = objects
        names = None if not objects or objects in ("all", "hero") else [o.strip() for o in objects.split(",") if o.strip()]
        if s.layout is not None:
            s.layout(info.get("seed"), names)
        s.info.update(info)
        s.session.history.clear()
        self.bus.new_turn()
        self.bus.publish("scene", text=s.session.scene_fn().text(), **s.info)
        self.bus.publish("outcome", reply="The table is reset.", reset=True)
        if self.sampler:
            self.sampler.publish()

    def _finish(self, out) -> None:
        s = self.stack
        if self.sampler:
            self.sampler.publish()
        d = dataclasses.asdict(out)
        self.bus.publish("outcome", **d, total_cost_usd=round(self.client.total_cost, 6))
        if out.stopped:                       # the arm stands over the table: the next command goes to the rest position and looks
            return
        if s.leftovers_fn is not None and out.goal is not None:
            left = [o for o in s.leftovers_fn() if o.get("destination")]
            if left:
                self.bus.publish("question", kind="leave", text="I left these alone. Do you want them tidied?", objects=left,
                                 options=["Tidy it", "Leave it"])
        self.bus.publish("scene", text=s.session.scene_fn().text(), **s.info)

    def _on_exec_event(self, kind: str, **fields) -> None:
        if kind == "replan" and fields.get("stage") == "answered" and fields.get("goal"):
            g = self.stack.session.ex.replanner  # the new goal comes as a dict; show it as a plan
            try:
                scene = self.stack.session.scene_fn()
                new = GoalGraph.from_dict(fields["goal"], scene.objects, set(scene.containers), set(scene.regions), set(scene.fixtures))
                self.bus.publish("plan", say="(new plan after a failure)", needs_approval=False, replan=True, **goal_view(new))
            except Exception:
                pass
        self.bus.publish(kind, **fields)

    # ---- speech --------------------------------------------------------------------------------------------------------
    def transcribe_bytes(self, data: bytes, content_type: str = "") -> dict:
        """Audio from the browser (webm/ogg/mp4/wav) -> text. Does not run the command: the page shows the text in an editable box first."""
        if self.stt is None:
            return {"ok": False, "reason": "speech is off", "text": ""}
        suffix = ".wav" if "wav" in content_type else (".ogg" if "ogg" in content_type else (".mp4" if "mp4" in content_type else ".webm"))
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / ("in" + suffix), Path(d) / "out.wav"
            src.write_bytes(data)
            exe = _ffmpeg()
            r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst)],
                               capture_output=True, text=True)
            if r.returncode != 0 or not dst.exists():
                return {"ok": False, "reason": "could not read the audio: " + r.stderr[-200:], "text": ""}
            return self._transcribe_path(dst, "browser")

    def _transcribe_path(self, path, source: str) -> dict:
        with self._stt_lock:
            t = self.stt.transcribe(path, self.vocabulary)
        res = {"ok": t.ok, "text": t.text, "reason": t.reason, "seconds": round(t.seconds, 2), "clip_seconds": round(t.duration, 2)}
        self.bus.publish("transcript", source=source, **res)
        return res

    def _watch_clips(self) -> None:
        from ..speech.watch import ClipWatcher

        def handle(p: Path):
            try:
                self._transcribe_path(p, "hold-to-talk")
            except Exception as e:
                self.bus.publish("error", where="speech", message=f"{type(e).__name__}: {e}")

        ClipWatcher(self.audio_dir).loop(handle)


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


# ---- the real stack: the simulator --------------------------------------------------------------------------------------
def sim_stack(objects: str | None = None, seed: int = 9600, perception: bool = False, namer: str = "oracle", provider: str | None = None,
              replans: int = 2, order: str = "strategy", containers: str | None = None) -> Stack:
    """Called on the worker thread: builds the simulated arm, the skills, the planner and the session."""
    from ..core import Executive, check_truth
    from ..hardware.sim_arm import SimArm
    from ..llm import LLMClient
    from ..llm.scene import SceneDescription
    from ..skills import ClassicalSkills, GroundTruthState
    from ..viz import RobotView

    from ..config import load_config, with_preset
    arm = SimArm(cfg=with_preset(load_config(), containers))
    world = arm.world
    names = [o for o in objects.split(",")] if objects and objects not in ("all", "hero") else None
    state = {"names": names}
    if perception:
        from ..evaluation import _camera_stack
        sk, model, ex = _camera_stack(arm, world, {"namer": namer})
        scene_fn = lambda: SceneDescription.from_perception(model)
        positions = lambda: {k: tuple(v) for k, v in model.xy.items()}
    else:
        sk = ClassicalSkills(arm)
        gt = GroundTruthState(world)
        ex = Executive(sk.as_dict(), gt, dossier=Dossier(gt, locate=sk.locate, holding=sk.holding, reach=sk.can_reach))
        scene_fn = lambda: SceneDescription.from_truth(world, names=state["names"])
        positions = lambda: {n: tuple(p.position[:2]) for n, p in world.object_poses().items()}
    ex.max_replans = replans
    if containers and containers != "default":           # spread what is put into a container, so the next pick has room around each object (docs/container_pick.md)
        sk.free_spot_release = sk.bowl_free_spots = True

    def layout(seed_, names_):
        state["names"] = names_
        world.reset(seed_, names_)
        world.step(0.5)
        sk.recover({})

    layout(seed, names)
    view = RobotView(world, 480, 360)
    view.look()

    def frame_fn():
        return view.overhead(zoom=1.3), view.third()

    # a robot's-view pass whenever a skill starts or ends keeps the outlines current without a discovery pass at every frame
    orig_skills = ex.skills
    ex.skills = {k: _with_look(f, view) for k, f in orig_skills.items()}
    truth_fn = lambda goal: {r.key(): bool(check_truth(r, world)[0]) for r in goal.relations}
    session = Session(LLMClient.from_config(name=provider), ex, scene_fn, truth_fn, now=lambda: world.data.time, positions_fn=positions, order=order,
                      after_stop=lambda: sk.recover({}))
    leftovers = None
    if perception:
        def leftovers():
            out = []
            for t in model.locator.locate_all():
                if not getattr(t, "touch", True) and getattr(t, "destination", None) and getattr(t, "label", None) not in (None, "unknown"):
                    out.append({"id": t.id, "label": t.label, "destination": t.destination, "why": getattr(t, "why", "")})
            return out
    return Stack(session, layout, lambda: sk.recover({}), arm, frame_fn, view.look, leftovers, tuple(world.containers),
                 {"seed": seed, "objects": objects or "hero", "mode": "camera only" if perception else "ground truth", "containers": containers or "default"})


def _with_look(fn, view):
    def run(args):
        try:
            view.look()
        except Exception:
            pass
        r = fn(args)
        try:
            view.look()
        except Exception:
            pass
        return r
    return run
