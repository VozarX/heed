"""Row 2.9: hooks that let the app watch (and stop) the existing code without changing what it does.

  RecordingClient   wraps the LLM client; every model call becomes an `llm_call` event with the messages, reply, tokens, time and cost
  wrap_skills       every skill call becomes `skill` start / end events, and the Stop flag is checked before each one
  FrameSampler      wraps arm.wait (as scripts/record_clip.py does) and publishes the camera views as JPEG at a few frames per second
"""
from __future__ import annotations

import base64
import threading
import time

from ..session import Stopped
from ..viz import jpeg


class StopFlag:
    def __init__(self):
        self._e = threading.Event()

    def set(self):
        self._e.set()

    def clear(self):
        self._e.clear()

    def is_set(self) -> bool:
        return self._e.is_set()


def classify(messages: list) -> str:
    """plan, repair (the previous goal was rejected) or replan (a step failed)."""
    last = messages[-1]["content"] if messages else ""
    if isinstance(last, list):                 # a picture: HEED is looking for the objects
        return "look"
    if last.startswith("That goal was rejected"):
        return "repair"
    if "The goal above was tried and these steps failed" in last:
        return "replan"
    return "plan"


def shown(messages: list) -> list:
    """The messages for the page: pictures are left out (a megabyte each, and the live view shows the same)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join("[picture from the overhead camera]" if p.get("type") == "image_url" else str(p.get("text", "")) for p in c)
        out.append({**m, "content": c})
    return out


class RecordingClient:
    """Same `chat()` as LLMClient. The key is never in `messages` or in the reply, and events are scrubbed again by the bus."""

    def __init__(self, client, bus):
        self.client, self.bus = client, bus
        self.total_cost = 0.0
        self.total_tokens = 0
        self.calls = 0
        self.ok = None            # None: not tried yet, True / False: the last call worked / failed

    @property
    def provider(self):
        return self.client.provider

    def chat(self, messages, **kw):
        t0 = time.time()
        kind = classify(messages)
        try:
            reply = self.client.chat(messages, **kw)
        except Exception as e:
            self.ok = False
            self.bus.publish("llm_call", kind=kind, messages=shown(messages), reply_text="", error=f"{type(e).__name__}: {e}", latency_s=round(time.time() - t0, 2),
                             tokens=0, cost_usd=0.0)
            self.bus.publish("status", **self.status())
            raise
        self.ok = True
        self.calls += 1
        self.total_cost += reply.cost_usd
        self.total_tokens += reply.prompt_tokens + reply.completion_tokens
        self.bus.publish("llm_call", kind=kind, messages=shown(messages), reply_text=reply.text, model=reply.model,
                         tokens=reply.prompt_tokens + reply.completion_tokens, prompt_tokens=reply.prompt_tokens,
                         completion_tokens=reply.completion_tokens, latency_s=round(reply.seconds or time.time() - t0, 2),
                         cost_usd=round(reply.cost_usd, 6), total_cost_usd=round(self.total_cost, 6))
        self.bus.publish("status", **self.status())
        return reply

    def status(self) -> dict:
        p = getattr(self.client, "provider", None)
        return {"llm": {"ok": self.ok, "provider": getattr(p, "name", "?"), "model": getattr(p, "model", "?")}, "cost_usd": round(self.total_cost, 6),
                "tokens": self.total_tokens, "llm_calls": self.calls}


def wrap_skills(skills: dict, bus, stop: StopFlag, after_step=None) -> dict:
    """Skills that report to the bus. Stop is checked BEFORE a skill starts and, through FrameSampler, every ~0.2 simulated seconds while the arm moves."""
    def make(name, fn):
        def run(args):
            if stop.is_set():
                raise Stopped()
            bus.publish("skill", name=name, args=dict(args), state="start")
            t0 = time.time()
            try:
                r = fn(args)
            except Stopped:                  # Stop pressed while the arm was moving (FrameSampler raised it)
                bus.publish("skill", name=name, args=dict(args), state="stopped", wall_s=round(time.time() - t0, 2))
                raise
            bus.publish("skill", name=name, args=dict(args), state="end", result=r.to_dict(), wall_s=round(time.time() - t0, 2))
            if after_step is not None:
                after_step()
            return r
        return run
    return {k: make(k, f) for k, f in skills.items()}


class FrameSampler:
    """Publishes the camera views while the arm moves. `frame_fn()` returns (overhead PIL image, third-person PIL image)."""

    def __init__(self, arm, bus, frame_fn, sim_hz: float = 5.0, min_wall_s: float = 0.15, stop=None):
        self.arm, self.bus, self.frame_fn, self.stop = arm, bus, frame_fn, stop
        self.dt, self.min_wall = 1.0 / sim_hz, min_wall_s
        self._orig = None
        self._next = 0.0
        self._last_wall = 0.0
        self._cost = 0.0           # how long the last pictures took; slow drawing gets fewer pictures, not a slower arm
        self._last_sim = -1e9

    def attach(self) -> None:
        self._orig = self.arm.wait
        self._next = float(self.arm.world.data.time)
        self.arm.wait = self._wait

    def detach(self) -> None:
        if self._orig is not None:
            self.arm.wait = self._orig

    def _check(self) -> None:
        if self.stop is not None and self.stop.is_set():
            raise Stopped()

    def _wait(self, seconds: float) -> None:
        self._check()
        end = float(self.arm.world.data.time) + seconds
        while self._next <= end - 1e-9:
            self._check()
            gap = self._next - float(self.arm.world.data.time)
            if gap > 1e-9:
                self._orig(gap)
            self._next += self.dt
            if time.time() - self._last_wall >= self.min_wall and self._next - self._last_sim >= 1.2 * self._cost:
                self.publish()
        rest = end - float(self.arm.world.data.time)
        if rest > 1e-9:
            self._orig(rest)

    def publish(self) -> None:
        self._last_wall, self._last_sim = time.time(), float(self.arm.world.data.time)
        got = self.frame_fn()
        self._cost = time.time() - self._last_wall
        if not isinstance(got, dict):
            got = dict(zip(("overhead", "third"), got))
        self.bus.publish("frame", **{k: base64.b64encode(jpeg(v)).decode() for k, v in got.items()}, sim_t=round(float(self.arm.world.data.time), 2))
