"""Row 2.9: events. Everything the page shows is an event on one bus; the page is just a view of the event stream.

Events are plain dicts: {"type", "t" (wall clock), "turn" (command number), ...payload}. The worker thread (which owns the simulator) publishes; the
web server fans them out to every open WebSocket. A page that connects late gets the recent history first, so a refresh does not lose the log.
"""
from __future__ import annotations

import asyncio
import re
import threading
import time
from collections import deque

KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-]{12,}")


class Scrubber:
    """Removes anything that looks like an API key, and the actual secret values, from every string in an event."""

    def __init__(self, secrets=lambda: ()):
        self.secrets = secrets

    def __call__(self, obj):
        if isinstance(obj, str):
            for s in self.secrets():
                if s and len(s) >= 8:
                    obj = obj.replace(s, "[key]")
            return KEY_PATTERN.sub("[key]", obj)
        if isinstance(obj, dict):
            return {k: self(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self(v) for v in obj]
        return obj


class EventBus:
    def __init__(self, keep: int = 600, scrub=None):
        self._lock = threading.Lock()
        self._subs: list = []                       # (queue, loop)
        self._history: deque = deque(maxlen=keep)   # everything except frames
        self.last_frame: dict | None = None
        self.turn = 0
        self.scrub = scrub or Scrubber()

    def new_turn(self) -> int:
        with self._lock:
            self.turn += 1
            return self.turn

    def publish(self, type: str, **payload) -> dict:
        ev = self.scrub({"type": type, "t": round(time.time(), 3), "turn": self.turn, **payload})
        with self._lock:
            if type == "frame":
                self.last_frame = ev
            else:
                self._history.append(ev)
            subs = list(self._subs)
        for q, loop in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except RuntimeError:        # that page's loop is closed
                pass
        return ev

    def snapshot(self) -> list:
        """What a page that has just connected should replay: the recent events, then the last frame."""
        with self._lock:
            out = list(self._history)
            if self.last_frame is not None:
                out.append(self.last_frame)
        return out

    def subscribe(self, loop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        with self._lock:
            self._subs.append((q, loop))
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            self._subs = [s for s in self._subs if s[0] is not q]
