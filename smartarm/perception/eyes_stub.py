"""The simulator in the place of the vision model and of SAM 2, for testing the wiring of perception/eyes.py without the internet. Not a measurement."""
from __future__ import annotations

import json

import numpy as np

from smartarm.llm.client import Provider, Reply


class SimVision:
    """Boxes around the simulator's own masks, off by up to `jitter` of their size; `blind` names it does not see."""

    def __init__(self, world, jitter: float = 0.05, blind=(), seed: int = 0):
        self.world, self.jitter, self.blind, self.rng, self.provider = world, jitter, set(blind), np.random.default_rng(seed), Provider("stub", "stub://", "stub")

    def chat(self, messages, **kw) -> Reply:
        out = []
        for name, m in self.world.render_masks("overhead").items():
            if m.sum() < 6 or name in self.blind:
                continue
            y, x = np.nonzero(m)
            b = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], float)
            b += self.rng.uniform(-1, 1, 4) * self.jitter * np.array([b[2] - b[0], b[3] - b[1]] * 2)
            out.append({"name": name, "box": (b * 1000 / np.array([m.shape[1], m.shape[0]] * 2)).round(1).tolist()})
        return Reply(text=json.dumps({"objects": out}), model="stub", provider="stub", seconds=0.0)


class SimTracer:
    def __init__(self, world):
        self.world = world

    def segment(self, rgb, boxes):
        masks, out = list(self.world.render_masks("overhead").values()), []
        for x0, y0, x1, y1 in boxes:
            area = np.zeros(rgb.shape[:2], bool)
            area[int(y0): int(y1) + 1, int(x0): int(x1) + 1] = True
            out.append(max(masks, key=lambda m: (m & area).sum() / max((m | area).sum(), 1)))
        return out
