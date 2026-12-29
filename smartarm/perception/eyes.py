"""HEED's eyes on a real table: the vision model says where the objects are, SAM 2 traces them. (Chosen on the desk photos, Dec 27: deepseek-flash found 82 of 84
objects with none invented; SAM 2 cannot find anything by itself, and a box is too coarse to grasp from.)

    eyes = Eyes(LLMClient.from_config(), HFBackend(owl=None), sharp=lambda: world.render_sharp("overhead"))
    TableDiscovery(..., outliner=eyes, repair=True)

It takes the place of outlines.TableColour, the quick stand-in for a plain table. It is slow (seconds), so it looks only when an object has to be found; the look
after a grasp needs no outlines (GenericLocator._discover(quick=True)). No simulator and no scripts in here: the real camera uses the same class.
"""
from __future__ import annotations

import base64
import io
import json
import time

import numpy as np

SYSTEM = "You locate objects in a photo taken from above a table, for a robot arm. Positions must be exact: the robot grasps where you point."
TEXT = """List every separate object on the table that a person could pick up on its own, including containers and things lying inside open containers.
Give whole objects only: no parts, caps, labels, pictures printed on packaging, pieces of food inside a meal, shadows or reflections, and not the table itself.
For each give a tight box [x0, y0, x1, y1]: x from 0 (left edge) to 1000 (right edge), y from 0 (top edge) to 1000 (bottom edge).
Answer with JSON only: {"objects": [{"name": "what it is", "box": [x0, y0, x1, y1]}, ...]}"""


def boxes_from(text: str, width: int, height: int) -> list[tuple[str, tuple]]:
    """[(name, (x0, y0, x1, y1) in pixels)] from the model's answer; [] when there is nothing usable in it."""
    try:
        found = json.loads(text[text.index("{"): text.rindex("}") + 1]).get("objects") or []
    except (ValueError, AttributeError):
        return []
    out = []
    for o in found if isinstance(found, list) else []:
        b = o.get("box") if isinstance(o, dict) else None
        if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
            x0, x1 = sorted(min(max(v, 0), 1000) * width / 1000 for v in (b[0], b[2]))
            y0, y1 = sorted(min(max(v, 0), 1000) * height / 1000 for v in (b[1], b[3]))
            if x1 - x0 > 2 and y1 - y0 > 2:
                out.append((str(o.get("name", "")), (x0, y0, x1, y1)))
    return out


class Eyes:
    slow = True            # looks cost seconds: not for the check after a grasp
    instances = True       # every outline is one object, also where two of them touch

    def __init__(self, client, tracer, sharp=None):
        """client: an LLMClient whose model sees pictures. tracer: `segment(rgb, boxes) -> masks`. sharp: () -> the same view in more pixels, for the model."""
        self.client, self.tracer, self.sharp = client, tracer, sharp
        self.named: list[tuple[str, tuple, np.ndarray]] = []           # what the last look found: (name, box, outline)
        self.all: list[tuple[str, tuple]] = []                         # every box of the last look, also what lies in a container
        self.log: list[dict] = []                                      # one entry per look: how long, how much

    def find(self, rgb: np.ndarray) -> list[tuple[str, tuple]]:
        from PIL import Image
        im = Image.fromarray(self.sharp() if self.sharp else rgb).resize((1280, 960), Image.LANCZOS)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=92)
        url = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
        msg = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": TEXT}]}]
        boxes, seconds, cost, tokens = [], 0.0, 0.0, 0
        for _ in range(2):                                             # once more when the answer cannot be read
            r = self.client.chat(msg, max_tokens=4000, json_mode=True)
            seconds, cost, tokens = seconds + r.seconds, cost + r.cost_usd, tokens + r.prompt_tokens + r.completion_tokens
            boxes = boxes_from(r.text, rgb.shape[1], rgb.shape[0])
            if boxes:
                break
        self.log.append(dict(find_s=round(seconds, 2), cost=round(cost, 6), tokens=tokens, boxes=len(boxes)))
        return boxes

    def __call__(self, rgb: np.ndarray, height: np.ndarray, ignore: np.ndarray) -> list[np.ndarray]:
        found = self.all = self.find(rgb)
        t = time.time()
        masks = [np.asarray(m, bool) for m in self.tracer.segment(rgb, [b for _, b in found])] if found else []
        self.log[-1]["trace_s"] = round(time.time() - t, 2)
        self.named = []
        for (name, box), m in zip(found, masks):
            x0, y0, x1, y1 = box
            pad = 0.15 * max(x1 - x0, y1 - y0) + 2
            near = np.zeros(m.shape, bool)
            near[max(int(y0 - pad), 0): int(y1 + pad) + 1, max(int(x0 - pad), 0): int(x1 + pad) + 1] = True
            m = m & near                                               # the tracer sometimes runs out onto the table
            if m.sum() < 6 or (m & ignore).sum() > 0.5 * m.sum():       # the bowl, the bin and the arm are not looked for
                continue
            if any((m & o).sum() > 0.8 * (m | o).sum() for _, _, o in self.named):      # the same thing twice
                continue
            self.named.append((name, box, m & ~ignore))
        return [m for _, _, m in self.named]
