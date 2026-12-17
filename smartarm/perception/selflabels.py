"""Self-labelled examples (checklist 1.7.5): every object the arm lifted or pushed was, by that very act, an object. Its mask and RGB-D
crop are saved so a segmentation model can later be fine-tuned on the real camera without anyone drawing masks.

    log = SelfLabelLog("output/self_labels")
    log.save("lift", "apple", frame, candidate, seed=100)       # -> output/self_labels/00000_lift_apple.npz

Each .npz holds: rgb (h, w, 3 uint8), depth (h, w float32 metres), mask (h, w bool), box (x0, y0, x1, y1 in the full frame) and meta
(a JSON string: kind, name, centroid, top_z, yaw, length, width, sources, label, plus anything passed as keyword arguments).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class SelfLabelLog:
    def __init__(self, directory: str | Path = "output/self_labels", margin: int = 8):
        self.dir, self.margin = Path(directory), margin
        self.dir.mkdir(parents=True, exist_ok=True)
        self.count = len(list(self.dir.glob("*.npz")))

    def save(self, kind: str, name: str, frame, cand, **meta) -> Path:
        h, w = cand.mask.shape
        rows, cols = np.nonzero(cand.mask)
        m = self.margin
        y0, y1, x0, x1 = max(rows.min() - m, 0), min(rows.max() + 1 + m, h), max(cols.min() - m, 0), min(cols.max() + 1 + m, w)
        info = {"kind": kind, "name": name, "centroid": [round(float(v), 4) for v in cand.centroid], "top_z": round(float(cand.top_z), 4),
                "yaw": round(float(cand.yaw), 3), "length": round(float(cand.length), 4), "width": round(float(cand.width), 4),
                "sources": sorted(cand.sources), "label": cand.label, "ambiguous": bool(cand.ambiguous), **meta}
        path = self.dir / f"{self.count:05d}_{kind}_{name}.npz"
        np.savez_compressed(path, rgb=frame.rgb[y0:y1, x0:x1], depth=np.asarray(frame.depth, np.float32)[y0:y1, x0:x1],
                            mask=cand.mask[y0:y1, x0:x1], box=np.array([x0, y0, x1, y1]), meta=json.dumps(info, default=float))
        self.count += 1
        return path
