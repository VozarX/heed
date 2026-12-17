"""Open-vocabulary detector: OWLv2 finds objects, a one-to-one assignment gives them their names, SAM2 turns boxes into masks.

    det = OpenVocabDetector(vocabulary=list(world.object_cfg))          # downloads the models on first use
    PerceptionLocator(world, det)("blue_block")

Why assignment and not "score above a threshold": OWLv2's absolute scores are fragile. After the lighting was fixed a saturated
blue cube scored under 0.005 for "a blue block" while the (bluish) bin scored 0.05, so any threshold either missed the cube or
accepted the bin. What stays reliable is the comparison: for each candidate box, which of the known names fits it best (a softmax over
the names), and the rule that every name goes to a different box. So: take OWLv2's objectness boxes, drop the ones that are not
object-sized, drop duplicates, then give each name the box that fits it best (Hungarian assignment).

The models sit behind a two-method `Backend` (candidates, segment) so this logic is tested without any weights; `HFBackend` is the real
thing (transformers + torch). Run `python3 -m scripts.perception_eval --detector openvocab` on the laptop to check it on real weights.
"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..hardware.base import CameraFrame

Box = tuple[float, float, float, float]   # x0, y0, x1, y1 in pixels


class Backend(Protocol):
    def candidates(self, rgb: np.ndarray, queries: list[str]) -> tuple[list[Box], np.ndarray, np.ndarray]:
        """Candidate boxes, their objectness (higher = more object-like, any scale) and class logits of shape (n_boxes, n_queries)."""

    def segment(self, rgb: np.ndarray, boxes: list[Box]) -> list[np.ndarray]:
        """One boolean (H, W) mask per box."""


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


DEFAULT_PROMPTS: dict[str, str] = {}


class OpenVocabDetector:
    def __init__(self, vocabulary: Sequence[str], backend: Backend | None = None, prompts: dict[str, str] | None = None,
                 max_box_area_frac: float = 0.025, min_box_px: float = 6.0, nms_iou: float = 0.5, min_share: float = 0.3,
                 **hf_kwargs):
        """vocabulary: every object name the scene can contain. All of them are queried together, so each box is compared
        against every name and a red apple cannot be reported as the orange just because the orange was asked for.
        prompts: optional name -> text, default 'a photo of a <name with spaces>'.
        max_box_area_frac: boxes bigger than this share of the image are not objects on the table (bowl, bin, arm, table).
        nms_iou: of two boxes overlapping more than this, only the more object-like one is kept.
        min_share: a box only gets a name if that name takes at least this share of the box's softmax over all names
        (1/len(vocabulary) is "no idea"), so junk boxes stay nameless and a missing object stays missing."""
        self.vocabulary = list(vocabulary)
        prompts = {**DEFAULT_PROMPTS, **(prompts or {})}
        self.queries = [prompts.get(n) or f"a photo of a {n.replace('_', ' ')}" for n in self.vocabulary]
        self.backend = backend or HFBackend(**hf_kwargs)
        self.max_box_area_frac, self.min_box_px, self.nms_iou, self.min_share = max_box_area_frac, min_box_px, nms_iou, min_share
        self.last_boxes: dict[str, Box] = {}
        self.last_scores: dict[str, float] = {}
        self.last_table: list[dict] = []   # every candidate that survived the filters, with its shares; for debugging
        self._cache: tuple[bytes, dict] | None = None   # same image asked for again (one name after another): reuse the result

    def assign(self, rgb: np.ndarray) -> dict[str, tuple[float, Box]]:
        """name -> (share, box) for every name that found a box."""
        from scipy.optimize import linear_sum_assignment

        h, w = rgb.shape[:2]
        boxes, objectness, logits = self.backend.candidates(rgb, self.queries)
        self.last_table = []
        if len(boxes) == 0:
            return {}
        objectness, logits = np.asarray(objectness, float), np.asarray(logits, float).reshape(len(boxes), -1)
        ok = [i for i, b in enumerate(boxes)
              if min(b[2] - b[0], b[3] - b[1]) >= self.min_box_px and (b[2] - b[0]) * (b[3] - b[1]) <= self.max_box_area_frac * w * h]
        kept: list[int] = []
        for i in sorted(ok, key=lambda i: -objectness[i]):
            if all(iou(boxes[i], boxes[j]) <= self.nms_iou for j in kept):
                kept.append(i)
        self.last_table = []
        if not kept:
            return {}
        z = logits[kept] - logits[kept].max(axis=1, keepdims=True)
        share = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)           # (boxes, names): how each box splits among the names
        rows, cols = linear_sum_assignment(-share)
        taken: dict[str, tuple[float, Box]] = {}
        for r, c in zip(rows, cols):
            if share[r, c] >= self.min_share:
                taken[self.vocabulary[c]] = (float(share[r, c]), tuple(float(x) for x in boxes[kept[r]]))
        who = {r: self.vocabulary[c] for r, c in zip(rows, cols) if share[r, c] >= self.min_share}
        self.last_table = [{"box": tuple(round(float(x)) for x in boxes[i]), "objectness": float(objectness[i]),
                            "shares": {n: float(share[r, k]) for k, n in enumerate(self.vocabulary)}, "name": who.get(r)}
                           for r, i in enumerate(kept)]
        return taken

    def detect(self, frame: CameraFrame, names: list[str]) -> dict:
        key = np.ascontiguousarray(frame.rgb).tobytes()
        if self._cache is not None and self._cache[0] == key:
            taken = self._cache[1]
        else:
            taken = self.assign(frame.rgb)
            self._cache = (key, taken)
        want = [n for n in names if n in taken]
        masks = self.backend.segment(frame.rgb, [taken[n][1] for n in want]) if want else []
        self.last_boxes = {n: taken[n][1] for n in taken}
        self.last_scores = {n: taken[n][0] for n in taken}
        out = {n: None for n in names}
        for n, m in zip(want, masks):
            out[n] = np.asarray(m, bool) if np.asarray(m).any() else None
        return out


class HFBackend:
    """OWLv2 + SAM2 through Hugging Face transformers (pip install torch transformers). CPU works (a few seconds per image);
    pass device='cuda' on the 3070 desktop."""

    def __init__(self, owl: str = "google/owlv2-base-patch16-ensemble", sam: str = "facebook/sam2.1-hiera-tiny", device: str = "cpu"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor, Sam2Model, Sam2Processor

        self.torch, self.device = torch, device
        if owl:                      # owl=None loads SAM2 only (the 1.7.2 refiner does not need the detector)
            self.owl_proc = Owlv2Processor.from_pretrained(owl)
            self.owl = Owlv2ForObjectDetection.from_pretrained(owl).to(device).eval()
        if sam:                      # sam=None loads OWLv2 only (the namer does not need SAM)
            self.sam_proc = Sam2Processor.from_pretrained(sam)
            self.sam = Sam2Model.from_pretrained(sam).to(device).eval()

    def candidates(self, rgb, queries, top_k: int = 100):
        from PIL import Image

        h, w = rgb.shape[:2]
        s = max(h, w)   # OWLv2 pads to a square at the bottom/right, and its boxes are in that square: pad ourselves, same coordinates
        sq = np.full((s, s, 3), 128, np.uint8)
        sq[:h, :w] = rgb
        inputs = self.owl_proc(text=[queries], images=Image.fromarray(sq), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.owl(**inputs)
        obj = out.objectness_logits[0].reshape(-1).float().cpu().numpy()
        top = np.argsort(-obj)[:top_k]
        cxcywh = out.pred_boxes[0].float().cpu().numpy()[top] * s          # normalised to the padded square
        boxes = [(float(cx - bw / 2), float(cy - bh / 2), float(cx + bw / 2), float(cy + bh / 2)) for cx, cy, bw, bh in cxcywh]
        return boxes, obj[top], out.logits[0].float().cpu().numpy()[top]

    def score_crops(self, crops, queries, top_boxes: int = 10):
        """Logits (n_crops, n_queries) for the namer: each crop (background already greyed) is padded to a square and run through
        OWLv2 with all the label texts; per text, the best logit among the crop's most object-like boxes."""
        from PIL import Image

        imgs = []
        for c in crops:
            h, w = c.shape[:2]
            side = max(h, w)
            sq = np.full((side, side, 3), 128, np.uint8)
            sq[:h, :w] = c
            imgs.append(Image.fromarray(sq))
        inputs = self.owl_proc(text=[queries] * len(imgs), images=imgs, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.owl(**inputs)
        obj = out.objectness_logits.float().cpu().numpy().reshape(len(imgs), -1)
        logits = out.logits.float().cpu().numpy()                                  # (crops, boxes, queries)
        res = np.zeros((len(imgs), len(queries)))
        for i in range(len(imgs)):
            top = np.argsort(-obj[i])[:top_boxes]
            res[i] = logits[i][top].max(axis=0)
        return res

    def segment_points(self, rgb, points, boxes=None):
        """One mask per object from one positive (x, y) pixel each, plus an optional (x0, y0, x1, y1) box each."""
        from PIL import Image

        kw = dict(input_points=[[[[float(x), float(y)]] for x, y in points]], input_labels=[[[1] for _ in points]])
        if boxes is not None:
            kw["input_boxes"] = [[[float(v) for v in b] for b in boxes]]
        inputs = self.sam_proc(images=Image.fromarray(rgb), return_tensors="pt", **kw).to(self.device)
        with self.torch.no_grad():
            out = self.sam(**inputs, multimask_output=False)
        m = self.sam_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        m = np.asarray(m).reshape(-1, *np.asarray(m).shape[-2:])
        return [m[i] > 0 for i in range(len(points))]

    def segment_options(self, rgb, points):
        """For each (x, y) point: (masks [3,H,W], scores [3]), SAM's alternatives from whole scene to small part."""
        from PIL import Image

        out = []
        img = Image.fromarray(rgb)
        for x, y in points:
            inputs = self.sam_proc(images=img, input_points=[[[[float(x), float(y)]]]], input_labels=[[[1]]], return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                res = self.sam(**inputs, multimask_output=True)
            m = self.sam_proc.post_process_masks(res.pred_masks.cpu(), inputs["original_sizes"])[0]
            m = np.asarray(m).reshape(-1, *np.asarray(m).shape[-2:]) > 0
            out.append((m, res.iou_scores.cpu().numpy().reshape(-1)))
        return out

    def segment(self, rgb, boxes):
        from PIL import Image

        inputs = self.sam_proc(images=Image.fromarray(rgb), input_boxes=[[list(b) for b in boxes]], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.sam(**inputs, multimask_output=False)
        m = self.sam_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        m = np.asarray(m).reshape(-1, *np.asarray(m).shape[-2:])
        return [m[i] > 0 for i in range(len(boxes))]
