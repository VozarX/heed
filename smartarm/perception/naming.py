"""Name second (checklist 1.7.4): discovery has already found every object from geometry; now each candidate gets a label.

    namer = CandidateNamer(LabelSet.from_config(cfg), backend)          # backend: OWLv2 (HFBackend) or ColourBackend
    cands = namer(frame, TableDiscovery.from_world(world)(frame))        # sets label, label_score, destination, touch

What a label decides, and what it never decides:
  - the destination: a known object goes where the config says (apple -> bowl), a category goes where the category says
    (fruit -> bowl, paper -> bin), `unknown` goes to the bin;
  - `action` (tidy | leave | ask) and `touch`: personal items (phone, keys, wallet, glasses, earbuds case) are left alone, and a personal item
    with a share of at least `personal_share` (0.15) wins even when another label leads; `unknown` follows `unknown_policy` (ask | leave | bin;
    `ask` becomes a spoken question in Phase 2 and until then is left alone and logged);
  - a label NEVER stops an object from being picked. A candidate nobody could name is still on the table and still tidied.

Per candidate: crop the RGB image to the mask's box plus 20% margin with everything outside the mask greyed, score the crop against the
label list (object names, planner categories, do-not-touch items), softmax over the labels. Labels are then handed out greedily by
share: the best share first, each specific object name at most once (two candidates cannot both be "the apple"), and a share under
`min_share` means `unknown`. The same relative-share idea as the old name-first detector, which had learned that absolute scores are fragile.

The model sits behind `score_crops(crops, queries) -> logits (n_crops, n_queries)`, so this logic is tested without any weights.
`HFBackend.score_crops` (openvocab.py) is OWLv2; `ColourBackend` here is a no-model baseline that matches the crop's mean colour to the
configured colour of each known object (it can only name what it was told the colour of).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, Sequence

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from .discovery import Candidate

GREY = 128
UNKNOWN = "unknown"
DEFAULT_CATEGORIES = {"fruit": "bowl", "block": "bin", "paper": "bin", "cloth": "bin", "trash": "bin"}
DEFAULT_PERSONAL = ("phone", "keys", "wallet", "glasses", "earbuds_case")
DEFAULT_DO_NOT_TOUCH = DEFAULT_PERSONAL      # old name, kept so old imports and configs load
DEFAULT_PROMPTS = {
    "fruit": "a photo of a piece of fruit", "block": "a photo of a toy block", "paper": "a photo of a sheet of paper",
    "cloth": "a photo of a piece of cloth", "trash": "a photo of a piece of trash",
    "phone": "a photo of a phone", "keys": "a photo of a set of keys", "wallet": "a photo of a wallet",
    "glasses": "a photo of a pair of glasses", "earbuds_case": "a photo of a wireless earbuds charging case",
}
POLICIES = ("ask", "leave", "bin")


class CropBackend(Protocol):
    def score_crops(self, crops: list[np.ndarray], queries: list[str]) -> np.ndarray:
        """Logits (n_crops, n_queries): higher = the crop fits that text better. Only the comparison across queries is used."""


def footprint(o: dict) -> tuple[float, float]:
    """(length, width) in metres of the footprint an object of this config entry leaves on the table. `footprint: [length, width]` in the config overrides the
    collision primitive for objects whose visible shape differs from it (the banana mesh is twice as wide as its capsule)."""
    if o.get("footprint"):
        a, b = sorted(o["footprint"], reverse=True)
        return float(a), float(b)
    kind, sz = o.get("kind", "box"), o["size"]
    if kind == "sphere":
        return 2 * sz[0], 2 * sz[0]
    if kind == "capsule":
        return 2 * (sz[1] + sz[0]), 2 * sz[0]
    a, b = sorted((2 * sz[0], 2 * sz[1]), reverse=True)
    return a, b


def size_priors_from_config(cfg: dict, tol: float = 1.6) -> dict[str, tuple[float, float, float, float]]:
    """What each tidy-list label looks like from above: the footprint of the config objects it covers, widened by `tol`.
    An object name covers itself; a category covers the objects mapped to it in naming.object_category. A category nobody maps
    to has no prior and so can never be tidied (fail closed)."""
    n = cfg.get("naming", {}) or {}
    objs = {o["name"]: footprint(o) for o in cfg["sim"]["objects"] if o.get("goal")}
    cats = n.get("object_category", {})
    priors = {}
    def box(fps):
        L, W = [f[0] for f in fps], [f[1] for f in fps]
        return (min(L) / tol, max(L) * tol, min(W) / tol, max(W) * tol)
    for name, fp in objs.items():
        priors[name] = box([fp])
    for cat in n.get("categories", DEFAULT_CATEGORIES):
        members = [objs[o] for o, c in cats.items() if c == cat and o in objs]
        if members:
            priors[cat] = box(members)
    return priors


def _policy(p: str) -> str:
    if p not in POLICIES:
        raise ValueError(f"unknown_policy must be one of {POLICIES}, got {p!r}")
    return p


@dataclass
class LabelSet:
    objects: dict[str, str]                       # known object name -> destination container
    categories: dict[str, str]                    # planner category -> destination container
    do_not_touch: tuple[str, ...] = DEFAULT_PERSONAL      # personal items: recognised, never picked
    unknown_goal: str = "bin"                           # where `unknown` goes when unknown_policy is "bin"
    unknown_policy: str = "ask"                         # ask | leave | bin: what to do with a candidate nothing names
    personal_share: float = 0.15                        # a personal item with at least this share of the softmax wins, even if another label leads
    prompts: dict[str, str] = field(default_factory=dict)
    object_category: dict[str, str] = field(default_factory=dict)    # known object -> its category (for scoring only)
    min_share: float = 0.3
    # 1.7.7 tidy rule: BOWL/BIN only for a label on the tidy list (objects with a goal + categories that have known members) that
    # clears tau for its container, leads the next competing label by `margin`, and whose footprint fits the label's prior.
    # Everything else is left (ask until Phase 2). Defaults are neutral (the old behaviour); configs/default.yaml sets them.
    tau_bowl: float = 0.0
    tau_bin: float = 0.0
    margin: float = 0.0
    size_priors: dict[str, tuple[float, float, float, float]] | None = None   # label -> (len_lo, len_hi, wid_lo, wid_hi) in metres; None = no gate

    @classmethod
    def from_config(cls, cfg: dict) -> "LabelSet":
        n = cfg.get("naming", {}) or {}
        return cls(objects={o["name"]: o["goal"] for o in cfg["sim"]["objects"]},
                   categories=dict(n.get("categories", DEFAULT_CATEGORIES)),
                   do_not_touch=tuple(n.get("personal_items", n.get("do_not_touch", DEFAULT_PERSONAL))),
                   unknown_goal=n.get("unknown_goal", "bin"), unknown_policy=_policy(n.get("unknown_policy", "ask")),
                   personal_share=float(n.get("personal_share", 0.15)), prompts=dict(n.get("prompts", {})),
                   object_category=dict(n.get("object_category", {})), min_share=float(n.get("min_share", 0.3)),
                   tau_bowl=float(n.get("tau_bowl", 0.0)), tau_bin=float(n.get("tau_bin", 0.0)), margin=float(n.get("margin", 0.0)),
                   size_priors=size_priors_from_config(cfg) if n.get("geometry_gate", False) else None)

    @property
    def labels(self) -> list[str]:
        # an object that is also on the do-not-touch list (phone, keys, wallet in the novel suite) is one label, not two: a duplicate
        # splits that text's share in half and it falls below `min_share`
        return list(dict.fromkeys([*self.objects, *self.categories, *self.do_not_touch]))

    def query(self, label: str) -> str:
        return self.prompts.get(label) or DEFAULT_PROMPTS.get(label) or f"a photo of a {label.replace('_', ' ')}"

    def destination(self, label: str) -> str | None:
        if label in self.objects:
            return self.objects[label]
        if label in self.categories:
            return self.categories[label]
        return None if label in self.do_not_touch else self.unknown_goal

    def touch(self, label: str) -> bool:
        return label not in self.do_not_touch

    @property
    def personal_items(self) -> tuple[str, ...]:
        return self.do_not_touch

    def tau(self, label: str) -> float:
        dest = self.destination(label)
        return max(self.min_share, self.tau_bin if dest == "bin" else self.tau_bowl if dest == "bowl" else self.tau_bin)

    def gate(self, label: str, length: float, width: float) -> str:
        """'' when the footprint fits the label, else the reason. Fails closed when the gate is on and the label has no prior."""
        if self.size_priors is None:
            return ""
        pr = self.size_priors.get(label)
        if pr is None:
            return "no_prior"
        return "" if pr[0] <= length <= pr[1] and pr[2] <= width <= pr[3] else "geometry"

    def action(self, label: str) -> str:
        """tidy | leave | ask for a label: personal items are left, `unknown` follows unknown_policy, everything else is tidied."""
        if label in self.do_not_touch:
            return "leave"
        if label == UNKNOWN:
            return {"ask": "ask", "leave": "leave", "bin": "tidy"}[self.unknown_policy]
        return "tidy"


def crop_candidate(rgb: np.ndarray, mask: np.ndarray, margin: float = 0.2, grey: int = GREY, dilate: int = 2) -> np.ndarray:
    """The mask's bounding box plus `margin` of its size on every side, background outside the (slightly grown) mask set to grey."""
    h, w = mask.shape
    rows, cols = np.nonzero(mask)
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    my, mx = int(round(margin * (y1 - y0))), int(round(margin * (x1 - x0)))
    y0, y1, x0, x1 = max(y0 - my, 0), min(y1 + my, h), max(x0 - mx, 0), min(x1 + mx, w)
    keep = ndimage.binary_dilation(mask, iterations=dilate) if dilate else mask
    out = np.where(keep[..., None], rgb, np.uint8(grey)).astype(np.uint8)
    return out[y0:y1, x0:x1]


class CandidateNamer:
    def __init__(self, labels: LabelSet, backend: CropBackend | None = None, min_share: float | None = None, margin: float = 0.2, **hf_kwargs):
        """min_share: a candidate only gets a label if that label takes at least this share of its softmax over all labels
        (1/len(labels) is "no idea"); otherwise it is `unknown`."""
        self.labels = labels
        self.names = labels.labels
        self.queries = [labels.query(n) for n in self.names]
        if backend is None:
            from .openvocab import HFBackend
            backend = HFBackend(**hf_kwargs)
        self.backend, self.min_share, self.margin = backend, labels.min_share if min_share is None else min_share, margin

    def shares(self, rgb: np.ndarray, cands: Sequence["Candidate"]) -> np.ndarray:
        """(n_candidates, n_labels): how each candidate's crop splits among the labels."""
        crops = [crop_candidate(rgb, c.mask, self.margin) for c in cands]
        z = np.asarray(self.backend.score_crops(crops, self.queries), float).reshape(len(cands), len(self.names))
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def __call__(self, frame, cands: list["Candidate"]) -> list["Candidate"]:
        if not cands:
            return cands
        share = self.shares(frame.rgb, cands)
        order = sorted(((share[i, j], i, j) for i in range(len(cands)) for j in range(len(self.names))), reverse=True)
        chosen: dict[int, tuple[str, float]] = {}
        used: set[str] = set()
        for s, i, j in order:
            if s < self.min_share:
                break
            name = self.names[j]
            if i in chosen or (name in self.labels.objects and name in used):
                continue
            chosen[i] = (name, float(s))
            if name in self.labels.objects:
                used.add(name)
        personal = [self.names.index(n) for n in self.labels.do_not_touch if n in self.names]
        for i, c in enumerate(cands):
            label, score = chosen.get(i, (UNKNOWN, float(share[i].max())))
            if personal and label not in self.labels.do_not_touch:
                # a false "leave" costs one object left on the table, a false "tidy" can put a phone in the bin: the bar is lower
                k = max(personal, key=lambda j: share[i, j])
                if share[i, k] >= self.labels.personal_share:
                    label, score = self.names[k], float(share[i, k])
            c.label, c.label_score = label, score
            c.action = self.labels.action(label)
            c.why = ""
            if c.action == "tidy":
                c.why = self._why_not(c, share[i], label, score)
                if c.why:
                    c.action = {"ask": "ask", "leave": "leave", "bin": "ask"}[self.labels.unknown_policy]
            c.destination = self.labels.destination(label) if c.action == "tidy" else None
            c.touch = c.action == "tidy"
            c.shares = {n: float(share[i, k]) for k, n in enumerate(self.names)}
        return cands


    def _why_not(self, c, row: np.ndarray, label: str, score: float) -> str:
        """Reason a labelled candidate is not tidied ('' = tidy): share under tau for its container, too close to a different
        label, or a footprint that does not fit what the label looks like. Same-category labels do not count as competitors."""
        L = self.labels
        if label == UNKNOWN:
            return ""                      # unknown_policy decides
        if score < L.tau(label):
            return "below_tau"
        same = {label, L.object_category.get(label), *[o for o, k in L.object_category.items() if k == label]}
        same |= {k for k in (L.object_category.get(label),) if k}
        rival = max((float(row[k]) for k, n in enumerate(self.names) if n not in same), default=0.0)
        if score - rival < L.margin:
            return "margin"
        return L.gate(label, float(c.length), float(c.width))


class ColourBackend:
    """No-model baseline: a crop scores best for the text whose configured colour is closest to the crop's mean colour.
    Needs `colour_by_query` (text -> rgb 0..1); texts with no colour (categories) score very low, so it can only name known objects."""

    def __init__(self, colour_by_query: dict[str, Sequence[float]], sharpness: float = 25.0):
        self.colours, self.k = colour_by_query, sharpness

    @classmethod
    def from_config(cls, cfg: dict, labels: LabelSet) -> "ColourBackend":
        rgba = {o["name"]: o["rgba"][:3] for o in cfg["sim"]["objects"]}
        return cls({labels.query(n): rgba[n] for n in labels.objects})

    def score_crops(self, crops, queries):
        out = np.full((len(crops), len(queries)), -50.0)
        for i, c in enumerate(crops):
            px = c.reshape(-1, 3)
            px = px[~(px == GREY).all(axis=1)]
            mean = (px.mean(axis=0) if len(px) else np.full(3, GREY)) / 255.0
            for j, q in enumerate(queries):
                if q in self.colours:
                    out[i, j] = -self.k * float(np.linalg.norm(mean - np.asarray(self.colours[q], float)))
        return out


def tidy_goal(targets, containers: set[str]):
    """The hero goal from named targets: every candidate we may touch goes inside its destination. Do-not-touch items are left out."""
    from ..core.goal import GoalGraph
    items = [{"rel": "inside", "obj": t.id, "to": t.destination} for t in targets if t.touch and t.destination]
    return GoalGraph.from_dict({"goal": items}, {t.id for t in targets}, set(containers))
