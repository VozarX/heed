"""Wiring for the SigLIP crop namer with few-shot prototypes (checklist 1.7.7).

    labels = siglip_labels(cfg)                                   # LabelSet with the SigLIP tau / margin / personal_share from naming.siglip
    backend = make_siglip_backend(cfg, labels, device="cuda")     # PrototypeScorer around google/siglip-base-patch16-224, no shots yet
    ... build the arm, skills and a plain GenericLocator scanner ...
    enroll(backend, world, prepare, scanner, wanted=enroll_names(cfg))   # k example crops per seen object, from enrolment seeds (never dev/eval seeds)
    namer = CandidateNamer(labels, backend)

Enrolment uses ground truth only to say which candidate is which of the user's own objects, the way a person would show the arm a few labelled photos.
"""
from __future__ import annotations

import copy

import numpy as np

from .naming import CandidateNamer, LabelSet, crop_candidate

ENROL_FIRST_SEED = 5000            # clear of dev (0-499), evaluation (1000+) and demos (2000+) ranges


def siglip_cfg(cfg: dict) -> dict:
    """cfg with the `naming.siglip` overrides (tau_bowl, tau_bin, margin, personal_share, min_share) applied over `naming`."""
    out = copy.deepcopy(cfg)
    n = out.setdefault("naming", {})
    for k, v in (n.get("siglip", {}) or {}).items():
        if k in ("tau_bowl", "tau_bin", "margin", "personal_share", "min_share", "geometry_gate"):
            n[k] = v
    return out


def siglip_labels(cfg: dict) -> LabelSet:
    return LabelSet.from_config(siglip_cfg(cfg))


def make_siglip_backend(cfg: dict, labels: LabelSet, device: str = "cpu"):
    from .clipscore import CropClassifier, PrototypeScorer

    s = (cfg.get("naming", {}) or {}).get("siglip", {}) or {}
    base = CropClassifier(s.get("model", "google/siglip-base-patch16-224"), device=device)
    return PrototypeScorer(base, labels.labels, gamma=float(s.get("gamma", 1.0)), c0=float(s.get("c0", 0.85)), temperature=float(s.get("temperature", 3.0)))


def enroll_names(cfg: dict) -> list[str]:
    """Objects to enrol: the seen tier (A) when objects have tiers, else every object that has a goal."""
    objs = cfg["sim"]["objects"]
    tiered = [o["name"] for o in objs if o.get("tier") == "A"]
    return tiered or [o["name"] for o in objs if o.get("goal")]


def _iou(a, b) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def enroll(backend, world, prepare, scanner, wanted, k: int = 1, first_seed: int = ENROL_FIRST_SEED, max_layouts: int = 40) -> dict[str, list]:
    """Collect `k` example crops per wanted object. `prepare(seed)` resets the world (and clears the arm from view) and returns the object names in play; `scanner` is a
    plain GenericLocator (no namer). Candidates are matched to objects by mask overlap with the simulator's masks. Sets the shots on `backend` and returns them."""
    shots: dict[str, list] = {n: [] for n in wanted}
    for seed in range(first_seed, first_seed + max_layouts):
        if all(len(v) >= k for v in shots.values()):
            break
        names = prepare(seed)
        start = {n: p.position.copy() for n, p in world.object_poses().items() if n in names}
        targets = scanner.locate_all()
        frame, cands = scanner.last_frame, [t.candidate for t in targets]
        truth = world.render_masks("overhead")
        for n in wanted:
            if n not in names or len(shots[n]) >= k:
                continue
            best, bi = None, 0.0
            for c in cands:
                v = _iou(c.mask, truth[n])
                if v > bi:
                    best, bi = c, v
            if best is not None and bi > 0.5 and np.linalg.norm(best.centroid[:2] - start[n][:2]) < 0.03:
                shots[n].append(crop_candidate(frame.rgb, best.mask))
    missing = [n for n, v in shots.items() if not v]
    if missing:
        print(f"enrol: no example found for {missing} (text only for those)", flush=True)
    backend.set_shots({n: v for n, v in shots.items() if v})
    return shots
