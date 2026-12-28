"""The unseen-objects test (diverse picking, step 1): scanned household objects that nothing in HEED was tuned or trained on.

    cfg, target, others = unseen_config("hammer", seed=0)      # a world with this target and two other unseen objects
    names = [target, *others]; world.reset(seed, names)

Objects are listed in configs/unseen_objects.yaml (made by scripts/unseen_select.py, never edited by hand for a result). The scans themselves are not in git:
scripts/fetch_unseen.py downloads them (Google Scanned Objects, CC BY 4.0, and the YCB set, CC BY 4.0) to assets/unseen.
Splits: `dev` may be looked at and tuned on. `test` is only for final numbers: never tune a rule on it and never record a training demo with it.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

from smartarm.config import REPO_ROOT, load_config

LIST = REPO_ROOT / "configs" / "unseen_objects.yaml"
ASSETS = REPO_ROOT / "assets" / "unseen"
CLASSES = ("thin", "small", "round", "box", "irregular", "one_spot")      # one_spot: wider than the gripper opens, but it fits somewhere (a handle, a rim)


def load_list(path: str | Path = LIST) -> list[dict]:
    objects = yaml.safe_load(open(path, encoding="utf-8"))["objects"]
    for o in objects:                                        # YAML reads 4e-06 as text
        for k in ("size", "rest_quat", "rest_shift", "hull_share"):
            o[k] = [float(v) for v in o[k]]
    return objects


def files_of(o: dict, root: Path = ASSETS) -> tuple[Path, Path, list[Path]]:
    """(mesh to look at, its texture, convex pieces for contact)"""
    d = root / o["src"] / o["source_name"]
    if o["src"] == "gso":
        return d / "model.obj", d / "texture.png", sorted(d.glob("model_collision_*.obj"))
    return d / "textured.obj", d / "texture_map.png", sorted(d.glob("textured_coacd_*.stl"))


def entry(o: dict, root: Path = ASSETS) -> dict:
    """The object as the simulator's config wants it (kind `mesh`, see SimWorld._add_object)."""
    look, texture, hulls = files_of(o, root)
    if not look.exists() or not hulls:
        raise FileNotFoundError(f"{look.parent}: run  python3 scripts/fetch_unseen.py  first")
    return dict(name=o["name"], kind="mesh", size=list(o["size"]), mass=o["mass"], rgba=[0.7, 0.7, 0.7, 1.0], tier="U", shape_class=o["shape_class"], split=o["split"],
                files=dict(look=str(look), texture=str(texture), hulls=[str(h) for h in hulls]), scale=o["scale"], rest_quat=o["rest_quat"], rest_shift=o["rest_shift"], hull_share=o["hull_share"])


def unseen_config(target: str, seed: int = 0, distractors: int = 2, arm: str = "ur5e", objects: list[dict] | None = None, root: Path = ASSETS) -> tuple[dict, str, list[str]]:
    """Base config whose only objects are the target and `distractors` others of the same split (a world with all scans at once would be far too heavy)."""
    objects = objects or load_list()
    t = next(o for o in objects if o["name"] == target)
    pool = [o for o in objects if o["split"] == t["split"] and o["name"] != target and max(o["size"][:2]) < 0.08]
    rng = np.random.default_rng([seed, 5151, sum(map(ord, target))])
    others = [pool[i] for i in rng.choice(len(pool), min(distractors, len(pool)), replace=False)] if distractors else []
    cfg = copy.deepcopy(load_config(arm=arm))
    cfg["sim"]["objects"] = [entry(o, root) for o in (t, *others)]
    return cfg, target, [o["name"] for o in others]
