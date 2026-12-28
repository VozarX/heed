"""The shape-diversity suite (row 2.12 / A1): objects grouped by shape class, with train and held-out objects.

    cfg = shape_config()                              # default config + every object of configs/shape_suite.yaml
    target, names = shape_layout(cfg, seed)           # one target and two distractors from other classes
    world.reset(seed, names)

Classes by measured dimensions (`classify`); each object also names its class in the config and tests/test_shapes.py checks that the two agree.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import yaml

from smartarm.config import REPO_ROOT, load_config

SHAPE_CONFIG = REPO_ROOT / "configs" / "shape_suite.yaml"
CLASSES = ("thin_long", "flat", "small_round", "medium_round", "box", "tall_thin", "irregular")


def shape_config(base: dict | None = None, path: str | Path | None = None) -> dict:
    """A copy of the base config whose object list also holds the suite's objects. Every object gets `shape_class`, `split` and (hero objects) its goal."""
    cfg = copy.deepcopy(base or load_config())
    suite = yaml.safe_load(open(path or SHAPE_CONFIG, encoding="utf-8"))
    hero = suite.get("hero", {})
    for o in cfg["sim"]["objects"]:
        o.setdefault("tier", "A")
        if o["name"] in hero:
            o.update({k: v for k, v in hero[o["name"]].items() if k != "goal"})
    have = {o["name"] for o in cfg["sim"]["objects"]}
    for o in suite["objects"]:
        if o["name"] not in have:
            o = copy.deepcopy(o)
            o["tier"] = "S"                    # not a hero object: footprint circles 20% tighter, as for the novel suite
            cfg["sim"]["objects"].append(o)
    return cfg


def dims(o: dict) -> tuple[float, float, float]:
    """(length, width, height) in metres of an object at rest: footprint long side, footprint short side, vertical extent."""
    s, kind = o["size"], o["kind"]
    if kind == "sphere":
        return 2 * s[0], 2 * s[0], 2 * s[0]
    if kind == "box":
        a, b = sorted((2 * s[0], 2 * s[1]), reverse=True)
        return a, b, 2 * s[2]
    if kind == "capsule":
        return 2 * (s[0] + s[1]), 2 * s[0], 2 * s[0]
    if kind in ("compound", "mesh"):
        a, b = sorted((2 * s[0], 2 * s[1]), reverse=True)
        return a, b, 2 * s[2]
    raise ValueError(f"unknown object kind {kind!r}")


def classify(o: dict) -> str:
    """The shape class of an object config, from its dimensions."""
    length, width, height = dims(o)
    if height < 0.015 and length / width > 4:      # before `flat`: a 7 mm pencil is thin and long, not flat
        return "thin_long"
    if height < 0.008:
        return "flat"
    if height > 2 * length:
        return "tall_thin"
    if o["kind"] == "sphere":
        return "small_round" if 2 * o["size"][0] < 0.025 else "medium_round"
    if o["kind"] == "box":
        return "box"
    return "irregular"


def objects_of(cfg: dict, shape_class: str | None = None, split: str | None = None) -> list[str]:
    """Names of the suite's objects (those that have a shape_class), optionally one class and/or split."""
    return [o["name"] for o in cfg["sim"]["objects"]
            if o.get("shape_class") and (shape_class is None or o["shape_class"] == shape_class) and (split is None or o.get("split") == split)]


def goal_of(cfg: dict, name: str) -> str:
    return next(o["goal"] for o in cfg["sim"]["objects"] if o["name"] == name)


def shape_layout(cfg: dict, seed: int, split: str = "train", distractors: int = 2, attempt: int = 0) -> tuple[str, list[str]]:
    """(target, names on the table) for `seed`. Targets cycle through the split's objects class by class, so every class gets the same number of
    trials; distractors are drawn from other classes (any split: they only have to stay on the table)."""
    order = [n for c in CLASSES for n in objects_of(cfg, c, split)]
    target = order[seed % len(order)]
    tc = next(o["shape_class"] for o in cfg["sim"]["objects"] if o["name"] == target)
    others = [n for n in objects_of(cfg) if n != target and next(o["shape_class"] for o in cfg["sim"]["objects"] if o["name"] == n) != tc]
    rng = np.random.default_rng(20_000 + seed + 1_000_000 * attempt)
    pick = rng.choice(len(others), distractors, replace=False)
    return target, [target] + [others[i] for i in pick]


class ShapeTruth:
    """Ground-truth stand-in for perception on the shape suite: the exact pose, with the size and heading the camera's geometry-first estimate would give
    (footprint long and short side, heading of the long side, round or flat-sided), not the box approximation of GroundTruthLocator, which is only exact
    for cubes. Spheres and capsules keep their own kinds."""

    def __init__(self, world):
        self.world = world

    def __call__(self, name: str):
        from smartarm.skills.ground_truth import GroundTruthLocator, ObjectEstimate, yaw_of
        pose = self.world.object_poses().get(name)
        if pose is None:
            return None
        o = self.world.object_cfg[name]
        if o["kind"] in ("sphere", "capsule"):
            return GroundTruthLocator(self.world)(name)
        length, width, height = dims(o)
        yaw = yaw_of(pose.quaternion, "box")
        if o["size"][1] > o["size"][0]:
            yaw += np.pi / 2                                   # the long side is the body's y axis
        round_ = o["kind"] == "compound" and all(p["shape"] in ("cylinder", "sphere", "capsule") for p in o["parts"])
        return ObjectEstimate(name, pose.position.copy(), float(yaw), "generic", height / 2, o["_rest_z"], width / 2, half_length=length / 2,
                              fill=0.79 if round_ else 1.0)


class PerturbedTruth:
    """ShapeTruth with the position and heading errors an overhead camera makes (A3 test): the position moves by a random vector inside a disc of `xy_cm`,
    the heading by a uniform angle of +-`yaw_deg`. `reseed` once per trial so that a run is repeatable and with/without-look runs see the same errors."""

    def __init__(self, world, xy_cm: float = 1.5, yaw_deg: float = 25.0):
        self.truth, self.xy, self.yaw = ShapeTruth(world), xy_cm / 100.0, np.radians(yaw_deg)
        self.rng = np.random.default_rng(0)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed + 777)

    def __call__(self, name: str):
        import dataclasses
        est = self.truth(name)
        if est is None:
            return None
        r, a = self.xy * math.sqrt(self.rng.uniform()), self.rng.uniform(0, 2 * math.pi)
        pos = est.position + np.array([r * math.cos(a), r * math.sin(a), 0.0])
        return dataclasses.replace(est, position=pos, yaw=float(est.yaw + self.rng.uniform(-self.yaw, self.yaw)))
