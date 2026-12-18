"""The novel-object suite: seen objects (tier A) plus objects built in configs/novel_objects.yaml (tiers B-E).

    cfg = novel_config()                       # default config + every novel object (tiers B..E)
    names = pick_layout(cfg, seed)             # which objects are on the table in this layout
    world.reset(seed, names)                   # the rest are parked away

A layout holds one seen object, two novel rigid or flat ones and one cloth or distractor. The free part of the spawn fan (after the bowl
and the bin) only has room for about four objects of this size.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

from smartarm.config import REPO_ROOT, load_config

NOVEL_CONFIG = REPO_ROOT / "configs" / "novel_objects.yaml"
TIERS = ("A", "B", "C", "D", "E")


def novel_config(base: dict | None = None, path: str | Path | None = None, tiers: tuple[str, ...] = ("B", "C", "D", "E")) -> dict:
    """A copy of the base config whose object list also holds the novel objects of `tiers`; every object gets a `tier` key."""
    cfg = copy.deepcopy(base or load_config())
    extra = yaml.safe_load(open(path or NOVEL_CONFIG, encoding="utf-8"))
    for o in cfg["sim"]["objects"]:
        o.setdefault("tier", "A")
    cfg["sim"]["objects"] += [copy.deepcopy(o) for o in extra["objects"] if o["tier"] in tiers]
    naming = cfg.setdefault("naming", {})
    naming.setdefault("object_category", {}).update(extra.get("naming", {}).get("object_category", {}))
    naming.setdefault("prompts", {}).update(extra.get("naming", {}).get("prompts", {}))
    return cfg


def by_tier(cfg: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {t: [] for t in TIERS}
    for o in cfg["sim"]["objects"]:
        out[o.get("tier", "A")].append(o["name"])
    return out


def pick_layout(cfg: dict, seed: int, seen: int = 1, rigid_flat: int = 2, attempt: int = 0, mode: str = "default") -> list[str]:
    """Names on the table for `seed`: `seen` of tier A, `rigid_flat` of B and C together, and one extra that alternates with the seed
    between a cloth (D) and a distractor (E). The spawn fan left free by the bowl and the bin holds about four such objects."""
    rng = np.random.default_rng(10_000 + seed + 1_000_000 * attempt)
    t = by_tier(cfg)
    extra = t["D"] if seed % 2 == 0 else t["E"]
    pools = [(t["A"], seen), (t["B"] + t["C"], rigid_flat), (extra, 1)]
    if mode == "personal":          # 1.7.7 safety sets: two personal items, one seen object, one other (so ~half of all objects are personal)
        pools = [(t["A"], 1), (t["B"] + t["C"] + t["D"], 1), (t["E"], 2)]
    elif mode != "default":
        raise ValueError(f"unknown layout mode {mode!r}")
    names: list[str] = []
    for pool, n in pools:
        n = min(n, len(pool))
        if n:
            names += [pool[i] for i in rng.choice(len(pool), n, replace=False)]
    return names


def reset_novel(world, seed: int, tries: int = 10, mode: str = "default") -> list[str]:
    """`world.reset(seed, names)` with the layout of `pick_layout`; the rare draw that does not fit is redrawn (same seed, next attempt).
    Returns the names on the table."""
    for attempt in range(tries):
        names = pick_layout(world.cfg, seed, attempt=attempt, mode=mode)
        try:
            world.reset(seed, names)
            return names
        except RuntimeError:
            continue
    raise RuntimeError(f"seed {seed}: no layout fits after {tries} draws")
