"""Config loading. One YAML file, read as a plain dict."""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


ARMS_DIR = REPO_ROOT / "configs" / "arms"


def load_config(path: str | Path | None = None, arm: str | None = None) -> dict:
    """The config as a dict. `arm` (or the HEED_ARM environment variable) picks an arm profile from configs/arms/<name>.yaml,
    merged over the default (which is the SO-101). None or "so101" = the default unchanged."""
    import os
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return with_arm(cfg, arm if arm is not None else os.environ.get("HEED_ARM"))


def arm_profiles() -> list[str]:
    return ["so101", *sorted(p.stem for p in ARMS_DIR.glob("*.yaml"))]


def _merge(base: dict, upd: dict) -> dict:
    """Dicts merge key by key; anything else (numbers, lists) is replaced."""
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def with_arm(cfg: dict, name: str | None) -> dict:
    """A copy of the config with an arm profile merged in (None, "" or the config's own arm: unchanged)."""
    import copy
    if name in (None, "", cfg.get("arm", {}).get("name", "so101")):
        return cfg
    f = ARMS_DIR / f"{name}.yaml"
    if not f.exists():
        raise ValueError(f"unknown arm {name!r}; choose from {', '.join(arm_profiles())}")
    with open(f, "r", encoding="utf-8") as fh:
        return _merge(copy.deepcopy(cfg), yaml.safe_load(fh))


# Containers sized for the gripper (2.9 follow-up, pick-from-container). The default bowl (floor radius 5 cm) and bin (11 x 9 cm inside) are
# too small for the SO-101's fixed pad (48 mm wide) to reach an object inside without touching a wall: apple/orange/block pickups from them fail with
# COLLISION. From floor radius 6 cm and a 13 x 11 cm bin, 20/20 pickups succeed (docs/container_pick.md). Phase 1 results keep the default containers.
PRESETS = {
    # wide: room for three objects to lie in the bowl and in the bin without touching, so one can be taken out again after "tidy the table"
    "wide": {"bowl": {"floor_radius": 0.08, "center": [0.17, -0.19]}, "bin": {"inner_half": [0.09, 0.07], "center": [0.17, 0.19]}},
    # same size as wide, but a bowl with steeper sides (a flat-bottomed salad bowl instead of a 20-degree dish): tilt_deg is the wall's lean from vertical
    "wide_flat": {"bowl": {"floor_radius": 0.08, "center": [0.17, -0.19], "tilt_deg": 8}, "bin": {"inner_half": [0.09, 0.07], "center": [0.17, 0.19]}},
    "wide_straight": {"bowl": {"floor_radius": 0.08, "center": [0.17, -0.19], "tilt_deg": 0}, "bin": {"inner_half": [0.09, 0.07], "center": [0.17, 0.19]}},
    "roomy": {"bowl": {"floor_radius": 0.06, "center": [0.16, -0.17]}, "bin": {"inner_half": [0.065, 0.055], "center": [0.16, 0.17]}},   # centres move out so six objects still fit on the table
}


def with_preset(cfg: dict, name: str | None) -> dict:
    """A copy of the config with a container preset applied (None or "default": unchanged)."""
    import copy
    if name in (None, "", "default"):
        return cfg
    if name not in PRESETS:
        raise ValueError(f"unknown container preset {name!r}; choose from default, {', '.join(PRESETS)}")
    out = copy.deepcopy(cfg)
    for cname, upd in PRESETS[name].items():
        out["sim"]["containers"][cname].update(upd)
    return out
