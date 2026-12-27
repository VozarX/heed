"""Target marking: "pick up the marked object" / "put it in the marked container" instead of naming it.

`mark_target` tints the target's pixels in an overhead picture taken before the arm moves. The result is a normal RGB image that stays the same for the
whole pick (the policy's third camera, `observation.images.target`). In the sim the mask comes from `SimWorld.render_masks`; on the real arm it comes
from the detector + segmenter. Training masks are made slightly imperfect (grown/shrunk and shifted), because real ones are.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

PROMPT = "pick up the marked object"
PLACE_PROMPT = "put it in the marked container"   # place episodes: the destination container is tinted
TINT = np.array([255, 0, 255], np.float32)
ALPHA = 0.65


def jitter_mask(mask: np.ndarray, seed: int) -> np.ndarray:
    """Grow or shrink by a few pixels and shift by up to 3, deterministic per seed. Always keeps small objects visible (they are only grown)."""
    rng = np.random.default_rng([seed, 4177])
    grow = int(rng.integers(-1, 5))
    out = mask
    if grow > 0:
        out = ndimage.binary_dilation(mask, iterations=grow)
    elif grow < 0 and mask.sum() > 200:
        out = ndimage.binary_erosion(mask, iterations=-grow)
    dy, dx = (int(v) for v in rng.integers(-3, 4, size=2))
    return ndimage.shift(out.astype(np.uint8), (dy, dx), order=0).astype(bool)


def mark_target(rgb: np.ndarray, mask: np.ndarray, seed: int | None = None) -> np.ndarray:
    """`rgb` with the masked pixels tinted. `seed` = None: the mask as it is (run time); a number: jittered (recording)."""
    if seed is not None:
        mask = jitter_mask(mask, seed)
    out = rgb.copy()
    out[mask] = ((1 - ALPHA) * out[mask] + ALPHA * TINT).astype(np.uint8)
    return out
