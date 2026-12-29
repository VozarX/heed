"""Outlines of things on the table from one colour picture, without a picture of the empty table and without a model.

    masks = TableColour()(rgb, height, ignore)       # list of (H, W) bool

Depth finds what stands up from the table. A card, a coin or a thin lid hardly does, yet it is easy to see: it has another colour than the table around it.
The table's own colour is fitted in this very picture (it changes slowly across it, with the light), from the pixels that depth says are flat. What differs from it is a
thing, unless it is a shadow: the same colour, only darker. This needs a table of one colour; on a patterned one the spread of the table's own colour raises the
threshold until little is left, and an outline model (SAM 3, as on the desk photos) has to give the outlines instead: TableDiscovery takes either.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_EIGHT = np.ones((3, 3), bool)


class TableColour:
    def __init__(self, least: float = 12.0, spreads: float = 5.0, shadow: float = 0.35, flat: float = 0.004, raised: float = 0.0025):
        """least, spreads: how far from the table's colour (0-441) a pixel must be, at least and in units of the table's own spread.
        shadow: a pixel of the table's hue counts as shadow down to this brightness, unless the depth around it says that something `raised` this much (metres)
        lies there: a piece of brown wood on a wooden table. flat: metres, what depth takes for the bare table."""
        self.least, self.spreads, self.shadow, self.flat, self.raised = least, spreads, shadow, flat, raised
        self.table = self.limit = None

    def fit(self, rgb: np.ndarray, use: np.ndarray, rounds: int = 4) -> np.ndarray:
        """The empty table as this picture would show it: a smooth surface through each colour channel, robust against the things lying on it."""
        h, w = use.shape
        v, u = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
        A = np.stack([np.ones_like(u), u, v, u * v, u * u, v * v, u ** 3, v ** 3, u * u * v, u * v * v], -1)
        ok = use.copy()
        for _ in range(rounds):
            rows = np.argwhere(ok)
            rows = rows[:: max(1, len(rows) // 20000)]
            coef = np.linalg.lstsq(A[rows[:, 0], rows[:, 1]], rgb[rows[:, 0], rows[:, 1]], rcond=None)[0]
            table = A @ coef
            off = np.linalg.norm(rgb - table, axis=-1)
            self.spread = float(np.median(off[use]))
            ok = use & (off < max(3 * self.spread, 4.0))
        return table

    def differs(self, rgb: np.ndarray, height: np.ndarray, ignore: np.ndarray) -> np.ndarray:
        rgb = rgb.astype(float)
        h = np.nan_to_num(height, nan=1.0)
        ignore = ignore | ndimage.binary_dilation(ndimage.binary_opening(h < -0.02, structure=_EIGHT), iterations=3)      # beyond the table's edge
        use = ~ignore & (np.abs(h) < self.flat)
        if use.sum() < 500:
            return np.zeros(use.shape, bool)
        table = self.table = self.fit(rgb, use)
        limit = self.limit = max(self.least, self.spreads * self.spread)
        s = (rgb * table).sum(-1) / np.maximum((table * table).sum(-1), 1)              # brightness compared with the table
        hue = np.linalg.norm(rgb - s[..., None] * table, axis=-1)                       # what is left when that is taken out
        off = np.linalg.norm(rgb - table, axis=-1)
        up = ndimage.uniform_filter(np.where(np.isfinite(height), height, 0.0).clip(-0.01, 0.02), 5) > self.raised       # averaged, against the noise of single pixels
        in_shade = (s < 1) & (s > self.shadow) & (hue < limit * np.maximum(s, 0.3)) & ~up
        return (off > limit) & ~in_shade & ~ignore

    def __call__(self, rgb: np.ndarray, height: np.ndarray, ignore: np.ndarray) -> list[np.ndarray]:
        m = self.differs(rgb, height, ignore)
        m = ndimage.binary_opening(m, structure=np.ones((2, 2), bool))
        labels, n = ndimage.label(m, structure=_EIGHT)
        return [labels == k for k in range(1, n + 1)]


def join(height_masks: list, colour_masks: list, least_px: int, touch_px: int = 2, halo_px: int = 0) -> list[tuple[np.ndarray, set]]:
    """One mask per thing from both cues: [(mask, {"depth"} / {"rgb"} / both)].

    An outline that lies on one height cluster adds its flat parts to it. Several height clusters in one outline are one thing when flat material connects them
    (a spoon: its neck is too low for depth). Closer than `touch_px` they are things that touch in the picture, and each pixel goes to the nearest.
    An outline on no height cluster is a flat thing of its own, if it is large enough.
    halo_px: a real camera smears an object's edge outwards; height this close around an outline, but outside it, is that smear and is left out."""
    if halo_px and colour_masks:
        inside = np.any(colour_masks, axis=0)
        halo = ~inside & (ndimage.distance_transform_edt(~inside) <= halo_px)
        height_masks = [m & ~halo for m in height_masks]
        height_masks = [m for m in height_masks if m.sum() >= least_px]
    height_masks = [m.copy() for m in height_masks]
    for c in colour_masks:
        hit = [k for k, m in enumerate(height_masks) if (c & m).any()]
        for a in hit[1:]:
            far = ndimage.distance_transform_edt(~height_masks[a])
            for b in hit[:hit.index(a)]:
                if height_masks[b].any() and far[height_masks[b]].min() > touch_px:
                    height_masks[a] |= height_masks[b]
                    height_masks[b][:] = False
    height_masks = [m for m in height_masks if m.any()]
    out = [[m.copy(), {"depth"}] for m in height_masks]
    left = []
    for c in colour_masks:
        hit = [k for k, m in enumerate(height_masks) if (c & m).any()]
        if not hit:
            left.append(c)
            continue
        new = c & ~np.any([height_masks[k] for k in hit], axis=0)
        if len(hit) > 1:
            near = np.argmin([ndimage.distance_transform_edt(~height_masks[k]) for k in hit], axis=0)
        for j, k in enumerate(hit):
            part = new if len(hit) == 1 else new & (near == j)
            if part.any():
                out[k][0] |= part
                out[k][1].add("rgb")
    out += [[c, {"rgb"}] for c in left if c.sum() >= least_px]
    return [(m, s) for m, s in out]


def join_instances(height_masks: list, outlines: list, least_px: int, halo_px: int = 0) -> list[tuple[np.ndarray, set]]:
    """Like `join`, for outlines that each are one object (a vision model's): they are taken as they are, so things that touch stay apart. What lies on a larger
    outline is cut out of it. Height that no outline explains is something the model did not see, and stays an object of its own."""
    order = sorted(outlines, key=lambda m: m.sum())
    out, smaller = [], np.zeros(order[0].shape, bool) if order else None
    for m in order:
        own = m & ~smaller
        smaller = smaller | m
        if own.sum() >= 6:
            tall = any((own & h).any() for h in height_masks)
            out.append((own, {"depth", "rgb"} if tall else {"rgb"}))
    if order:
        known = ndimage.distance_transform_edt(~smaller) <= halo_px
        for h in height_masks:
            labels, n = ndimage.label(ndimage.binary_opening(h & ~known, structure=_EIGHT) if (h & known).any() else h, structure=_EIGHT)
            out += [(labels == k, {"depth"}) for k in range(1, n + 1) if (labels == k).sum() >= least_px]
        return out
    return [(h.copy(), {"depth"}) for h in height_masks]
