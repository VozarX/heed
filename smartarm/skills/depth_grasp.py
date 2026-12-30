"""Diverse picking, step 3: where can the two fingers close around part of an object? Read from one overhead depth picture.

No object name, size, kind or model is used, and nothing is learned. The depth picture becomes a height map of the table. For 12 jaw directions and
several depths, every spot on the target is checked: is there something between the fingers that is narrow enough, do the fingers have free room to go
down on both sides, does the hand stay clear above it, and do the pads meet it squarely? The best spots come back in order, so that the caller
takes the first one the arm can reach. The gripper is described by a few lengths (`Jaws`); the values are the Robotiq 2F-85's.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .ground_truth import ObjectEstimate


@dataclass(frozen=True)
class Jaws:
    max_width: float = 0.073           # widest part to close on: 81.5 mm open, less 4 mm of room on each side
    side_room: float = 0.004           # least room beside the part for a finger to go down
    opening: float = 0.0815            # between the pads, fully open
    spares: tuple = (0.018, 0.008)     # the pick opens this much wider than the part; the second, tighter one only where the first has no room
    finger: float = 0.014              # thickness of a finger, outwards
    pad: float = 0.022                 # width of the pads, across the closing direction
    pad_height: float = 0.030          # the part is held over at most this much height
    # the hand above the pads, measured on the 2F-85 model (Dec 29): from this height over the pads' lower edge, the linkage reaches this far out from the open
    # pads, at least this far from the middle of the grip, and is this wide to each side (m)
    links: tuple = ((0.010, 0.019, 0.0, 0.011), (0.020, 0.022, 0.0, 0.011), (0.030, 0.026, 0.0, 0.013), (0.040, 0.033, 0.041, 0.016), (0.050, 0.034, 0.050, 0.017),
                    (0.060, 0.034, 0.060, 0.018), (0.070, 0.034, 0.066, 0.020), (0.080, 0.034, 0.070, 0.022), (0.090, 0.034, 0.070, 0.026))
    palm_up: float = 0.098             # nothing under the hand may stand higher than this over the pads' lower edge
    palm_half: tuple = (0.070, 0.038)  # half size of the hand, along and across the closing direction
    miss: float = 0.004                # keep the linkage and the palm this far from the neighbours: arm and camera are a little off
    # how far the pads' lower edge hangs below the pinch point, against the gap between the pads (mm): the fingertips swing down as they close
    gap_mm: tuple = (0, 7, 16, 26, 35, 44, 53, 61, 70, 78, 85)
    hang_mm: tuple = (17.7, 17.9, 17.8, 17.4, 16.6, 15.4, 13.9, 12.0, 9.8, 7.3, 4.6)

    def hang(self, width: float) -> float:
        return float(np.interp(1000 * width, self.gap_mm, self.hang_mm)) / 1000


@dataclass
class Grasp:
    x: float
    y: float
    low: float          # height of the pads' lower edge once closed
    az: float           # closing direction
    width: float        # of the part between the pads
    score: float
    why: dict
    spare: float = 0.018   # how much wider than the part the fingers open


class HeightMap:
    """Height over the table on a regular grid. `seen` is False where the camera could not look (behind something tall)."""

    def __init__(self, points: np.ndarray, height: np.ndarray, target: np.ndarray, centre: np.ndarray, half: float, cell: float = 0.002):
        """points (H, W, 3), height (H, W) over the table plane, target (H, W) bool: the pixels of the object."""
        self.cell, self.half, self.centre = cell, half, np.asarray(centre, float)
        n = int(round(2 * half / cell)) + 1
        ok = np.isfinite(points).all(-1) & (np.abs(points[..., 0] - centre[0]) < half + 0.01) & (np.abs(points[..., 1] - centre[1]) < half + 0.01)
        ij = np.round((points[ok][:, :2] - (self.centre - half)) / cell).astype(int)
        h, t = np.maximum(height[ok], 0), target[ok]
        keep = ((ij >= 0) & (ij < n)).all(1)
        ij, h, t = ij[keep], h[keep], t[keep]
        H, T = np.full((n, n), -1.0), np.zeros((n, n), bool)
        np.maximum.at(H, (ij[:, 0], ij[:, 1]), h)
        np.logical_or.at(T, (ij[:, 0], ij[:, 1]), t)
        # pixels are a little coarser than the cells: a cell without a point takes the nearest one, if that is close
        dist, (a, b) = ndimage.distance_transform_edt(H < 0, return_indices=True)
        self.H, self.T = np.where(dist <= 2.5, H[a, b], 0.0), T[a, b] & (dist <= 2.5)
        self.seen = dist <= 2.5


def hand_hits(g: Grasp, points: np.ndarray, height: np.ndarray, jaws: Jaws) -> bool:
    """Would the open hand, coming straight down for this grasp, touch any of these points (N, 3) with these heights over the table?"""
    d = points[:, :2] - np.array([g.x, g.y])
    u = np.array([math.cos(g.az), math.sin(g.az)])
    along, across, h = np.abs(d @ u), np.abs(d @ np.array([-u[1], u[0]])), np.nan_to_num(height)
    pad = min(jaws.opening, g.width + g.spare) / 2                   # inner face of the open pads
    m = jaws.miss
    hit = (along > pad - m) & (along < pad + jaws.finger + m) & (across < jaws.pad / 2 + m) & (h > max(g.low - 0.002, 0.004))
    for up, out_by, least, half in jaws.links:
        hit |= (along > pad - m) & (along < max(pad + out_by, least) + m) & (across < half + m) & (h > g.low + up)
    hit |= (along < jaws.palm_half[0] + m) & (across < jaws.palm_half[1] + m) & (h > g.low + jaws.palm_up)
    return int(hit.sum()) >= 2


def _disc(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def clean_with_outlines(points: np.ndarray, height: np.ndarray, outlines, K: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray,
                        plane=(np.array([0.0, 0.0, 1.0]), 0.0), table_noise: float = 0.006, least: float = 0.005, edge_px: int = 4, containers=()) -> tuple[np.ndarray, np.ndarray]:
    """Repair a real depth picture with the outlines found in the colour picture: (points, height).

    A real camera has holes on shiny, clear and dark things and sees the bare table a few millimetres up or down. Inside an outline there is something: holes take
    the height of the nearest measured point of the same object, and nothing in it is lower than `least`. Outside all outlines, what rises less than
    `table_noise` is the bare table; anything higher stays, since an object can be missed in the colour picture.
    Depth also smears an object's edge over a few pixels, which makes it look wider and its sides sloping. The colour outline knows the edge: within `edge_px`
    of it, the inside is as high as the object is just further in, and the outside is table.
    containers: indices of outlines known to be bowls, pots and the like. Shiny metal gives holes and nonsense, so where much of one has no depth it is taken for
    what it is: a rim along its outline, as high as the highest solid measurement near it, and hollow inside. Things lying in it keep their own height."""
    h, rows, cols = height.astype(float).copy(), *height.shape
    covered = np.zeros(h.shape, bool)
    hollow = [np.asarray(outlines[i], bool) for i in containers]
    order = sorted((np.asarray(m, bool) for m in outlines), key=lambda m: -m.sum())      # small things last: they may lie in or on big ones
    filled = h.copy()
    for m in order:
        covered |= m
        own = m.copy()
        for n in order:                                       # leave out what lies on it: its height is not this object's
            if n is not m and n.sum() < m.sum():
                own &= ~n
        ok = own & np.isfinite(h)
        if ok.sum() < 5:
            filled[own] = np.where(np.isfinite(filled[own]), filled[own], least)
            continue
        a, b = ndimage.distance_transform_edt(~ok, return_indices=True, return_distances=False)
        if any(np.array_equal(m, c) for c in hollow) and (~np.isfinite(h[own])).mean() > 0.2:
            whole = ndimage.binary_fill_holes(m)                  # a hole in its outline is something lying in it, not a rim
            framed = np.pad(whole, 1, mode="edge")                # nor is there one where the picture cuts it off
            deep = ndimage.distance_transform_edt(framed)[1:-1, 1:-1]
            y, x = np.mgrid[0:rows, 0:cols]
            cy, cx = (v.mean() for v in np.nonzero(whole))
            away = (x - K[0, 2]) * (x - cx) + (y - K[1, 2]) * (y - cy) > 0      # on the side towards the middle of the picture the outline is the foot of the outer wall
            near = own & (deep <= 25) & np.isfinite(h)
            top = float(np.percentile(h[near], 85)) if near.sum() > 20 else least
            filled[own] = np.where((deep <= 6) & away, max(top, least), min(0.2 * top, 0.008))[own]
            continue
        whole = np.where(np.isfinite(h), h, h[a, b])
        whole = np.minimum(whole, np.percentile(whole[own], 95) + 0.003)          # single spikes
        rim = own & (ndimage.distance_transform_edt(m) <= edge_px)
        inner = ndimage.maximum_filter(np.where(own, whole, -np.inf), footprint=_disc(edge_px))
        filled[own] = np.maximum(np.where(rim, inner, whole)[own], least)
    smear = ndimage.distance_transform_edt(~covered) <= edge_px if covered.any() else covered
    bare = ~covered & (~np.isfinite(h) | (h < table_noise) | smear)
    filled[bare] = 0.0
    v, u = np.mgrid[0:rows, 0:cols]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -np.ones(h.shape)], -1) @ np.asarray(cam_rot).T
    n, d = plane
    t = (filled - d - np.asarray(cam_pos) @ n) / (ray @ n)     # where each pixel's line of sight meets that height
    return np.asarray(cam_pos) + ray * t[..., None], filled


def _runs(body: np.ndarray):
    """For each cell of (rows, cols): first and last column of the unbroken run of True it lies in (cols, -1 where False)."""
    n = body.shape[1]
    col = np.arange(n)[None]
    start = np.maximum.accumulate(np.where(~body, col, -1), axis=1) + 1
    end = np.minimum.accumulate(np.where(~body, col, n)[:, ::-1], axis=1)[:, ::-1] - 1
    return np.where(body, start, n), np.where(body, end, -1)


def _extent(m: np.ndarray) -> np.ndarray:
    """Cells from the first to the last True in each row."""
    return np.where(m.any(1), m.shape[1] - m[:, ::-1].argmax(1) - m.argmax(1), 0)


def find_grasps(hm: HeightMap, jaws: Jaws = Jaws(), directions: int = 12, count: int = 12) -> list[Grasp]:
    """The best straight-down pinches on the target, best first, different ones before near copies."""
    cell, H0 = hm.cell, hm.H
    if not hm.T.any():
        return []
    n = H0.shape[0]
    ii, jj = np.nonzero(hm.T)
    weight = np.maximum(H0[ii, jj], 0.002)                              # column of material under each cell: a stand-in for the centre of mass
    com = np.array([np.average(ii, weights=weight), np.average(jj, weights=weight)])
    size = max(0.02, 2 * cell * math.sqrt(np.average((ii - com[0]) ** 2 + (jj - com[1]) ** 2, weights=weight)))
    top = float(np.percentile(H0[hm.T], 98))
    c0 = (n - 1) / 2
    G = np.arange(n) - c0
    px = lambda m: max(1, int(round(m / cell)))  # noqa: E731
    pad = px(jaws.pad) | 1
    out: list[Grasp] = []
    tallest = float(H0.max())
    for az in np.arange(directions) * math.pi / directions:
        u, v = np.array([math.cos(az), math.sin(az)]), np.array([-math.sin(az), math.cos(az)])
        # turned map: columns run along the closing direction, rows across it
        I = c0 + G[None, :] * u[0] + G[:, None] * v[0]
        J = c0 + G[None, :] * u[1] + G[:, None] * v[1]
        A = ndimage.map_coordinates(H0, [I, J], order=0, mode="constant")
        T = ndimage.map_coordinates(hm.T.astype(np.uint8), [I, J], order=0, mode="constant").astype(bool)
        S = ndimage.map_coordinates(hm.seen.astype(np.uint8), [I, J], order=0, mode="constant", cval=1).astype(bool)
        wide = ndimage.maximum_filter1d(A, pad, axis=0)                 # highest thing over the pad's width: what a finger would hit
        hidden = ndimage.maximum_filter1d((~S).astype(np.uint8), pad, axis=0)
        broad: dict = {}
        palm = ndimage.maximum_filter(A, size=(2 * px(jaws.palm_half[1]) + 1, 2 * px(jaws.palm_half[0]) + 1))
        for low in _levels(top):
            body = wide > low + 0.002
            # one candidate for each unbroken run in each row: every wall of something hollow by itself, and the whole thing from outside
            found = []
            for solid in (body, body | T):
                a, b = _runs(solid)
                rows, cols = np.nonzero(solid & T)
                if len(rows):
                    found.append(np.stack([rows, a[rows, cols], b[rows, cols]], 1))
            if not found:
                continue
            uniq = np.unique(np.concatenate(found), axis=0)
            r, a, b = uniq.T
            w = (b - a + 1) * cell
            room = px(jaws.side_room)
            fin = px(jaws.finger)
            ok = (w <= jaws.max_width) & (a - room - fin >= 0) & (b + room + fin < n)      # the map ends well outside the object
            r, a, b, w = r[ok], a[ok], b[ok], w[ok]
            if not len(r):
                continue
            # free room where the open fingers come down. They stand (opening - width) / 2 beside the part; the first 6 mm next to it do not count: a real
            # depth picture smears the edge there, and the part's own sloping foot is pushed or closed on anyway
            floor = max(low - 0.002, 0.004)                              # what a finger may pass over
            ok, spare = np.zeros(len(r), bool), np.zeros(len(r))
            blind, within, both_in = np.zeros(len(r)), np.zeros(len(r)), np.zeros(len(r))
            for extra in jaws.spares:
                stand = (np.minimum(jaws.opening, w + extra) - w) / 2
                i0 = np.maximum(np.round(np.minimum(stand, 0.006) / cell).astype(int), room)
                i1 = np.round((stand + jaws.finger) / cell).astype(int)
                zone = np.arange(0, i1.max())[None]
                use = (zone >= i0[:, None]) & (zone < i1[:, None])
                il, ir = np.clip(a[:, None] - 1 - zone, 0, n - 1), np.clip(b[:, None] + 1 + zone, 0, n - 1)
                share = lambda M, at: np.where(use, M[r[:, None], at], 0).sum(1) / use.sum(1)  # noqa: B023, E731
                free = np.maximum(np.where(use, wide[r[:, None], il], 0.0).max(1), np.where(use, wide[r[:, None], ir], 0.0).max(1)) <= floor
                for up, out_by, least, half in jaws.links:           # and room for the linkage above the pads, which is wider than they are
                    if tallest <= low + up:
                        break
                    if up not in broad:
                        broad[up] = ndimage.maximum_filter1d(A, 2 * px(half + jaws.miss) + 1, axis=0)
                    near = np.maximum(stand, 0.0)                    # from the part's edge: the open pad ...
                    far = np.maximum(stand + out_by, least - w / 2) + jaws.miss      # ... to the end of the linkage
                    j0, j1 = np.round(near / cell).astype(int), np.ceil(far / cell).astype(int)
                    z2 = np.arange(0, j1.max())[None]
                    on = (z2 >= j0[:, None]) & (z2 < j1[:, None])
                    zl, zr = np.clip(a[:, None] - 1 - z2, 0, n - 1), np.clip(b[:, None] + 1 + z2, 0, n - 1)
                    free &= np.maximum(np.where(on, broad[up][r[:, None], zl], 0).max(1), np.where(on, broad[up][r[:, None], zr], 0).max(1)) <= low + up
                new = free & ~ok
                in_l, in_r = share(T, il), share(T, ir)
                blind[new], spare[new] = (share(hidden, il) + share(hidden, ir))[new], extra
                within[new], both_in[new] = np.maximum(in_l, in_r)[new], np.minimum(in_l, in_r)[new]
                ok |= new
            mid = ((a + b) / 2).round().astype(int)
            ok &= palm[r, mid] <= low + jaws.palm_up
            r, a, b, w, mid, blind, within, both_in, spare = (q[ok] for q in (r, a, b, w, mid, blind, within, both_in, spare))
            if not len(r):
                continue
            # how squarely do the pads meet it: over the pad's width, how many lines have material near both edges?
            k = np.arange(-(pad // 2), pad // 2 + 1)
            rr = np.clip(r[:, None] + k[None], 0, n - 1)
            strip = A[rr] > low + 0.002                                   # (m, pad, n)
            col = np.arange(n)[None, None]
            inside = strip & (col >= a[:, None, None]) & (col <= b[:, None, None])
            has = inside.any(2)
            first = np.where(has, inside.argmax(2), 10**6)
            last = np.where(has, n - 1 - inside[..., ::-1].argmax(2), -(10**6))
            near = 0.003 / cell
            square_l, square_r = (first <= a[:, None] + near).mean(1), (last >= b[:, None] - near).mean(1)
            both = ((first <= a[:, None] + near) & (last >= b[:, None] - near)).mean(1)
            # a corner is a wedge: squeezed, it slides out of the fingers. How much wider does the part get along the pads (0 = parallel sides), and how slanted is it?
            kk = np.where(has, k[None].astype(float), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # rows without the part
                kk -= np.nanmean(kk, axis=1, keepdims=True)
            spread = np.maximum(np.nansum(kk**2, axis=1), 1e-9)
            la = np.nansum(kk * np.where(has, first, 0), axis=1) / spread
            lb = np.nansum(kk * np.where(has, last, 0), axis=1) / spread
            wedge, slant = np.abs(lb - la), np.abs(lb + la) / 2
            seg = np.where(inside, A[rr], 0.0)
            bite = np.minimum(seg.max((1, 2)) - low, jaws.pad_height)
            own = np.where(inside, T[rr], False).sum((1, 2)) / np.maximum(inside.sum((1, 2)), 1)      # it must be the target, not its neighbour
            off = np.hypot(r - _row(com, c0, v), (a + b) / 2 - _row(com, c0, u)) * cell
            slack = (jaws.opening - w) / 2
            # do its sides stand up, or lean inwards like the upper half of a ball, off which the pads slip? (mm of lean per mm of height)
            higher = A[rr] > low + 0.002 + np.minimum(0.008, 0.6 * bite)[:, None, None]
            upper = _extent((higher & inside).any(1)) * cell      # from edge to edge: a cup is as wide at its rim as below
            lean = np.maximum(w - upper, 0) / 2 / np.minimum(0.008, np.maximum(0.6 * bite, 0.002)) * (bite > 0.008)      # on something flat there is no side to judge
            # a ball is widest half its width below its top, which the camera cannot see; pads that meet it lower than that squeeze it upwards out of the grip
            peak = seg.max((1, 2))
            cap = _extent((np.where(inside, A[rr], 0) > (peak - np.minimum(0.004, 0.25 * w))[:, None, None]).any(1)) * cell
            roundness = np.clip(1.4 * (1 - cap / w), 0, 1) * (peak - low < 1.3 * w)
            pinch = low + np.interp(1000 * w, jaws.gap_mm, jaws.hang_mm) / 1000
            under = np.clip((peak - w / 2 + 0.005 - pinch) / 0.006, 0, 1) * roundness
            # a finger inside the object (a cup) is the second choice: there may be something in it
            score = (1.0 * np.minimum(bite / 0.018, 1.0) + 0.8 * both + 0.4 * np.minimum(square_l, square_r)
                     - 1.2 * np.minimum(off / size, 1.5) - 6.0 * off
                     - 0.5 * np.clip((0.012 - slack) / 0.008, 0, 1) - 0.4 * blind - 0.5 * np.clip((lean - 0.3) / 0.7, 0, 1) - 0.8 * under - 0.6 * within - 0.8 * both_in - 0.2 * (spare < jaws.spares[0])
                     - 1.0 * np.clip((wedge - 0.3) / 0.9, 0, 1) - 0.3 * np.clip((slant - 0.2) / 0.6, 0, 1))
            good = (own > 0.7) & (bite >= min(0.004, 0.5 * top)) & (np.minimum(square_l, square_r) >= 0.2)
            for q in np.nonzero(good)[0][np.argsort(-score[good])][:40]:
                along, across = (a[q] + b[q]) / 2 - c0, r[q] - c0
                p = hm.centre + cell * (along * u + across * v)
                out.append(Grasp(float(p[0]), float(p[1]), low, float(az), float(w[q]), float(score[q]),
                                 dict(bite=round(float(bite[q]), 4), both=round(float(both[q]), 2), lean=round(float(lean[q]), 2), wedge=round(float(wedge[q]), 2), off=round(float(off[q]), 3), blind=round(float(blind[q]), 2)), float(spare[q])))
    out.sort(key=lambda g: -g.score)
    pick: list[Grasp] = []
    for g in out:
        if all(math.hypot(g.x - q.x, g.y - q.y) > 0.010 or abs((g.az - q.az + math.pi / 2) % math.pi - math.pi / 2) > 0.3 or abs(g.low - q.low) > 0.008 for q in pick):
            pick.append(g)
            if len(pick) >= count:
                break
    return pick


def _row(com, c0, axis) -> float:
    """Where the centre of mass falls along one axis of the turned map."""
    return c0 + float((com - c0) @ axis)


def _levels(top: float) -> list[float]:
    """Heights for the pads' lower edge: 1.5 mm over the table, then every 6 mm up to 12 mm below the top."""
    lv = [0.0015]
    z = 0.0075
    while z <= top - 0.012:
        lv.append(z)
        z += 0.006
    if top > 0.016:
        lv.append(top - 0.008)                                 # something small lying on a plate or in a bowl
    if top > 0.03:
        lv.append(top - 0.012)
        lv.append(top - 0.025)
    return sorted({round(v, 4) for v in lv})


class DepthGraspFinder:
    """`plan_locate` for `ClassicalSkills`: finds the target in the depth picture, looks for places to grasp it and returns the best one the arm can reach."""

    def __init__(self, locator, jaws: Jaws = Jaws()):
        """locator: something with `_discover()` like `GenericLocator`."""
        self.locator, self.jaws, self.skills = locator, jaws, None
        self.grasps: list[Grasp] = []
        self.last_frame, self.last_candidates = None, []

    def grasps_on(self, mask: np.ndarray, frame, disc, without=()) -> list[Grasp]:
        """without: outlines of neighbours to leave out, as if they were not there."""
        from smartarm.perception.discovery import world_points
        P, height = getattr(disc, "points", None), getattr(disc, "height", None)
        if P is None:
            P = world_points(frame, disc.cam_pos, disc.cam_rot)
            height = P @ disc.plane[0] + disc.plane[1]
        for m in without:
            height = np.where(m & ~mask, 0.0, height)
        xy = P[mask][:, :2]
        lo, hi = xy.min(0), xy.max(0)
        hm = HeightMap(P, np.nan_to_num(height), mask, (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2 + 0.06))
        return find_grasps(hm, self.jaws)

    def estimate(self, name: str, g: Grasp) -> ObjectEstimate:
        """The grasp in the words `pick` understands: a short bar lying across the closing direction, held at a given height."""
        bite = max(g.why["bite"], 0.004)
        return ObjectEstimate(name, np.array([g.x, g.y, g.low + bite / 2]), g.az - math.pi / 2, "capsule", bite / 2, bite / 2, g.width / 2,
                              g.width, 0.0, grasp_z=g.low + self.jaws.hang(g.width), open_extra=g.spare)

    def best(self, name: str, mask: np.ndarray, frame, disc, avoid=()) -> ObjectEstimate | None:
        """The best grasp the arm can reach without touching a neighbour; `avoid`: grasps that have failed before."""
        self.grasps = [g for g in self.grasps_on(mask, frame, disc)
                       if all(math.hypot(g.x - q.x, g.y - q.y) > 0.015 or abs((g.az - q.az + math.pi / 2) % math.pi - math.pi / 2) > 0.5 or abs(g.low - q.low) > 0.009 for q in avoid)]
        sk = self.skills
        for g in self.grasps:
            est = self.estimate(name, g)
            if sk is None:
                return est
            roll, fail, az = sk.kin.roll, sk.plan_failure, sk.last_az
            plan = sk._plan_grasp(est, est.grasp_z + sk.hover)
            sk.kin.roll, sk.plan_failure, sk.last_az = roll, fail, az
            if plan is not None and plan[4] <= sk.max_tilt:
                self.chosen = g
                return est
        return None


class CheckedPick:
    """Pick, ask "am I really holding it?", and try the next best grasp if not (step 4).

    The check uses only what the real arm has: the finger position (something keeps the fingers apart, also after the way back to the home pose) and a second
    depth picture (the object no longer stands where it stood). The outcome never comes from the simulator."""

    def __init__(self, skills, locate, tries: int = 3, stay: float = 0.5, empty: float = 1.2, on_table=None):
        """locate(name) -> (mask, frame, disc) of the target now, or None when it is not seen. stay: it counts as still there when more than this share
        of its old outline is still as high as it was. empty: fingers closer than this (mm) hold nothing; closed on air they stop at 0.5-1.1 mm."""
        self.empty, self.on_table = empty, on_table          # on_table(name) -> is it still seen on the table after the lift? (None: not known)
        self.sk, self.locate, self.tries, self.stay = skills, locate, tries, stay
        self.finder = DepthGraspFinder(None)
        self.finder.skills = skills
        self.log: list[dict] = []

    def _gap(self) -> float:
        """Gap between the pads now (mm), from the finger position."""
        return self.sk._gap_mm(float(self.sk.arm.get_joint_state().position[-1]))

    def _heights(self, frame, disc) -> np.ndarray:
        from smartarm.perception.discovery import world_points
        if getattr(disc, "height", None) is not None:
            return disc.height
        n, d = disc.plane
        return np.nan_to_num(world_points(frame, disc.cam_pos, disc.cam_rot) @ n + d)

    @staticmethod
    def tallest(mask: np.ndarray, disc, within: float = 0.25) -> float:
        """Height of the tallest other thing near the target (0 when nothing is known about the others)."""
        found = getattr(disc, "found", None)
        if not found or getattr(disc, "points", None) is None:
            return 0.0
        middle = np.nanmedian(disc.points[mask][:, :2], axis=0)
        tops = [c.top_z for c in found if (c.mask & mask).sum() < 0.5 * min(c.mask.sum(), mask.sum()) and np.linalg.norm(c.centroid[:2] - middle) < within]
        return max(tops, default=0.0)

    cramped = 0.2              # a grip that scores less is not used while making room could give a good one

    def crowded(self, mask: np.ndarray, frame, disc, better: float = 0.0) -> bool:
        """Would there be a grip (that scores `better`) if the neighbours were gone?"""
        others = [c.mask for c in getattr(disc, "found", None) or [] if (c.mask & mask).sum() < 0.5 * min(c.mask.sum(), mask.sum())]
        return bool(others) and any(g.score > better for g in self.finder.grasps_on(mask, frame, disc, without=others)[:3])

    def still_there(self, before: np.ndarray, mask: np.ndarray, after: np.ndarray) -> float:
        """Share of the old outline that is as high as before (within 8 mm, or half the height of something low)."""
        h = before[mask]
        return float((np.abs(after[mask] - h) < np.minimum(0.008, 0.5 * np.maximum(h, 0.002))).mean())

    @staticmethod
    def looks_same(before: np.ndarray, after: np.ndarray, mask: np.ndarray, change: float = 25.0) -> float:
        """Share of the old outline that has kept its colour."""
        return float((np.linalg.norm(before[mask].astype(float) - after[mask].astype(float), axis=-1) < change).mean())

    def holds(self, gap_lift: float, gap_home: float, width: float, there: float) -> bool:
        """The verdict: something is between the pads, it is about as wide as what was aimed at (soft or sloping things may be a good deal narrower), it did not
        slip on the way, and the object has left its place."""
        return bool(gap_home > max(self.empty, 0.12 * 1000 * width) and gap_home > 0.5 * gap_lift and there < self.stay)

    def pick(self, name: str, look) -> dict:
        """look() -> (frame, disc): a depth picture with the arm at home. Returns said (is it held?), why, tries."""
        sk, tried, self.log = self.sk, [], []
        why = ""
        for k in range(self.tries):
            seen = self.locate(name)
            if seen is None:
                why = "NOT_DETECTED"
                break
            mask, frame, disc = seen
            here = np.argwhere(mask).mean(0)
            usual = sk.hover
            sk.over_all = self.tallest(mask, disc, within=1.0) + 0.025
            sk.hover = max(usual, self.tallest(mask, disc) + 0.025)       # come and go above the neighbours, with the object hanging below the fingers
            if tried and np.linalg.norm(here - tried[-1][0]) > 4:       # it was pushed: the old spots mean nothing any more
                tried = []
            est = self.finder.best(name, mask, frame, disc, avoid=[g for _, g in tried])
            if est is None and self.finder.grasps and sk.hover > usual:
                sk.hover = usual
                est = self.finder.best(name, mask, frame, disc, avoid=[g for _, g in tried])
            if est is not None and not tried and not getattr(sk, "cramped_ok", False) and self.finder.chosen.score < self.cramped and self.crowded(mask, frame, disc, better=self.cramped + 0.4):
                est, self.finder.grasps, why = None, [], "BLOCKED"        # only a bad grip is left, and the neighbours are the reason
            if est is None:
                sk.hover = usual
                why = why or ("UNREACHABLE" if self.finder.grasps else "BLOCKED" if self.crowded(mask, frame, disc) else "NO_GRASP")
                break
            before = self._heights(frame, disc)
            if getattr(sk, "on_grasp", None):
                sk.on_grasp(name, self.finder.chosen, k + 1)
            real, sk._plan_locate = sk._plan_locate, lambda _n, e=est: e
            try:
                sk._pick_as_box({"object": name})
            finally:
                sk.hover = usual
                sk._plan_locate = real                             # or the next try looks where the object was, and takes the neighbour that moved there
            at_lift = self._gap()
            wide = 1000 * self.finder.chosen.width
            if getattr(sk, "trust_fingers", False) and max(self.empty, 0.5 * wide) < at_lift < 1.1 * wide:
                if getattr(sk, "on_step", None):
                    sk.on_step("fingers", gap_mm=round(at_lift, 1))
                self.log.append(dict(gap_lift=round(at_lift, 1), gap_home=round(at_lift, 1), there=None, held=True, width=round(self.finder.chosen.width, 3), score=round(self.finder.chosen.score, 2)))
                sk.held = est
                return dict(said=True, why="", tries=k + 1)
            with sk._carry_speed(min(0.5, getattr(sk, "_held_scale", 1.0))):
                sk.arm.move_to_joints(sk._full(sk.home[:sk.n_ik], sk.home[sk.n_ik], False))
            sk.arm.wait(0.3)
            at_home = self._gap()
            if getattr(sk, "on_step", None):
                sk.on_step("fingers", gap_mm=round(at_home, 1))
                sk.on_step("gone")
            f2, d2 = look()
            there = self.still_there(before, mask, self._heights(f2, d2))
            if getattr(d2, "outliner", None) is None and getattr(d2, "repair", False) and np.median(before[mask]) < max(0.012, 3 * d2.noise):
                there = self.looks_same(frame.rgb, f2.rgb, mask)       # too low to tell by its height in a quick look: is its picture still there?
            held = self.holds(at_lift, at_home, self.finder.chosen.width, there)
            if held and self.on_table is not None and self.on_table(name):
                held, there = False, 1.0                           # something is in the fingers, but the object only moved aside: they hold a neighbour
            self.log.append(dict(gap_lift=round(at_lift, 1), gap_home=round(at_home, 1), there=round(there, 2), held=held, width=round(self.finder.chosen.width, 3), score=round(self.finder.chosen.score, 2)))
            if held:
                sk.held = est
                return dict(said=True, why="", tries=k + 1)
            why = "NOT_LIFTED" if there >= self.stay else "LOST"
            tried.append((here, self.finder.chosen))
            # gone from the table, and the closed fingers feel nothing: it may ride on top of them (Dec 30: a ball did, and fell where the camera cannot see)
            sk.unsure = bool(getattr(sk, "trust_fingers", False) and there < self.stay and self.locate(name) is None)
            sk.recover({})
        return dict(said=False, why=why, tries=len(self.log))
