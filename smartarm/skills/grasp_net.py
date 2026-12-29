"""A ready-made grasp network in the place of our own grasp finder, as an outside benchmark: GR-ConvNet v3 (Kumra, Joshi, Sahin, IROS 2020).

It looks at a square of the colour and depth picture and says for every pixel how good a grasp from straight above would be there, at which angle and how wide.
Code of the network and trained weights: https://github.com/skumra/robotic-grasping (BSD 3-Clause, Copyright (c) 2019 Sulabh Kumra, Multi-Agent Bio-Robotics
Laboratory, Rochester Institute of Technology; licence text in assets/models/GRCONVNET_LICENSE). The weights are theirs, unchanged, stored as plain tensors.

What we add, and what the network does not give: only pixels on the target count (it does not know which object is meant), and the height: the pads go `reach` below
the surface at the grasp point, or down to the table. Pictures go in like in its own code: depth and colour less their mean, 224 x 224. The width of the object
between the fingers is measured in the depth picture (`part`).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from smartarm.skills.depth_grasp import DepthGraspFinder, Grasp

MODELS = Path(__file__).resolve().parents[2] / "assets" / "models"
SIZE = 224


def build(channels: int = 32):
    """The network, layer names as in the original so that its weights fit."""
    import torch.nn as nn
    import torch.nn.functional as F

    class Residual(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv1, self.bn1, self.conv2, self.bn2 = nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c)

        def forward(self, x):
            return x + self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))

    class Net(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv1, self.bn1 = nn.Conv2d(4, c, 9, 1, 4), nn.BatchNorm2d(c)
            self.conv2, self.bn2 = nn.Conv2d(c, 2 * c, 4, 2, 1), nn.BatchNorm2d(2 * c)
            self.conv3, self.bn3 = nn.Conv2d(2 * c, 4 * c, 4, 2, 1), nn.BatchNorm2d(4 * c)
            self.res1, self.res2, self.res3, self.res4, self.res5 = (Residual(4 * c) for _ in range(5))
            self.conv4, self.bn4 = nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1, output_padding=1), nn.BatchNorm2d(2 * c)
            self.conv5, self.bn5 = nn.ConvTranspose2d(2 * c, c, 4, 2, 2, output_padding=1), nn.BatchNorm2d(c)
            self.conv6 = nn.ConvTranspose2d(c, c, 9, 1, 4)
            self.pos_output, self.cos_output, self.sin_output, self.width_output = (nn.Conv2d(c, 1, 2) for _ in range(4))

        def forward(self, x):
            x = F.relu(self.bn3(self.conv3(F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))))))
            for r in (self.res1, self.res2, self.res3, self.res4, self.res5):
                x = r(x)
            x = self.conv6(F.relu(self.bn5(self.conv5(F.relu(self.bn4(self.conv4(x)))))))
            return self.pos_output(x), self.cos_output(x), self.sin_output(x), self.width_output(x)
    return Net(channels)


_loaded: dict = {}


def network(name: str):
    import torch
    if name not in _loaded:
        net = build()
        net.load_state_dict(torch.load(MODELS / f"{name}.pt", weights_only=True, map_location="cpu"))
        _loaded[name] = net.eval()
    return _loaded[name]


class NetGraspFinder(DepthGraspFinder):
    def __init__(self, locator=None, model: str = "grconvnet3_jacquard", side: float = 0.45, reach: float = 0.040, **kw):
        """side: how much of the table the network sees around the target (m). reach: how far below the surface the pads go (m)."""
        super().__init__(locator, **kw)
        self.model, self.side, self.reach = model, side, reach

    def maps(self, mask, frame, disc):
        """(quality, angle, width in pixels, pixel -> picture (row, column), metres per pixel) on the network's square."""
        import torch
        rows, cols = np.nonzero(mask)
        centre = np.array([(rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2])
        scale = float(np.nanmedian(np.linalg.norm(np.diff(disc.points[..., :2], axis=1), axis=-1)))          # metres per pixel of the camera picture
        step = self.side / SIZE / scale
        g = np.mgrid[0:SIZE, 0:SIZE] - (SIZE - 1) / 2
        at = centre[:, None, None] + g * step
        take = lambda im: ndimage.map_coordinates(im, at, order=1, mode="nearest")  # noqa: E731
        smooth = (lambda im: ndimage.gaussian_filter(im, 0.4 * step)) if step > 1.2 else (lambda im: im)
        depth = -take(smooth(np.nan_to_num(disc.height)))                                                    # farther is larger; the mean goes out anyway
        rgb = np.stack([take(smooth(frame.rgb[..., k].astype(float))) for k in range(3)]) / 255.0
        x = np.concatenate([np.clip(depth - depth.mean(), -1, 1)[None], rgb - rgb.mean()]).astype(np.float32)
        with torch.no_grad():
            q, c, s, w = (v.numpy().squeeze() for v in network(self.model)(torch.from_numpy(x)[None]))
        return ndimage.gaussian_filter(q, 2.0), ndimage.gaussian_filter(np.arctan2(s, c) / 2, 2.0), ndimage.gaussian_filter(150.0 * w, 1.0), at, self.side / SIZE

    @staticmethod
    def part(disc, middle, u, low: float, opening: float, per_row, per_col, at) -> float:
        """The network says how wide to open, not how wide the object is there, and the arm must know that: the fingertips swing down by up to 13 mm as they close.
        Measured in the depth picture along the closing direction, never wider than the network's opening."""
        t = np.linspace(-opening / 2, opening / 2, 41)
        rc = np.linalg.solve(np.stack([per_row, per_col], 1), (t[:, None] * u).T).T + np.array(at)
        ij = np.clip(np.round(rc).astype(int), 0, np.array(disc.height.shape) - 1)
        high = np.nan_to_num(disc.height[ij[:, 0], ij[:, 1]]) > low + 0.002
        if not high.any():
            return opening
        return float(np.clip(t[high].max() - t[high].min(), 0.004, opening))

    def grasps_on(self, mask, frame, disc, without=()) -> list[Grasp]:
        q, angle, width, at, metre = self.maps(mask, frame, disc)
        ij = np.round(at).astype(int)
        r, c = np.clip(ij[0], 0, mask.shape[0] - 1), np.clip(ij[1], 0, mask.shape[1] - 1)
        on = mask[r, c] & (ij[0] == r) & (ij[1] == c)
        q = np.where(on, q, -np.inf)
        P = disc.points[..., :2]                                                   # the picture's axes on the table: x, y (m) per row and per column
        per_row, per_col = np.nanmedian(np.diff(P, axis=0).reshape(-1, 2), axis=0), np.nanmedian(np.diff(P, axis=1).reshape(-1, 2), axis=0)
        out = []
        for _ in range(12):
            i, j = np.unravel_index(int(np.argmax(q)), q.shape)
            if not np.isfinite(q[i, j]):
                break
            a = angle[i, j]
            d = math.cos(a) * per_col - math.sin(a) * per_row                      # closing direction: angles count anticlockwise in the picture, rows downwards
            y, x = r[i, j], c[i, j]
            around = np.s_[max(y - 2, 0): y + 3, max(x - 2, 0): x + 3]
            top = float(np.nanmax(disc.height[around]))
            w = float(np.clip(width[i, j] * metre, 0.005, self.jaws.max_width))
            low = max(0.0015, top - self.reach)
            px, py = np.nanmedian(P[around].reshape(-1, 2), axis=0)
            w = self.part(disc, np.array([px, py]), d / np.linalg.norm(d), low, w, per_row, per_col, (y, x))
            out.append(Grasp(float(px), float(py), low, math.atan2(d[1], d[0]) % math.pi, w, float(q[i, j]), {"bite": max(top - low, 0.004)}, max(self.jaws.opening - w, 0.004)))
            q[max(i - 10, 0): i + 11, max(j - 10, 0): j + 11] = -np.inf
        return out
