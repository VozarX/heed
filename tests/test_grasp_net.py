"""The ready-made grasp network (benchmark only): a bar on the table is held across its narrow side, in the middle, and its width comes from the depth."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from smartarm.skills.grasp_net import NetGraspFinder  # noqa: E402


def scene(turn):
    r, c = np.mgrid[0:480, 0:640]
    x, y = (240 - r) * 0.0015, (320 - c) * 0.0015                    # as the overhead camera sees the table
    along, across = x * math.cos(turn) + y * math.sin(turn), -x * math.sin(turn) + y * math.cos(turn)
    bar = (abs(along) < 0.06) & (abs(across) < 0.015)
    height = np.where(bar, 0.03, 0.0)
    rgb = np.where(bar[..., None], (150, 60, 50), (222, 205, 170)).astype(np.uint8)
    return bar, SimpleNamespace(rgb=rgb), SimpleNamespace(points=np.stack([x, y, height], -1), height=height)


@pytest.mark.parametrize("turn", [0.0, 0.6, 1.57, 2.4])
def test_bar(turn):
    g = NetGraspFinder().grasps_on(*scene(turn))[0]
    off = (g.az - (turn + math.pi / 2) + math.pi / 2) % math.pi - math.pi / 2
    assert abs(off) < 0.35 and math.hypot(g.x, g.y) < 0.045 and abs(g.width - 0.03) < 0.007 and g.low < 0.01
