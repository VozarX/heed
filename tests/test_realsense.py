"""The simulated RealSense errors (sim/realsense.py) and their repair (perception/discovery.py)."""
import numpy as np

from smartarm.hardware.base import CameraFrame
from smartarm.perception.discovery import TableDiscovery, straighten
from smartarm.perception.outlines import TableColour
from smartarm.sim.realsense import AT, FX, RealDepth

H, W = 480, 640
K = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]])


class NoFixtures:
    def mask(self, P):
        return np.zeros((H, W), bool)


def scene(z=AT):
    """A bare table seen from `z` metres, a box 4 cm high and a card 1 mm high on it."""
    rgb, d = np.full((H, W, 3), (228, 207, 169), np.uint8), np.full((H, W), z, np.float32)
    box, card = np.zeros((H, W), bool), np.zeros((H, W), bool)
    box[200:270, 150:250], card[200:260, 400:490] = True, True
    rgb[box], rgb[card] = (150, 30, 40), (40, 60, 150)
    d[box], d[card] = z - 0.04, z - 0.001
    return CameraFrame(rgb, d, K, 0.0), box, card


def test_errors_are_as_large_as_measured_and_grow_with_the_square_of_the_distance():
    out = []
    for z in (AT, 2 * AT):
        f = CameraFrame(np.zeros((H, W, 3), np.uint8), np.full((H, W), z, np.float32), K, 0.0)
        out.append(float(np.nanstd(RealDepth(0, bow=0.0)(f).depth)))
    assert abs(out[0] - 0.0023) < 0.0004 and 3.5 < out[1] / out[0] < 4.5


def test_a_bent_table_is_straightened_and_what_stands_on_it_keeps_its_height():
    v, u = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
    h = 0.006 * u * u - 0.004 * v + np.random.default_rng(0).normal(0, 0.001, (H, W))
    h[200:270, 150:250] += 0.04
    out, noise = straighten(h, np.ones((H, W), bool))
    assert abs(np.median(out[210:260, 160:240]) - 0.04) < 0.001 and np.abs(np.median(out[:100])) < 0.001 and 0.0005 < noise < 0.0015


def test_box_and_card_are_found_with_sharp_edges_in_a_real_cameras_picture():
    f, box, card = scene()
    disc = TableDiscovery(NoFixtures(), np.array([0, 0, AT]), np.eye(3), outliner=TableColour(), repair=True)
    cands = disc(RealDepth(1)(f, [box, card]))
    assert len(cands) == 2
    for true, height in ((box, 0.04), (card, 0.005)):
        c = max(cands, key=lambda c: (c.mask & true).sum())
        assert (c.mask & true).sum() / (c.mask | true).sum() > 0.9
        assert np.isfinite(disc.points[c.mask]).all() and abs(np.median(disc.height[c.mask]) - height) < 0.005
    assert np.percentile(np.abs(disc.height[~(box | card)]), 90) < 0.001            # nothing stands on the bare table
