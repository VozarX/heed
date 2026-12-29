"""The depth grasp finder on height maps drawn by hand: it must find the part that fits between the fingers, and say no when nothing does."""
import math

import numpy as np

from smartarm.skills.depth_grasp import CheckedPick, DepthGraspFinder, HeightMap, Jaws, find_grasps

STEP = 0.0025


def scene(*boxes, target=0):
    """boxes: (x0, x1, y0, y1, height). The camera sees a point every 2.5 mm; all boxes up to `target` + 1 belong to the target."""
    a = np.arange(-0.2, 0.2, STEP)
    X, Y = np.meshgrid(a, a, indexing="ij")
    H, T = np.zeros_like(X), np.zeros(X.shape, bool)
    for i, (x0, x1, y0, y1, h) in enumerate(boxes):
        m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        H[m] = np.maximum(H[m], h)
        T |= m & (i <= target)
    return HeightMap(np.stack([X, Y, H], -1), H, T, np.zeros(2), 0.18)


def test_a_bar_is_closed_on_across_its_short_side():
    g = find_grasps(scene((-0.06, 0.06, -0.015, 0.015, 0.04)))[0]
    assert abs(g.az - math.pi / 2) < 0.01 and abs(g.width - 0.03) < 0.006
    assert math.hypot(g.x, g.y) < 0.02


def test_a_block_wider_than_the_jaws_has_no_grasp():
    assert find_grasps(scene((-0.06, 0.06, -0.06, 0.06, 0.05))) == [] or max(g.why["both"] for g in find_grasps(scene((-0.06, 0.06, -0.06, 0.06, 0.05)))) < 0.5


def test_a_wide_block_is_held_by_its_handle():
    g = find_grasps(scene((-0.06, 0.06, -0.06, 0.06, 0.05), (0.06, 0.14, -0.012, 0.012, 0.04), target=1))[0]
    assert g.x > 0.06 and abs(g.y) < 0.01 and g.width < 0.035


def test_the_fingers_need_room_beside_a_neighbour():
    free = find_grasps(scene((-0.015, 0.015, -0.015, 0.015, 0.04)))
    shut = find_grasps(scene((-0.015, 0.015, -0.015, 0.015, 0.04), (0.019, 0.08, -0.05, 0.05, 0.06), (-0.08, -0.019, -0.05, 0.05, 0.06)))
    assert any(abs(math.sin(g.az)) < 0.3 for g in free)
    assert shut and all(abs(math.sin(g.az)) > 0.7 for g in shut)        # only between the free sides


def test_the_estimate_puts_the_pads_at_the_chosen_height():
    g = find_grasps(scene((-0.06, 0.06, -0.015, 0.015, 0.04)))[0]
    est = DepthGraspFinder(None).estimate("thing", g)
    assert est.grasp_z == g.low + Jaws().hang(g.width) and est.grasp_z > 0.012
    assert abs(math.cos(est.yaw + math.pi / 2 - g.az)) > 0.999


def test_the_grip_check():
    cp = CheckedPick(None, None)
    assert cp.holds(40, 40, 0.044, 0.0)                  # as wide as expected, and gone from the table
    assert not cp.holds(0.9, 0.9, 0.044, 0.0)            # closed on air
    assert not cp.holds(40, 40, 0.044, 0.9)              # the fingers hold something, but the object still stands there
    assert not cp.holds(57, 0.7, 0.066, 0.0)             # lost on the way
    assert not cp.holds(3.3, 3.3, 0.050, 0.0)            # far narrower than what was aimed at
    assert cp.holds(1.7, 1.7, 0.010, 0.0)                # something thin


def test_a_ball_is_held_at_or_above_its_middle():
    a = np.arange(-0.2, 0.2, STEP)
    X, Y = np.meshgrid(a, a, indexing="ij")
    r = 0.0225
    d2 = X**2 + Y**2
    H = np.where(d2 < r * r, r + np.sqrt(np.maximum(r * r - d2, 0)), 0.0)
    g = find_grasps(HeightMap(np.stack([X, Y, H], -1), H, H > 0.006, np.zeros(2), 0.12))[0]
    assert g.low + Jaws().hang(g.width) >= r


def test_a_cup_is_held_from_outside_when_it_fits():
    a = np.arange(-0.2, 0.2, STEP)
    X, Y = np.meshgrid(a, a, indexing="ij")
    d = np.hypot(X, Y)
    H = np.where(d < 0.028, np.where(d > 0.022, 0.06, 0.008), 0.0)
    g = find_grasps(HeightMap(np.stack([X, Y, H], -1), H, H > 0.006, np.zeros(2), 0.12))[0]
    assert g.width > 0.05


def test_colour_outlines_repair_a_real_depth_picture():
    """Table noise goes, a hole on a shiny thing takes its own height, a thin thing hidden in the noise is there again."""
    from smartarm.skills.depth_grasp import clean_with_outlines
    K, pos = np.array([[600.0, 0, 100], [0, 600.0, 75], [0, 0, 1]]), np.array([0, 0, 0.6])
    rng = np.random.default_rng(0)
    h = rng.uniform(-0.004, 0.004, (150, 200))
    block, pen = np.zeros(h.shape, bool), np.zeros(h.shape, bool)
    block[30:60, 40:80], pen[100:106, 40:150] = True, True
    h[block] = 0.05
    h[40:50, 50:70] = np.nan                                   # a hole in the block
    h[10:15, 150:160] = 0.03                                   # something the colour picture missed
    P, c = clean_with_outlines(np.zeros((*h.shape, 3)), h, [block, pen], K, pos, np.eye(3))
    assert np.allclose(c[block], 0.05) and (c[pen] >= 0.005).all()
    assert np.allclose(c[12, 155], 0.03) and c[120:, 160:].max() == 0
    assert np.allclose(P[..., 2], c) and abs(P[75, 100, 0]) < 1e-9


def test_a_smeared_edge_does_not_make_a_thing_wider():
    from scipy import ndimage

    from smartarm.skills.depth_grasp import clean_with_outlines
    K, pos = np.array([[600.0, 0, 100], [0, 600.0, 75], [0, 0, 1]]), np.array([0, 0, 0.6])
    m = np.zeros((150, 200), bool)
    m[45:105, 60:130] = True
    h = ndimage.gaussian_filter(np.where(m, 0.03, 0.0), 2.5)
    _, c = clean_with_outlines(np.zeros((*h.shape, 3)), h, [m], K, pos, np.eye(3))
    assert c[m].min() > 0.022 and c[~m].max() == 0


def test_across_the_sides_not_on_a_corner():
    """A square turned by 45 degrees must be held across its faces (at 45 or 135 degrees), not by two corners or at one tip."""
    a = np.arange(-0.2, 0.2, STEP)
    X, Y = np.meshgrid(a, a, indexing="ij")
    T = np.abs(X) + np.abs(Y) < 0.045                          # faces 64 mm apart, corner to corner 90 mm
    g = find_grasps(HeightMap(np.stack([X, Y, 0.03 * T], -1), 0.03 * T, T, np.zeros(2), 0.14))[0]
    assert abs(abs(math.degrees(g.az) - 90) - 45) < 16 and math.hypot(g.x, g.y) < 0.02


def test_a_shiny_bowl_is_held_by_its_rim():
    """No usable depth inside, but the outline and the name say what it is: one finger inside, one outside."""
    from smartarm.skills.depth_grasp import clean_with_outlines
    K, pos = np.array([[600.0, 0, 160], [0, 600.0, 120], [0, 0, 1]]), np.array([0, 0, 0.6])
    v, u = np.mgrid[0:240, 0:320]
    m = np.hypot(u - 160, v - 120) < 85
    h = np.where(m, np.nan, 0.0)
    ring = m & (np.hypot(u - 160, v - 120) > 75)
    h[ring] = 0.06
    P, c = clean_with_outlines(np.zeros((*h.shape, 3)), h, [m], K, pos, np.eye(3), containers=[0])
    xy = P[m][:, :2]
    g = find_grasps(HeightMap(P, c, m, xy.mean(0), 0.16))[0]
    r = float(np.hypot(*(np.array([g.x, g.y]) - xy.mean(0))))
    rim = float(np.hypot(*(xy - xy.mean(0)).T).max())
    assert abs(r - rim) < 0.012 and g.width < 0.02


def test_the_fingers_open_less_beside_a_close_neighbour():
    boxes = (-0.012, 0.012, -0.03, 0.03, 0.03), (0.030, 0.08, -0.08, 0.08, 0.03), (-0.08, -0.030, -0.08, 0.08, 0.03)
    near = [g for g in find_grasps(scene(*boxes)) if abs(math.sin(g.az)) < 0.3]
    assert near and near[0].spare < 0.01
    assert find_grasps(scene(boxes[0]))[0].spare > 0.01


def test_a_second_try_looks_at_the_table_again_and_a_neighbour_in_the_fingers_is_not_the_object(monkeypatch):
    """Dec 28: after a missed grasp the next try used the old position, took the candle that had rolled there and called it the matchbox."""
    from types import SimpleNamespace as NS
    now = {"matchbox": 0.0}
    sk = NS(home=np.zeros(8), n_ik=6, arm=NS(move_to_joints=lambda q: None, wait=lambda s: None), _full=lambda *a: None, _plan_locate=None, held=None, hover=0.07,
            _carry_speed=lambda s: __import__("contextlib").nullcontext(), recover=lambda a: None)
    where = lambda: sk._plan_locate("matchbox") if sk._plan_locate else now["matchbox"]  # noqa: E731
    asked = []

    def locate(_n):
        asked.append(where())
        return np.ones((2, 2), bool), None, NS()

    def pick(args):
        now["matchbox"] += 0.05                              # it slips away; the fingers close on something else
    sk._pick_as_box = pick
    cp = CheckedPick(sk, locate, tries=2, on_table=lambda n: True)
    monkeypatch.setattr(cp, "_gap", lambda: 30.0)
    monkeypatch.setattr(cp, "_heights", lambda f, d: np.zeros((2, 2)))
    monkeypatch.setattr(cp, "still_there", lambda *a: 0.0)
    cp.finder = NS(best=lambda *a, **k: "grasp", chosen=NS(width=0.03, score=1.0), grasps=[1])
    r = cp.pick("matchbox", lambda: (None, None))
    assert asked == [0.0, 0.05] and not r["said"]
