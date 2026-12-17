import math

import numpy as np
import pytest

from smartarm.perception import PerceptionLocator, SimSegmentationDetector
from smartarm.perception.geometry import angle_diff, axis_yaw, backproject, fit_sphere, min_area_rect
from smartarm.skills import GroundTruthLocator


def test_fit_sphere_from_a_cap():
    rng = np.random.default_rng(0)
    c0, r0 = np.array([0.2, -0.1, 0.03]), 0.025
    v = rng.normal(size=(400, 3))
    v[:, 2] = np.abs(v[:, 2])                       # only the upper cap is visible from above
    pts = c0 + r0 * v / np.linalg.norm(v, axis=1, keepdims=True)
    c, r = fit_sphere(pts)
    assert np.allclose(c, c0, atol=1e-6) and abs(r - r0) < 1e-6


def test_min_area_rect_recovers_a_rotated_square():
    t = math.radians(30)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    g = np.array([[x, y] for x in np.linspace(-0.015, 0.015, 13) for y in np.linspace(-0.015, 0.015, 13)])
    ctr, yaw, half = min_area_rect(g @ R.T + [0.2, 0.05])
    assert np.allclose(ctr, [0.2, 0.05], atol=1e-3) and np.allclose(half, 0.015, atol=1e-3)
    assert abs(angle_diff(yaw, t, math.pi / 2)) < math.radians(1.5)


def test_axis_yaw_is_the_long_direction():
    rng = np.random.default_rng(1)
    t = math.radians(-70)
    pts = np.c_[rng.uniform(-0.04, 0.04, 300), rng.uniform(-0.01, 0.01, 300)] @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    assert abs(angle_diff(axis_yaw(pts), t, math.pi)) < math.radians(2)


def test_backproject_matches_ground_truth_position(world):
    world.reset(100)
    f = world.render("overhead", depth=True)
    cp, R = world.camera_pose("overhead")
    mask = world.render_masks("overhead")["apple"]
    pts = backproject(f.depth, f.intrinsics, cp, R, mask)
    truth = world.object_poses()["apple"].position
    assert np.linalg.norm(pts[:, :2].mean(axis=0) - truth[:2]) < 0.005      # visible cap is centred over the object
    assert truth[2] < pts[:, 2].max() < truth[2] + 0.03


@pytest.mark.parametrize("seed", [100, 101, 102])
def test_poses_match_ground_truth_within_a_few_mm(world, seed):
    world.reset(seed)
    gt, pl = GroundTruthLocator(world), PerceptionLocator(world)
    for n in world.object_cfg:
        g, p = gt(n), pl(n)
        assert p is not None, n
        assert np.linalg.norm(p.position - g.position) < 0.004, n
        tol = 0.004 if world.object_cfg[n].get("visual") else 0.002   # a scanned fruit is not a perfect sphere
        assert abs(p.half_width - g.half_width) < tol, n
        if g.kind != "sphere":
            period = math.pi if g.kind == "capsule" else math.pi / 2
            assert abs(angle_diff(p.yaw, g.yaw, period)) < math.radians(5 if g.kind == "capsule" else 3), n


def test_still_accurate_with_depth_noise_and_loose_masks(world):
    from scipy import ndimage

    class Loose:
        def __init__(self, inner): self.inner = inner
        def detect(self, frame, names):
            return {n: ndimage.binary_dilation(m, iterations=2) for n, m in self.inner.detect(frame, names).items()}

    for seed in (103, 105, 107):
        _check_noisy(world, seed, Loose)


def _check_noisy(world, seed, Loose):
    from scipy import ndimage
    world.reset(seed)
    gt = GroundTruthLocator(world)
    pl = PerceptionLocator(world, Loose(SimSegmentationDetector(world)), depth_noise=0.002)
    for n in world.object_cfg:
        g, p = gt(n), pl(n)
        assert np.linalg.norm(p.position[:2] - g.position[:2]) < 0.015, n     # the 1.5 cm target of 1.7
        assert abs(p.half_width - g.half_width) < 0.004, n                    # the jaws are opened to this
        if g.kind != "sphere":                                                # and aligned to this
            period = math.pi if g.kind == "capsule" else math.pi / 2
            assert abs(angle_diff(p.yaw, g.yaw, period)) < math.radians(6), n


def test_unseen_object_is_not_found(world):
    world.reset(104)
    class Nothing:
        def detect(self, frame, names): return {n: None for n in names}
    assert PerceptionLocator(world, Nothing())("apple") is None


def test_skills_pick_from_perception_and_fail_cleanly_when_nothing_is_seen(world):
    from smartarm.core.results import FailureCode
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.skills import ClassicalSkills
    arm = SimArm(world=world)
    world.reset(100)
    sk = ClassicalSkills(arm, plan_locate=PerceptionLocator(world))
    sk.recover({})
    assert sk.pick({"object": "blue_block"}).succeeded

    class Nothing:
        def detect(self, frame, names): return {n: None for n in names}
    world.reset(100)
    sk2 = ClassicalSkills(arm, plan_locate=PerceptionLocator(world, Nothing()))
    r = sk2.pick({"object": "apple"})
    assert not r.succeeded and r.failure_code == FailureCode.NOT_DETECTED


def test_rendered_colours_stay_close_to_object_colours(world):
    """The overhead image must show each object roughly in its own colour (an open-vocabulary detector is asked for
    'a green block'). Overexposed lighting once rendered green as mint: channel errors up to 0.36; spheres render darker at the rim (apple about 0.16 under)."""
    w = world
    w.reset(103)
    rgb = w.render("overhead").rgb.astype(float) / 255
    for name, mask in w.render_masks("overhead").items():
        if w.object_cfg[name].get("visual"):    # textured mesh: its colour is the scan's, not the config rgba
            continue
        want = np.array(w.object_cfg[name]["rgba"][:3])
        got = rgb[mask].mean(0)
        assert np.abs(got - want).max() < 0.2, (name, got.round(2), want)
