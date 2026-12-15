import math

import numpy as np
import pytest

from smartarm.geometry import deproject, project
from smartarm.sim.world import SimWorld


def test_expected_objects(world):
    assert set(world.object_poses()) == {"apple", "orange", "banana", "blue_block", "green_block", "purple_block"}
    assert set(world.containers) == {"bowl", "bin"}


def test_layout_is_reproducible_and_seed_dependent(world):
    a = {k: v.position.copy() for k, v in world.reset(7).items()}
    b = {k: v.position.copy() for k, v in world.reset(7).items()}
    c = {k: v.position.copy() for k, v in world.reset(8).items()}
    assert all(np.allclose(a[k], b[k], atol=1e-3) for k in a)
    assert any(np.linalg.norm(a[k] - c[k]) > 0.02 for k in a)


def test_many_layouts_are_valid(world):
    sp = world.cfg["sim"]["spawn"]
    ox, oy = sp["origin"]
    for seed in range(40):
        poses = world.reset(seed)
        for name, p in poses.items():
            r = math.hypot(p.position[0] - ox, p.position[1] - oy)
            assert p.position[2] < 0.05, f"{name} fell off or floats (seed {seed})"
            assert sp["radius"][0] - 0.01 < r < sp["radius"][1] + 0.01, f"{name} left the spawn fan (seed {seed})"
        assert not any(world.tidy_state().values())


def test_containment_check(world):
    world.reset(0)
    adr = world.model.joint("apple_free").qposadr[0]
    cx, cy = world.containers["bowl"]["center"]
    world.data.qpos[adr : adr + 3] = [cx, cy, 0.03]
    world.step(0.5)
    assert world.is_in_container("apple", "bowl")
    assert not world.is_in_container("apple", "bin")
    assert world.tidy_state()["apple"] is True


def test_camera_calibration_is_consistent(world, can_render):
    """Pixel + depth from the overhead camera must land back on the true object position."""
    world.reset(0)
    f = world.render("overhead", depth=True)
    cam_pos, cam_mat = world.camera_pose("overhead")
    for name in ("apple", "blue_block"):
        truth = world.object_poses()[name].position
        u, v, _ = project(truth, f.intrinsics, cam_pos, cam_mat)
        u, v = int(round(u)), int(round(v))
        assert 0 <= v < 480 and 0 <= u < 640
        found = deproject(u, v, float(f.depth[v, u]), f.intrinsics, cam_pos, cam_mat)
        assert np.linalg.norm(found[:2] - truth[:2]) < 0.015, f"{name}: xy off by more than 1.5 cm"
        assert 0.0 < found[2] < 0.06  # the visible top surface, a few cm above the table
