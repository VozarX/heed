"""1.7.3 shape-free estimates and generic grasps: a target from depth alone, no kind and no config size."""
import math

import numpy as np
import pytest

from smartarm.core import FailureCode
from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator
from smartarm.skills import ClassicalSkills
from smartarm.skills.ground_truth import GroundTruthLocator, ObjectEstimate


@pytest.fixture(scope="module")
def arm_skills():
    with SimArm() as arm:
        yield ClassicalSkills(arm)


@pytest.mark.parametrize("seed", [100, 101, 102])
def test_estimate_matches_truth_for_every_object(world, seed):
    world.reset(seed)
    gen, truth = GenericLocator(world), GroundTruthLocator(world)
    for name in world.object_cfg:
        e, t = gen(name), truth(name)
        assert e is not None and e.kind == "generic"
        assert np.linalg.norm(e.position[:2] - t.position[:2]) < 0.008, name
        assert abs(e.position[2] - t.position[2]) < 0.003, name
        assert abs(e.half_width - t.half_width) < 0.003, name


def test_banana_estimate_is_elongated_and_aligned(world):
    world.reset(101)
    e, t = GenericLocator(world)("banana"), GroundTruthLocator(world)("banana")
    assert e.half_length > 2.5 * e.half_width
    d = abs((e.yaw - t.yaw + math.pi / 2) % math.pi - math.pi / 2)
    assert math.degrees(d) < 5


def test_estimate_does_not_read_kind_or_size_from_the_config(world):
    world.reset(100)
    before = GenericLocator(world)("apple")
    saved = {n: (o["kind"], o["size"]) for n, o in world.object_cfg.items()}
    try:
        for o in world.object_cfg.values():      # lie about the config: perception must not notice
            o["kind"], o["size"] = "box", [0.5, 0.5, 0.5]
        after = GenericLocator(world)("apple")
    finally:
        for n, (k, z) in saved.items():
            world.object_cfg[n]["kind"], world.object_cfg[n]["size"] = k, z
    assert np.allclose(before.position, after.position) and before.half_width == after.half_width


def test_elongated_objects_close_across_the_minor_axis_only(arm_skills):
    sk = arm_skills
    est = ObjectEstimate("x", np.array([0.25, 0.0, 0.01]), 0.3, "generic", 0.01, 0.01, 0.01, 0.05)
    dirs = sk._candidate_directions(est)
    assert len(dirs) == 2 and all(abs(math.cos(a - est.yaw)) < 1e-9 for a in dirs)


def test_round_footprints_try_every_45_degrees(arm_skills):
    est = ObjectEstimate("x", np.array([0.25, 0.0, 0.02]), 0.0, "generic", 0.02, 0.02, 0.02, 0.022)
    assert len(arm_skills._candidate_directions(est)) == 8


def test_too_wide_objects_are_refused_before_moving(arm_skills):
    sk = arm_skills
    sk._plan_locate = lambda name: ObjectEstimate(name, np.array([0.25, 0.0, 0.04]), 0.0, "generic", 0.04, 0.04, 0.09, 0.09)
    r = sk.pick({"object": "apple"})
    assert not r.succeeded and r.failure_code == FailureCode.TOO_WIDE


def test_generic_pick_holds_the_banana_and_a_block(arm_skills):
    sk = arm_skills
    sk._plan_locate = GenericLocator(sk.world)
    for name in ("banana", "blue_block"):
        sk.world.reset(100)
        sk.recover({})
        assert sk.pick({"object": name}).succeeded, name


def test_square_footprint_gets_face_axes_not_a_pca_guess(world):
    world.reset(100)
    e, t = GenericLocator(world)("green_block"), GroundTruthLocator(world)("green_block")
    assert e.fill > 0.9 and abs(e.half_width - t.half_width) < 0.0025
    d = abs((e.yaw - t.yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)     # square: faces repeat every 90 degrees
    assert math.degrees(d) < 4


def test_round_and_curved_footprints_are_not_boxy(world):
    world.reset(100)
    gen = GenericLocator(world)
    assert gen("apple").fill < 0.88 and gen("banana").fill < 0.88


def test_flat_sided_square_tries_both_face_pairs(arm_skills):
    est = ObjectEstimate("x", np.array([0.25, 0.0, 0.015]), 0.4, "generic", 0.015, 0.015, 0.015, 0.016, 0.97)
    dirs = arm_skills._candidate_directions(est)
    assert len(dirs) == 4 and all(abs(math.sin(2 * (a - est.yaw))) < 1e-9 for a in dirs)
