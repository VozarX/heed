import numpy as np

from smartarm.kinematics import ArmKinematics


def test_every_spawned_object_can_be_picked_from_above(world):
    """Config sanity: the spawn fan must stay inside the region where the arm grasps top-down."""
    kin = ArmKinematics(world.model)
    rng = np.random.default_rng(0)
    for seed in range(12):
        for name, p in world.reset(seed).items():
            sol = kin.solve_top_down(np.array([p.position[0], p.position[1], 0.02]), rng)
            assert sol is not None, f"{name} unreachable (seed {seed})"
            assert sol[1] < 10, f"{name} needs a {sol[1]:.0f} deg tilt to be picked (seed {seed})"


def test_container_hover_points_are_reachable_upright(world):
    kin = ArmKinematics(world.model)
    for name, c in world.containers.items():
        sol = kin.solve_top_down(np.array([*c["center"], 0.08]))
        assert sol is not None and sol[1] < 10, f"cannot hover upright over the {name}"


def test_unreachable_target_returns_none(world):
    assert ArmKinematics(world.model).solve_top_down(np.array([0.9, 0.0, 0.02])) is None


def test_track_follows_a_vertical_line_without_jumping(world):
    kin = ArmKinematics(world.model)
    x, y = 0.20, 0.05
    q, tilt = kin.solve_top_down(np.array([x, y, 0.09]))
    prev = q
    for z in np.linspace(0.09, 0.02, 15):
        sol = kin.track(np.array([x, y, z]), prev)
        assert sol is not None, f"lost the path at z={z:.3f}"
        assert np.abs(sol[0] - prev).max() < 0.15, "joint solution jumped between waypoints"
        prev = sol[0]
    assert sol[1] < 10


def test_track_gives_up_when_the_target_is_out_of_reach(world):
    kin = ArmKinematics(world.model)
    q, _ = kin.solve_top_down(np.array([0.2, 0.0, 0.08]))
    assert kin.track(np.array([0.9, 0.0, 0.02]), q) is None


def test_wrist_roll_turns_the_jaw_axis_to_the_requested_direction(world):
    import math

    kin = ArmKinematics(world.model)
    q, _ = kin.solve_top_down(np.array([0.2, 0.05, 0.03]))
    for az in (0.0, 0.7, 1.4, -1.0):
        roll, err = kin.roll_for_azimuth(q, [az])
        ax = kin.jaw_axis(q, roll)
        got = math.atan2(ax[1], ax[0])
        assert abs((got - az + math.pi / 2) % math.pi - math.pi / 2) < math.radians(5)
        assert err < 5


def test_ik_uses_the_stored_roll_and_is_not_disturbed_by_roll_searches(world):
    """Regression: roll_for_azimuth / jaw_axis used to leave the scratch roll at the last value they tried."""
    kin = ArmKinematics(world.model)
    target = np.array([0.2, 0.05, 0.05])
    kin.roll = 0.8
    q, _ = kin.solve_top_down(target)
    kin.roll_for_azimuth(q, [0.3])
    kin.jaw_axis(q, -2.0)
    tip, _ = kin.tip_and_axis(q)
    assert np.linalg.norm(tip - target) < 1e-3
    q2, _ = kin.solve_top_down(target)
    assert np.allclose(q, q2, atol=1e-6)
