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
