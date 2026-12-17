"""1.7.1 geometry-first discovery: objects are found from the depth image alone, fixtures and the arm never are."""
import numpy as np
import pytest

from smartarm.config import load_config
from smartarm.perception import TableDiscovery
from smartarm.perception.discovery import fit_plane, world_points
from smartarm.sim.world import SimWorld


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def noisy(frame, mm, seed=0):
    d = frame.depth + np.random.default_rng(seed).normal(0, mm / 1000, frame.depth.shape).astype(np.float32)
    return type(frame)(frame.rgb, d, frame.intrinsics, frame.timestamp)


def test_plane_is_fitted_from_depth_not_read_from_the_config(world):
    world.reset(100)
    disc = TableDiscovery.from_world(world)
    disc(world.render("overhead", depth=True))
    n, d = disc.plane
    assert n[2] > 0.9999 and abs(-d / n[2]) < 0.001      # table top is z = 0; the number never went into the code


def test_fit_plane_ignores_things_standing_on_it():
    rng = np.random.default_rng(0)
    table = np.c_[rng.uniform(-1, 1, (5000, 2)), rng.normal(0.3, 0.0005, 5000)]
    blob = np.c_[rng.uniform(-0.1, 0.1, (800, 2)), rng.uniform(0.32, 0.4, 800)]
    n, d = fit_plane(np.r_[table, blob])
    assert abs(-d / n[2] - 0.3) < 0.001 and n[2] > 0.9999


def test_empty_table_and_fixtures_alone_give_no_candidates(world):
    """Bin, bowl and the arm are in the picture; with every object lifted off there is nothing to find."""
    world.reset(100)
    disc = TableDiscovery.from_world(world)
    assert disc(world.render_without_objects("overhead", depth=True)) == []


@pytest.mark.parametrize("seed", [100, 101, 102, 103, 104])
def test_every_object_becomes_one_candidate_and_nothing_else(world, seed):
    world.reset(seed)
    disc = TableDiscovery.from_world(world)
    cands = disc(world.render("overhead", depth=True))
    truth = world.render_masks("overhead")
    assert len(cands) == len(truth)
    for n, tm in truth.items():
        assert max(iou(c.mask, tm) for c in cands) > 0.9, n


@pytest.mark.parametrize("seed", [105, 106])
def test_still_complete_with_depth_noise(world, seed):
    world.reset(seed)
    disc = TableDiscovery.from_world(world)
    cands = disc(noisy(world.render("overhead", depth=True), 2.0, seed))
    truth = world.render_masks("overhead")
    assert len(cands) == len(truth)
    for n, tm in truth.items():
        assert max(iou(c.mask, tm) for c in cands) > 0.85, n


def test_candidate_geometry_is_measured_not_looked_up(world):
    """No names or kinds are used: footprint length/width and yaw come from the points. The banana is the long one."""
    world.reset(100)
    disc = TableDiscovery.from_world(world)
    cands = disc(world.render("overhead", depth=True))
    longest = max(cands, key=lambda c: c.length / max(c.width, 1e-6))
    banana = world.render_masks("overhead")["banana"]
    assert iou(longest.mask, banana) > 0.9 and longest.length > 0.085
    assert all(c.sources == {"depth"} for c in cands)


def test_object_inside_a_container_is_left_alone(world):
    world.reset(100)
    c = world.containers["bin"]
    world.put_object("blue_block", float(c["center"][0]), float(c["center"][1]), z=c["floor_z"] + 0.015)
    disc = TableDiscovery.from_world(world)
    frame = world.render("overhead", depth=True)
    cands = disc(frame)
    inside = world.render_masks("overhead")["blue_block"]
    assert len(cands) == len(world.object_cfg) - 1
    assert not any(iou(x.mask, inside) > 0.1 for x in cands)


def test_flat_card_is_caught_by_the_colour_cue_not_the_height_cue():
    """A 2 mm card never reaches the 6 mm height threshold; the empty-table difference finds it (tier C in the plan)."""
    cfg = load_config()
    cfg["sim"]["objects"].append(dict(name="card", kind="box", size=[0.02, 0.014, 0.001], mass=0.002,
                                      rgba=[0.97, 0.97, 0.97, 1], goal="bin"))
    w = None
    for seed in range(100, 140):           # seven objects fit the spawn fan only for some seeds (the constructor resets once)
        try:
            w = SimWorld(cfg, seed=seed)
            break
        except RuntimeError:
            continue
    assert w is not None
    try:
        disc = TableDiscovery.from_world(w)
        cands = disc(w.render("overhead", depth=True))
        card = w.render_masks("overhead")["card"]
        hit = [c for c in cands if iou(c.mask, card) > 0.5]
        assert len(hit) == 1 and hit[0].sources == {"rgb"}
        assert len(cands) == len(w.object_cfg)                  # five-plus-card objects found, still nothing on the fixtures
        off = TableDiscovery(disc.fixtures, disc.cam_pos, disc.cam_rot, reference_rgb=None)      # without the cue: missed
        assert not [c for c in off(w.render("overhead", depth=True)) if iou(c.mask, card) > 0.3]
    finally:
        w.close()


def test_world_points_match_backproject(world):
    from smartarm.perception.geometry import backproject
    world.reset(100)
    f = world.render("overhead", depth=True)
    pos, rot = world.camera_pose("overhead")
    grid = world_points(f, pos, rot)
    flat = backproject(f.depth, f.intrinsics, pos, rot)
    assert np.allclose(grid[np.isfinite(grid).all(-1)], flat, atol=1e-6)
