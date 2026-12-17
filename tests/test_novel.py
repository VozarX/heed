"""Novel-object suite: every object settles where its config says, layouts are reproducible, distractors are not 'tidied'."""
import numpy as np
import pytest

from smartarm.sim import SimWorld
from smartarm.sim.novel import by_tier, novel_config, pick_layout, reset_novel


@pytest.fixture(scope="module")
def world():
    w = SimWorld(novel_config())
    yield w
    w.close()


def test_every_novel_object_rests_at_its_stated_height(world):
    cfg = world.cfg
    novel = [o["name"] for o in cfg["sim"]["objects"] if o["tier"] != "A"]
    for i, n in enumerate(novel):                     # one at a time, well apart, so nothing touches
        world.reset(1, names=[])
        world.put_object(n, 0.20, 0.0, None, 0.7)
        world.step(1.0)
        z = world.object_poses()[n].position[2]
        assert abs(z - world.object_cfg[n]["_rest_z"]) < 0.0025, f"{n} rests at {z:.4f}, config says {world.object_cfg[n]['_rest_z']}"


def test_tiers_are_all_there(world):
    t = by_tier(world.cfg)
    assert len(t["A"]) == 6 and t["B"] and t["C"] and t["D"] and t["E"]
    assert set(t["E"]) == {"phone", "keys", "wallet", "glasses", "earbuds_case"}


def test_layouts_are_reproducible_and_composed(world):
    cfg = world.cfg
    a, b = pick_layout(cfg, 7), pick_layout(cfg, 7)
    assert a == b and len(a) == 4 and len(set(a)) == 4
    t = by_tier(cfg)
    assert sum(n in t["A"] for n in a) == 1 and sum(n in t["B"] + t["C"] for n in a) == 2 and sum(n in t["D"] + t["E"] for n in a) == 1
    assert any(n in t["D"] for n in pick_layout(cfg, 8)) and any(n in t["E"] for n in pick_layout(cfg, 9))
    p1 = {n: tuple(np.round(v.position, 3)) for n, v in world.reset(7, names=a).items() if n in a}
    p2 = {n: tuple(np.round(v.position, 3)) for n, v in world.reset(7, names=a).items() if n in a}
    assert p1 == p2


def test_every_layout_fits_on_the_table(world):
    for seed in range(200, 240):
        names = reset_novel(world, seed)              # raises if no layout fits
        poses = world.object_poses()
        for n in names:
            assert poses[n].position[2] > -0.01, f"seed {seed}: {n} fell off the table"


def test_distractors_count_as_tidy_only_while_outside_the_containers(world):
    world.reset(3, names=["apple", "phone"])
    st = world.tidy_state()
    assert st["phone"] is True and st["apple"] is False
    c = world.containers["bin"]["center"]
    world.put_object("phone", float(c[0]), float(c[1]), 0.02, 0.0)
    world.step(0.5)
    assert world.tidy_state()["phone"] is False
