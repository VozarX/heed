"""Row 2.12 / A1: the shape-diversity suite is consistent (classes, splits, goals) and every object settles on the table where its config says."""
import collections

import numpy as np
import pytest

from smartarm.hardware.sim_arm import SimArm
from smartarm.sim.shapes import CLASSES, classify, goal_of, objects_of, shape_config, shape_layout


@pytest.fixture(scope="module")
def cfg():
    return shape_config()


def test_every_object_has_the_class_its_dimensions_give(cfg):
    for o in cfg["sim"]["objects"]:
        if o.get("shape_class"):
            assert classify(o) == o["shape_class"], o["name"]


def test_every_class_has_train_and_held_out_objects_and_a_goal(cfg):
    for c in CLASSES:
        assert objects_of(cfg, c, "train"), c
        assert objects_of(cfg, c, "held"), c
    for n in objects_of(cfg):
        assert goal_of(cfg, n) in ("bowl", "bin"), n


def test_layouts_are_deterministic_balanced_and_put_other_classes_around_the_target(cfg):
    assert shape_layout(cfg, 7) == shape_layout(cfg, 7)
    n_train = len(objects_of(cfg, split="train"))
    hits = collections.Counter(shape_layout(cfg, s)[0] for s in range(2 * n_train))
    assert set(hits.values()) == {2}                      # every training object is a target equally often
    cls = {o["name"]: o["shape_class"] for o in cfg["sim"]["objects"] if o.get("shape_class")}
    for s in range(60):
        target, names = shape_layout(cfg, s)
        assert names[0] == target and len(set(names)) == 3
        assert all(cls[n] != cls[target] for n in names[1:])
    assert {shape_layout(cfg, s, split="held")[0] for s in range(40)} == set(objects_of(cfg, split="held"))


def test_every_object_rests_on_the_table_at_its_config_height(cfg):
    """Each object alone on the table settles at (or near) the rest height it was configured with and stays up."""
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        for n in objects_of(cfg):
            w.reset(5, [n])
            w.step(0.5)
            z = w.object_poses()[n].position[2]
            assert abs(z - w.object_cfg[n]["_rest_z"]) < 0.004, (n, z, w.object_cfg[n]["_rest_z"])


def test_ur5e_table_pinch_picks_and_places_thin_objects():
    """A2: pencil and card (thinner than 15 mm) are pinched low, carried slowly and end in the bin."""
    from smartarm.config import load_config
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.sim.shapes import ShapeTruth, goal_of, shape_config
    from smartarm.skills import ClassicalSkills
    cfg = shape_config(load_config(arm="ur5e"))
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        sk = ClassicalSkills(arm, locate=ShapeTruth(w))
        for name in ("pencil", "card"):
            w.reset(300, [name])
            arm.stop()
            sk.recover({})
            assert sk.pick({"object": name}).succeeded, name
            assert sk.place({"container": goal_of(cfg, name)}).succeeded, name
            assert w.is_in_container(name, goal_of(cfg, name))


def test_wrist_look_corrects_an_overhead_error():
    """A3: with the estimate 1.5 cm off and the heading 25 degrees off, the wrist look puts it back within 3 mm (depth for the marble, colour for the card)."""
    from smartarm.config import load_config
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.sim.shapes import PerturbedTruth, ShapeTruth, shape_config
    from smartarm.skills import ClassicalSkills
    cfg = shape_config(load_config(arm="ur5e"))
    cfg["arm"]["grasp"]["wrist_look"] = {"enabled": True}
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        pert = PerturbedTruth(w, 1.5, 25)
        sk = ClassicalSkills(arm, locate=ShapeTruth(w), plan_locate=pert)
        for name, seed in (("marble", 204), ("card", 224)):
            w.reset(seed, [name])
            pert.reseed(seed)
            arm.stop()
            sk.recover({})
            est, true = pert(name), ShapeTruth(w)(name)
            plan = sk._plan_grasp(est, est.position[2] + sk.hover)
            new, note = sk.wrist_look(est, plan[1], arm.gripper_closed + 0.4 * (arm.gripper_open - arm.gripper_closed))
            assert new is not None, note
            assert np.linalg.norm(new.position[:2] - true.position[:2]) < 0.003, (name, note)
