"""Picking an object out of the bowl or the bin: the gripper's pads need room, and a container floor is not an obstacle."""
import pytest

from smartarm.config import load_config, with_preset
from smartarm.hardware.sim_arm import SimArm
from smartarm.skills import ClassicalSkills


def test_the_roomy_preset_changes_only_the_containers():
    base = load_config()
    roomy = with_preset(base, "roomy")
    assert roomy["sim"]["containers"]["bowl"]["floor_radius"] > base["sim"]["containers"]["bowl"]["floor_radius"]
    assert roomy["sim"]["objects"] == base["sim"]["objects"] and base["sim"]["containers"]["bowl"]["floor_radius"] == 0.05
    assert with_preset(base, None) is base
    with pytest.raises(ValueError):
        with_preset(base, "huge")


@pytest.fixture(scope="module")
def roomy():
    arm = SimArm(cfg=with_preset(load_config(), "roomy"))
    return arm, ClassicalSkills(arm)


def test_floor_under_is_zero_on_the_table_and_the_floor_height_inside_a_container(roomy):
    arm, sk = roomy
    bowl = arm.world.containers["bowl"]
    assert sk._floor_under(bowl["center"]) == pytest.approx(bowl["floor_z"])
    assert sk._floor_under([0.25, 0.0]) == 0.0


@pytest.mark.parametrize("obj,cont", [("apple", "bowl"), ("banana", "bowl"), ("blue_block", "bin")])
def test_a_lone_object_can_be_picked_out_of_a_roomy_container(roomy, obj, cont):
    arm, sk = roomy
    w = arm.world
    w.reset(9600, [obj])
    w.step(0.5)
    sk.recover({})
    c = w.containers[cont]
    w.put_object(obj, c["center"][0] + 0.01, c["center"][1], z=c["floor_z"] + 0.03)
    w.step(1.0)
    r = sk.pick({"object": obj})
    assert r.status.value == "success", r.visual_diff
