"""1.8: the camera-only judge of `inside(X, container)` and the perception-only skills."""
import pytest

from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator, LabelSet
from smartarm.perception.worldmodel import PerceptionState, SimOracleNamer, WorldModel
from smartarm.core.goal import Relation
from smartarm.skills import ClassicalSkills


@pytest.fixture(scope="module")
def rig():
    with SimArm() as arm:
        w = arm.world
        w.reset(404)
        namer = SimOracleNamer(w, LabelSet.from_config(w.cfg))
        sk = ClassicalSkills(arm, perception_only=True,
                             plan_locate=GenericLocator(w, namer=namer, by_label=True, use_reference=False),
                             scanner=GenericLocator(w, use_reference=False))
        model = WorldModel(w, GenericLocator(w, namer=namer, by_label=True, use_reference=False), look=lambda: sk.recover({}))
        sk.world_model = model
        yield w, sk, model


def test_nothing_is_inside_at_the_start_and_objects_are_on_the_table(rig):
    w, sk, model = rig
    w.reset(404); model.placed.clear(); model._snap = None
    st = PerceptionState(model)
    assert not st.holds(Relation("inside", "apple", "bowl"))[0]
    assert not st.holds(Relation("inside", "blue_block", "bin"))[0]


def test_a_placed_object_is_confirmed_by_the_camera_and_skills_read_no_ground_truth(rig):
    w, sk, model = rig
    w.reset(404); model.placed.clear(); model._snap = None; sk.truth_reads = 0
    model.snapshot()
    r = sk.pick({"object": "blue_block"})
    assert r.succeeded, r.visual_diff
    p = sk.place({"container": "bin"})
    assert p.succeeded, p.visual_diff
    assert PerceptionState(model).holds(Relation("inside", "blue_block", "bin"))[0]
    assert not PerceptionState(model).holds(Relation("inside", "blue_block", "bowl"))[0]
    assert sk.truth_reads == 0
