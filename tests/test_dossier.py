"""Row 2.13: the dossier. Fake table first (no simulation), then one real simulated pick and place with evidence."""
import numpy as np
import pytest

from smartarm.core import Dossier, Executive, FailureCode, GoalGraph, Relation, SkillResult, Status
from tests.test_core import FakeTable, goal, table


class Est:
    def __init__(self, x, y):
        self.position = np.array([x, y, 0.02])


def dossier_for(t, seen=("apple", "banana", "blue_block"), reach=None):
    locs = {n: Est(0.2, 0.0) for n in seen}
    return Dossier(t, locate=locs.get, holding=lambda: t.held, reach=reach)


def test_precondition_gripper_not_empty_blocks_a_pick_before_any_motion():
    t = table()
    t.held = "banana"
    r = dossier_for(t).check("pick", {"object": "apple"})
    assert r.failure_code is FailureCode.PRECONDITION and r.status is Status.ABORTED and "banana" in r.visual_diff
    assert t.calls == []                                          # nothing was called


def test_precondition_nothing_held_blocks_a_place():
    r = dossier_for(table()).check("place", {"container": "bowl"})
    assert r.failure_code is FailureCode.PRECONDITION


def test_precondition_target_missing_and_out_of_reach():
    t = table()
    assert dossier_for(t, seen=("banana",)).check("pick", {"object": "apple"}).failure_code is FailureCode.NOT_DETECTED
    far = dossier_for(t, reach=lambda est: False).check("pick", {"object": "apple"})
    assert far.failure_code is FailureCode.IK_UNREACHABLE and "out of the arm's reach" in far.visual_diff
    assert dossier_for(t, reach=lambda est: True).check("pick", {"object": "apple"}) is None


def test_executive_stops_on_precondition_without_calling_the_skill_and_reports_it():
    t = table()
    t.held = "banana"                                            # the gripper is full from the start
    ex = Executive(t.skills(), t, dossier=dossier_for(t), max_attempts=2)
    rep = ex.run(goal(("apple", "bowl")))
    assert not rep.success and t.calls == []                     # no pick, no place
    assert rep.results[0].failure_code is FailureCode.PRECONDITION


def test_dossier_tracks_the_plan_and_prints_for_the_planner():
    t = table()
    d = dossier_for(t)
    ex = Executive(t.skills(), t, dossier=d)
    g = goal(("apple", "bowl"), ("banana", "bin"))
    rep = ex.run(g)
    assert rep.success
    assert set(d.plan.values()) == {"done"} and d.held is None
    text = d.to_text()
    assert "inside(apple, bowl): done" in text and "Gripper: empty" in text


def test_a_failed_relation_is_marked_failed_in_the_dossier():
    t = FakeTable({"apple": "table", "banana": "table"}, script={"pick:apple": [FailureCode.IK_UNREACHABLE] * 3})
    d = dossier_for(t)
    Executive(t.skills(), t, dossier=d, max_attempts=3).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert d.plan["inside(apple, bowl)"] == "failed" and d.plan["inside(banana, bowl)"] == "done"


def test_result_evidence_roundtrips_and_shows_in_text():
    r = SkillResult.ok("place", {"container": "bin"}, evidence="blue_block centre 2.1 cm inside the bin rim")
    assert SkillResult.from_dict(r.to_dict()).evidence == r.evidence
    assert "evidence: blue_block centre 2.1 cm" in r.to_text()


def test_replanner_prompt_carries_the_dossier():
    from smartarm.llm.replanner import LLMReplanner

    seen = {}

    class P:
        def plan(self, text, scene, history=None):
            seen["text"] = text
            return type("Plan", (), dict(goal=None, say="", prompt_tokens=0, completion_tokens=0, cost_usd=0.0))()

    rp = LLMReplanner(P(), "tidy", lambda: None, dossier_fn=lambda: "Plan:\n- inside(apple, bowl): failed")
    rp(goal(("apple", "bowl")), [SkillResult.fail("pick", {"object": "apple"}, FailureCode.GRASP_MISSED)])
    assert "State record" in seen["text"] and "inside(apple, bowl): failed" in seen["text"]


@pytest.fixture(scope="module")
def sim():
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.skills import ClassicalSkills, GroundTruthState
    with SimArm() as arm:
        arm.world.reset(1000, names=["apple", "blue_block"])
        sk = ClassicalSkills(arm)
        gt = GroundTruthState(arm.world)
        d = Dossier(gt, locate=sk.locate, holding=sk.holding, reach=sk.can_reach)
        yield arm, sk, gt, d


def test_sim_run_has_evidence_and_the_preconditions_see_the_real_gripper(sim):
    arm, sk, gt, d = sim
    g = GoalGraph((Relation("inside", "apple", "bowl"),))
    rep = Executive(sk.as_dict(), gt, dossier=d).run(g)
    assert rep.success
    assert "inside the bowl rim" in rep.results[-1].evidence and d.plan["inside(apple, bowl)"] == "done"
    assert d.objects["apple"]["where"] == "in the bowl"
    # can_reach left the planner's state alone and says yes for a reachable object, no for a far one
    est = sk.locate("blue_block")
    assert sk.can_reach(est)
    far = type(est)(**{**est.__dict__, "position": np.array([2.0, 2.0, 0.02])})
    assert not sk.can_reach(far)
    # the gripper really is empty after the place; pretend it is not and the pick is refused before moving
    sk.held = est
    assert d.check("pick", {"object": "blue_block"}).failure_code is FailureCode.PRECONDITION
    sk.held = None


def test_objects_the_scene_does_not_have_never_crash_the_dossier():
    """The planner may ask for a pretend cup or drawer (S8 T6/T7); the dossier must say 'not found', and the run must end in NO_SKILL."""
    from smartarm.core import GoalGraph

    class Truth(FakeTable):
        def holds(self, rel):
            return False, 0.0
        def where(self, name):
            raise KeyError(name)

    def locate(name):
        raise KeyError(name)

    t = Truth({"apple": "table"})
    g = GoalGraph.from_dict({"version": 2, "goal": [{"rel": "poured_into", "obj": "cup", "to": "bowl"}]}, {"apple", "cup"}, {"bowl", "bin"})
    d = Dossier(t, locate=locate)
    rep = Executive(t.skills(), t, dossier=d).run(g)
    assert [r.failure_code for r in rep.results] == [FailureCode.NO_SKILL] and "cup: not found" in d.to_text()
