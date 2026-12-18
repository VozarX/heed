"""Row 2.5: the Executive asks the LLM again when it is stuck. A fake table and a scripted model; no simulator."""
import json

from smartarm.core import Executive, FailureCode, GoalGraph, Relation, SkillResult, Status
from smartarm.llm import StubClient
from smartarm.llm.planner import Planner
from smartarm.llm.replanner import LLMReplanner, failure_text
from smartarm.llm.scene import SceneDescription, Thing

OBJECTS = ("apple", "banana", "blue_block")


class Table:
    """in_place[obj] = container once placed. `stuck` objects always fail to be picked (out of reach)."""

    def __init__(self, stuck=()):
        self.placed, self.stuck, self.held = {}, set(stuck), None

    def holds(self, rel):
        return (self.placed.get(rel.obj) == rel.to, 1.0)

    def skills(self):
        def pick(a):
            if a["object"] in self.stuck:
                return SkillResult.fail("pick", a, FailureCode.IK_UNREACHABLE, visual_diff=f"{a['object']} is too far from the arm",
                                        retry_suggestion="move it closer or leave it")
            self.held = a["object"]
            return SkillResult.ok("pick", a)

        def place(a):
            self.placed[self.held] = a["container"]
            return SkillResult.ok("place", a)

        return {"pick": pick, "place": place}


def scene():
    return SceneDescription([Thing(n, (0.2, 0.0)) for n in OBJECTS], {"bowl": (0.2, 0.1), "bin": (0.2, -0.1)}, ("left_half",))


def inside(*pairs):
    return GoalGraph(tuple(Relation("inside", o, c) for o, c in pairs))


def reply(goal, say):
    return json.dumps({"say": say, **goal})


def test_failed_step_is_replanned_without_the_unreachable_object():
    table = Table(stuck={"banana"})
    first = inside(("apple", "bowl"), ("banana", "bowl"))
    new = {"version": 2, "goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]}
    client = StubClient(reply(new, "The banana is out of reach, so I will leave it."))
    rp = LLMReplanner(Planner(client), "put the fruit in the bowl", scene)
    report = Executive(table.skills(), table, replanner=rp, max_replans=2).run(first)
    assert report.replans == 1 and report.success and len(report.goal.relations) == 1
    assert rp.said == ["The banana is out of reach, so I will leave it."] and rp.calls == 1
    # what the model was shown: the request, the goal that was tried, then the failure as text, with the hint
    msgs = client.calls[0]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "put the fruit in the bowl"
    assert json.loads(msgs[2]["content"])["goal"][1]["obj"] == "banana"
    assert "pick(banana): failed IK_UNREACHABLE" in msgs[3]["content"] and "too far from the arm" in msgs[3]["content"]
    assert "hint: move it closer or leave it" in msgs[3]["content"]
    assert "Objects on the table" in msgs[0]["content"]          # a fresh scene is in the system prompt


def test_empty_goal_means_stop_and_the_reason_is_kept():
    table = Table(stuck={"banana"})
    rp = LLMReplanner(Planner(StubClient(reply({"goal": []}, "I cannot reach the banana."))), "banana in the bowl", scene)
    report = Executive(table.skills(), table, replanner=rp).run(inside(("banana", "bowl")))
    assert not report.success and report.replans == 1 and rp.said == ["I cannot reach the banana."]


def test_no_skill_failures_are_never_sent_to_the_model():
    client = StubClient(reply({"goal": []}, "x"))
    rp = LLMReplanner(Planner(client), "pour the cup", scene)
    r = SkillResult.fail("plan", {"relation": "poured_into(cup,bowl)"}, FailureCode.NO_SKILL, Status.ABORTED, visual_diff="no skill ['pour'] yet")
    assert rp(inside(("apple", "bowl")), [r]) is None and client.calls == [] and rp.calls == 0


def test_replans_are_limited_by_the_executive():
    table = Table(stuck={"banana"})
    # the model keeps asking for the banana: two replans, then the Executive stops
    again = {"goal": [{"rel": "inside", "obj": "banana", "to": "bin"}]}
    client = StubClient(reply(again, "Trying the bin."))
    rp = LLMReplanner(Planner(client), "banana away", scene)
    report = Executive(table.skills(), table, replanner=rp, max_replans=2).run(inside(("banana", "bowl")))
    assert not report.success and report.replans == 2 and len(client.calls) == 2


def test_an_invalid_new_goal_is_repaired_inside_the_replan():
    table = Table(stuck={"banana"})
    bad = {"goal": [{"rel": "inside", "obj": "pear", "to": "bowl"}]}
    good = {"goal": [{"rel": "inside", "obj": "apple", "to": "bin"}]}
    client = StubClient([reply(bad, "?"), reply(good, "Apple to the bin instead.")])
    rp = LLMReplanner(Planner(client), "fruit away", scene)
    report = Executive(table.skills(), table, replanner=rp).run(inside(("banana", "bowl")))
    assert report.replans == 1 and report.success and len(client.calls) == 2 and "pear" in client.calls[1][-1]["content"]


def test_failure_text_dedupes_and_caps():
    r = SkillResult.fail("pick", {"object": "apple"}, FailureCode.GRASP_MISSED, visual_diff="still on the table")
    t = failure_text([r, r, r], unmet=["inside(apple,bowl)"])
    assert t.count("pick(apple)") == 1 and "Still not true: inside(apple,bowl)" in t
    many = [SkillResult.fail("pick", {"object": f"o{i}"}, FailureCode.GRASP_MISSED) for i in range(10)]
    assert failure_text(many).count("\n- ") == 6
