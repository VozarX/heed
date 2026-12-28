"""Tests for SkillResult, GoalGraph and the Executive. No simulation needed: a fake table stands in."""
import json

import pytest

from smartarm.core import (
    Executive, FailureCode, GoalError, GoalGraph, Relation, SkillResult, Status,
)

OBJECTS = {"apple", "banana", "blue_block"}
CONTAINERS = {"bowl", "bin"}


def goal(*pairs):
    return GoalGraph(tuple(Relation("inside", o, c) for o, c in pairs))


# ---- SkillResult ----------------------------------------------------------------------
def test_result_invariants():
    with pytest.raises(ValueError):
        SkillResult("pick", {}, Status.SUCCESS, FailureCode.GRASP_MISSED)
    with pytest.raises(ValueError):
        SkillResult("pick", {}, Status.FAILED)  # a failure needs a code
    with pytest.raises(ValueError):
        SkillResult.ok("pick", {}, post={"in_gripper(apple)": (True, 1.5)})  # confidence out of range


def test_result_json_roundtrip_and_text():
    r = SkillResult.fail(
        "pick", {"object": "apple"}, FailureCode.GRASP_MISSED,
        pre={"visible(apple)": (True, 0.97)}, post={"in_gripper(apple)": (False, 0.93)},
        pose_before=[0.18, -0.06, 0.02], visual_diff="apple is still on the table",
    )
    d = json.loads(json.dumps(r.to_dict()))
    assert d["failure_code"] == "GRASP_MISSED" and d["post"]["in_gripper(apple)"] == [False, 0.93]
    assert SkillResult.from_dict(d).to_dict() == r.to_dict()
    assert r.to_text() == "pick(apple): failed GRASP_MISSED. in_gripper(apple)=false (0.93). apple is still on the table"
    assert r.retryable and not SkillResult.fail("pick", {}, FailureCode.IK_UNREACHABLE).retryable


# ---- GoalGraph -------------------------------------------------------------------------
def test_goal_parses_plain_and_fenced_json():
    text = 'Sure!\n```json\n{"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]}\n```'
    g = GoalGraph.from_json(text, OBJECTS, CONTAINERS)
    assert g.relations == (Relation("inside", "apple", "bowl"),)
    assert GoalGraph.from_dict(g.to_dict(), OBJECTS, CONTAINERS) == g


def test_goal_reports_every_problem_at_once():
    bad = {"goal": [
        {"rel": "inside", "obj": "pear", "to": "bowl"},
        {"rel": "on", "obj": "apple", "to": "bowl"},
        {"rel": "inside", "obj": "banana", "to": "shelf"},
        {"rel": "inside", "obj": "apple", "to": "bowl"},
        {"rel": "inside", "obj": "apple", "to": "bin"},
        {"obj": "apple"},
    ]}
    with pytest.raises(GoalError) as e:
        GoalGraph.from_dict(bad, OBJECTS, CONTAINERS)
    text = "\n".join(e.value.problems)
    for needle in ("pear", "'on'", "shelf", "both", "exactly the keys"):
        assert needle in text


@pytest.mark.parametrize("text", ["no json here", "{not json}", '{"goal": []}', '{"tasks": 1}'])
def test_goal_rejects_garbage(text):
    with pytest.raises(GoalError):
        GoalGraph.from_json(text, OBJECTS, CONTAINERS)


def test_goal_ignores_exact_repeats():
    d = {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}] * 2}
    assert len(GoalGraph.from_dict(d, OBJECTS, CONTAINERS).relations) == 1


# ---- Executive, on a fake table ----------------------------------------------------------
class FakeTable:
    """Objects live in places ('table', a container, or 'gripper'). Failures are scripted per skill."""

    def __init__(self, places, script=None):
        self.loc = dict(places)
        self.held = None
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls = []
        self.knock_out = {}  # placing X knocks Y back onto the table once

    def holds(self, rel):
        return self.loc[rel.obj] == rel.to, 0.9

    def _scripted(self, name, args):
        # a script entry applies to every call of a skill ("pick") or to one object only ("pick:apple")
        q = self.script.get(f"{name}:{args.get('object', args.get('container'))}") or self.script.get(name)
        if q:
            item = q.pop(0)
            if isinstance(item, Exception):
                raise item
            if item is not None:
                return SkillResult.fail(name, args, item)
        return None

    def pick(self, args):
        self.calls.append(("pick", args["object"]))
        if (r := self._scripted("pick", args)):
            return r
        self.held = args["object"]
        self.loc[self.held] = "gripper"
        return SkillResult.ok("pick", args)

    def place(self, args):
        self.calls.append(("place", args["container"]))
        if (r := self._scripted("place", args)):
            return r
        dest = args["container"]
        if self.script.get("miss"):  # drops on the table instead of in the container
            self.script["miss"].pop()
            dest = "table"
        self.loc[self.held] = dest
        victim = self.knock_out.pop(self.held, None)
        if victim:
            self.loc[victim] = "table"
        self.held = None
        return SkillResult.ok("place", args)

    def recover(self, args):
        self.calls.append(("recover", None))
        return SkillResult.ok("recover", args)

    def skills(self, with_recover=False):
        s = {"pick": self.pick, "place": self.place}
        if with_recover:
            s["recover"] = self.recover
        return s


def table(**places):
    return FakeTable({"apple": "table", "banana": "table", "blue_block": "table", **places})


def test_tidies_everything_in_order():
    t = table()
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl"), ("banana", "bowl"), ("blue_block", "bin")))
    assert rep.success and not rep.unmet and not rep.failures()
    assert t.calls == [("pick", "apple"), ("place", "bowl"), ("pick", "banana"), ("place", "bowl"),
                       ("pick", "blue_block"), ("place", "bin")]


def test_skips_what_is_already_true():
    t = table(banana="bowl")
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert rep.success and [r.obj for r in rep.skipped] == ["banana"]
    assert ("pick", "banana") not in t.calls


def test_all_already_true_calls_no_skill():
    t = table(apple="bowl")
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl")))
    assert rep.success and t.calls == []


def test_retries_a_missed_grasp():
    t = table()
    t.script = {"pick": [FailureCode.GRASP_MISSED]}
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl")))
    assert rep.success and len(rep.failures()) == 1
    assert [c for c in t.calls if c[0] == "pick"] == [("pick", "apple")] * 2
    assert rep.results[-1].attempts == 2


def test_place_that_lands_outside_is_caught_by_verification_and_retried():
    t = table()
    t.script = {"miss": [1]}
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl")))
    assert rep.success
    assert [r.failure_code for r in rep.failures()] == [FailureCode.PLACED_OUTSIDE]
    assert rep.failures()[0].skill == "verify"


def test_unreachable_is_not_retried_in_place():
    """A non-retryable failure is not repeated back to back; the rest of the goal still gets done, and the
    object gets exactly one more try afterwards (the scene has changed), then the Executive stops."""
    t = table()
    t.script = {"pick:apple": [FailureCode.IK_UNREACHABLE] * 20}
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert not rep.success and [r.obj for r in rep.unmet] == ["apple"]
    assert t.calls.count(("pick", "apple")) == 2
    assert t.calls.index(("pick", "banana")) < len(t.calls) - 1 - t.calls[::-1].index(("pick", "apple"))
    assert t.loc["banana"] == "bowl"


def test_blocked_object_is_retried_after_another_succeeds():
    t = table()
    t.script = {"pick:apple": [FailureCode.COLLISION]}   # first pick fails: a neighbour is in the way
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert rep.success
    assert t.calls.index(("pick", "banana")) < len(t.calls) - 1 - t.calls[::-1].index(("pick", "apple"))


def test_gives_up_after_max_attempts():
    t = table()
    t.script = {"pick": [FailureCode.GRASP_MISSED] * 10}
    rep = Executive(t.skills(), t, max_attempts=3).run(goal(("apple", "bowl")))
    assert not rep.success and t.calls.count(("pick", "apple")) == 3


def test_replanner_can_drop_a_hopeless_relation():
    t = table()
    t.script = {"pick:apple": [FailureCode.IK_UNREACHABLE] * 20}
    seen = []

    def replanner(g, failures):
        seen.extend(failures)
        return g.without(Relation("inside", "apple", "bowl"))

    rep = Executive(t.skills(), t, replanner=replanner).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert rep.success and rep.replans == 1
    assert seen[0].failure_code is FailureCode.IK_UNREACHABLE
    assert "IK_UNREACHABLE" in seen[0].to_text()  # what the LLM would be shown


def test_replans_are_capped():
    t = table()
    t.script = {"pick": [FailureCode.IK_UNREACHABLE] * 20}
    rep = Executive(t.skills(), t, replanner=lambda g, f: g, max_replans=2).run(goal(("apple", "bowl")))
    assert not rep.success and rep.replans == 2


def test_notices_when_placing_knocks_out_an_earlier_object():
    t = table()
    t.knock_out = {"banana": "apple"}  # placing the banana knocks the apple out of the bowl
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert rep.success
    assert t.calls.count(("pick", "apple")) == 2  # fixed on the second look


def test_a_crashing_skill_becomes_an_aborted_result():
    t = table()
    t.script = {"pick": [RuntimeError("servo bus lost")]}
    rep = Executive(t.skills(), t, max_attempts=1).run(goal(("apple", "bowl")))
    r = rep.failures()[0]
    assert r.status is Status.ABORTED and r.failure_code is FailureCode.ERROR and "servo bus lost" in r.visual_diff
    assert not rep.success


def test_missing_skill_is_reported_not_raised():
    t = table()
    rep = Executive({"pick": t.pick}, t, max_attempts=1).run(goal(("apple", "bowl")))
    # checked before anything moves (v2): the arm must not pick the apple up when it cannot put it anywhere
    assert not rep.success and rep.failures()[0].failure_code == FailureCode.NO_SKILL and "place" in rep.failures()[0].visual_diff
    assert t.calls == []


def test_recover_runs_after_each_failure():
    t = table()
    t.script = {"pick": [FailureCode.GRASP_MISSED]}
    Executive(t.skills(with_recover=True), t).run(goal(("apple", "bowl")))
    assert ("recover", None) in t.calls


def test_report_summary_reads_well():
    t = table(banana="bowl")
    t.script = {"pick": [FailureCode.IK_UNREACHABLE]}
    rep = Executive(t.skills(), t).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert rep.summary() == "1 unmet: inside(apple, bowl); 1 already true, 1 failed steps, 0 replans"


# ---- recovery skills chosen by failure code ---------------------------------------------------
def _with_nudge(t, outcomes):
    """Add a scripted nudge skill: each call pops True (it worked) or False."""
    def nudge(args):
        t.calls.append(("nudge", args["object"]))
        ok = outcomes.pop(0) if outcomes else True
        return SkillResult.ok("nudge", args) if ok else SkillResult.fail("nudge", args, FailureCode.COLLISION)
    s = t.skills()
    s["nudge"] = nudge
    return s


def test_blocked_pick_is_nudged_then_retried():
    t = table()
    t.script = {"pick:apple": [FailureCode.COLLISION]}
    rep = Executive(_with_nudge(t, [True]), t).run(goal(("apple", "bowl")))
    assert rep.success
    assert [c for c in t.calls if c[1] == "apple"] == [("pick", "apple"), ("nudge", "apple"), ("pick", "apple"), ]
    assert any(r.skill == "nudge" and r.succeeded for r in rep.results)


def test_failed_nudge_does_not_retry_a_non_retryable_pick():
    t = table()
    t.script = {"pick:apple": [FailureCode.COLLISION] * 20}
    rep = Executive(_with_nudge(t, [False] * 20), t).run(goal(("apple", "bowl")))
    # pick, nudge fails -> COLLISION is not retryable on its own, and nothing else succeeds to change the scene
    assert not rep.success
    assert t.calls.count(("pick", "apple")) == 1 and t.calls.count(("nudge", "apple")) == 1


def test_recovery_is_only_used_for_its_failure_code():
    t = table()
    t.script = {"pick:apple": [FailureCode.IK_UNREACHABLE] * 20}
    Executive(_with_nudge(t, []), t).run(goal(("apple", "bowl")))
    assert ("nudge", "apple") not in t.calls


def test_recoveries_can_be_turned_off():
    t = table()
    t.script = {"pick:apple": [FailureCode.COLLISION]}
    rep = Executive(_with_nudge(t, [True]), t, recoveries={}).run(goal(("apple", "bowl"), ("banana", "bowl")))
    assert ("nudge", "apple") not in t.calls
    assert rep.success   # still done: apple is retried after banana succeeds


# ---- the rest of the table (core/watch.py) -------------------------------------------------
class WatchedTable(FakeTable):
    """A block lies on the banana: picking the banana takes it along, unless it was moved first. `falls`: placing X knocks Y off the table."""

    def __init__(self, places, on=None, falls=None):
        super().__init__(places)
        self.on, self.falls = dict(on or {}), dict(falls or {})

    def pick(self, args):
        self.on.pop(args["object"], None)
        return super().pick(args)

    def place(self, args):
        what = self.held
        r = super().place(args)
        for top, below in list(self.on.items()):
            if below == what:
                self.loc[top] = args["container"]
                self.on.pop(top)
        if what in self.falls:
            self.loc[self.falls.pop(what)] = "floor"
        return r

    def recover(self, args):
        if self.held:
            self.loc[self.held] = "table"
            self.on = {t: b for t, b in self.on.items() if b != self.held}       # it slides off when the thing below is put down
            self.held = None
        return super().recover(args)

    def snapshot(self):
        out = {}
        for n, place in self.loc.items():
            up = n == self.held or self.on.get(n) == self.held and self.held is not None
            where = f"on top of {self.on[n]}" if n in self.on else "fallen off the table" if place == "floor" else "on the table" if place in ("table", "gripper") else f"in the {place}"
            out[n] = (where, (0.0, 0.0, 0.2 if up else 0.01))
        return out


def test_an_object_that_is_lifted_along_is_not_carried_into_the_bin():
    t = WatchedTable({"banana": "table", "blue_block": "table"}, on={"blue_block": "banana"})
    asked = []
    rep = Executive(t.skills(with_recover=True), t, replanner=lambda g, f: asked.append([x.to_text() for x in f])).run(goal(("banana", "bin")))
    assert rep.success and t.loc == {"banana": "bin", "blue_block": "table"}
    assert len(asked) == 1 and "lifted along" in asked[0][0]
    t = WatchedTable({"banana": "table", "blue_block": "table"}, on={"blue_block": "banana"})     # the same without a model to ask
    rep = Executive(t.skills(with_recover=True), t).run(goal(("banana", "bin")))
    assert rep.success and t.loc["blue_block"] == "table"


def test_the_planner_hears_what_else_changed_and_can_have_it_put_right():
    t = WatchedTable({"banana": "table", "apple": "bowl"})
    t.knock_out = {"banana": "apple"}
    more = goal(("banana", "bin"), ("apple", "bowl"))
    rep = Executive(t.skills(with_recover=True), t, replanner=lambda g, f: more).run(goal(("banana", "bin")))
    assert rep.success and rep.replans == 1 and t.loc["apple"] == "bowl" and rep.disturbed == {}


def test_what_cannot_be_put_right_is_said_and_asked_only_once():
    t = WatchedTable({"banana": "table", "apple": "table"}, falls={"banana": "apple"})
    calls = []
    rep = Executive(t.skills(with_recover=True), t, replanner=lambda g, f: calls.append(f)).run(goal(("banana", "bin")))
    assert rep.success and len(calls) == 1 and "apple was on the table and is now fallen off the table" in rep.summary()


def test_small_moves_and_shifts_in_a_container_are_no_reason_to_ask():
    from smartarm.core.watch import compare
    a = {"x": ("on the table", (0, 0, 0)), "y": ("in the bin", (0, 0, 0)), "z": ("on the table", (0, 0, 0)), "gone": ("on the table", (0, 0, 0))}
    b = {"x": ("on the table", (0.01, 0, 0)), "y": ("in the bin", (0.05, 0, 0.03)), "z": ("on the table", (0.05, 0, 0))}
    assert [(c.name, c.serious) for c in compare(a, b)] == [("z", False)]
