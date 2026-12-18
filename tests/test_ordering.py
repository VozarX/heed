"""Row 2.8: the pick order. No simulator: positions and tags are given by hand."""
import json

import pytest

from smartarm.core import Executive, FailureCode, GoalError, GoalGraph, Relation, SkillResult
from smartarm.core.ordering import MODES, make_orderer, tier
from smartarm.llm import StubClient
from smartarm.llm.scene import SceneDescription, Thing
from smartarm.session import Session

POS = {"apple": (0.15, 0.0), "orange": (0.30, 0.0), "banana": (0.25, 0.05), "blue_block": (0.28, -0.05), "green_block": (0.12, 0.0)}


def rel(o, c="bowl"):
    return Relation("inside", o, c)


READY = [rel("banana"), rel("blue_block", "bin"), rel("apple"), rel("green_block", "bin"), rel("orange")]


def names(rs):
    return [r.obj for r in rs]


def test_naive_changes_nothing_and_reverse_reverses():
    assert make_orderer("naive", lambda: POS) is None
    assert names(make_orderer("reverse", lambda: POS)(READY)) == ["orange", "green_block", "apple", "blue_block", "banana"]


def test_far_first_sorts_by_distance_from_the_arm():
    assert names(make_orderer("far_first", lambda: POS)(READY)) == ["orange", "blue_block", "banana", "apple", "green_block"]


def test_strategy_rollers_first_then_far_first_then_hard_last():
    hints = {"apple": ("rolls",), "orange": ("rolls",), "banana": ("hard",)}
    got = names(make_orderer("strategy", lambda: POS, lambda: hints)(READY))
    assert got == ["orange", "apple", "blue_block", "green_block", "banana"]      # rollers (far first), blocks (far first), banana last


def test_strategy_without_hints_is_far_first():
    assert names(make_orderer("strategy", lambda: POS)(READY)) == names(make_orderer("far_first", lambda: POS)(READY))


def test_unknown_positions_keep_the_planner_order_and_go_last():
    pos = {"apple": (0.15, 0.0)}
    got = names(make_orderer("strategy", lambda: pos)(READY))
    assert got[0] == "apple" and got[1:] == ["banana", "blue_block", "green_block", "orange"]


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        make_orderer("nearest", lambda: POS)
    assert set(MODES) == {"naive", "reverse", "far_first", "strategy"} and tier(["hard"]) == 2 and tier(["rolls", "hard"]) == 0 and tier(None) == 1


class Table:
    def __init__(self):
        self.placed, self.held, self.calls = {}, None, []

    def holds(self, r):
        return (self.placed.get(r.obj) == r.to, 1.0)

    def skills(self):
        def pick(a):
            self.calls.append(a["object"])
            self.held = a["object"]
            return SkillResult.ok("pick", a)

        def place(a):
            self.placed[self.held] = a["container"]
            return SkillResult.ok("place", a)
        return {"pick": pick, "place": place}


def run(goal, orderer):
    t = Table()
    rep = Executive(t.skills(), t, orderer=orderer).run(goal)
    assert rep.success
    return t.calls


def test_executive_follows_the_orderer():
    goal = GoalGraph(tuple(READY))
    assert run(goal, None) == names(READY)
    assert run(goal, make_orderer("far_first", lambda: POS)) == ["orange", "blue_block", "banana", "apple", "green_block"]


def test_order_pairs_still_win_over_the_strategy():
    a, b = Relation("on", "blue_block", "apple"), Relation("on", "green_block", "blue_block")
    t = Table()
    calls = []
    skills = {"pick": lambda x: (calls.append(x["object"]), SkillResult.ok("pick", x))[1],
              "place_on": lambda x: (t.placed.__setitem__(calls[-1], x["target"]), SkillResult.ok("place_on", x))[1]}
    # the far one is green, but green sits on blue: blue must go first although the orderer prefers green
    pos = {"blue_block": (0.1, 0.0), "green_block": (0.3, 0.0)}
    ex = Executive(skills, t, orderer=make_orderer("far_first", lambda: pos))
    ex.state = type("S", (), {"holds": lambda s, r: (t.placed.get(r.obj) == r.to, 1.0)})()
    ex.run(GoalGraph((a, b), ((0, 1),)))
    assert calls[:2] == ["blue_block", "green_block"]


# ---- hints in the goal ----------------------------------------------------------------------------------------------
OBJ, CON = {"apple", "banana", "blue_block"}, {"bowl", "bin"}


def goal_with(hints):
    return {"version": 2, "goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}], "hints": hints}


def test_hints_roundtrip_and_are_sorted():
    g = GoalGraph.from_dict(goal_with({"banana": ["hard"], "apple": ["rolls", "rolls"]}), OBJ, CON)
    assert g.hints == (("apple", ("rolls",)), ("banana", ("hard",)))
    assert GoalGraph.from_dict(g.to_dict(), OBJ, CON) == g and g.to_dict()["hints"] == {"apple": ["rolls"], "banana": ["hard"]}


def test_no_hints_changes_nothing_for_old_goals():
    g = GoalGraph.from_dict({"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]}, OBJ, CON)
    assert g.hints == () and g.to_dict() == {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]}


def test_bad_hints_are_reported_with_everything_else():
    bad = {"goal": [{"rel": "inside", "obj": "pear", "to": "bowl"}], "hints": {"kiwi": ["rolls"], "apple": ["heavy"]}}
    with pytest.raises(GoalError) as e:
        GoalGraph.from_dict(bad, OBJ, CON)
    text = "\n".join(e.value.problems)
    assert "pear" in text and "kiwi" in text and "heavy" in text
    with pytest.raises(GoalError):
        GoalGraph.from_dict(goal_with(["rolls"]), OBJ, CON)


def test_without_keeps_hints():
    g = GoalGraph.from_dict({"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}, {"rel": "inside", "obj": "banana", "to": "bowl"}],
                             "hints": {"banana": ["hard"]}}, OBJ, CON)
    assert g.without(g.relations[0]).hints == g.hints


def test_session_orders_by_the_models_hints():
    t = Table()
    pos = {"apple": (0.15, 0.0), "banana": (0.30, 0.0), "blue_block": (0.2, 0.0)}
    scene = lambda: SceneDescription([Thing(n, (0.2, 0.0)) for n in pos], {"bowl": (0.2, 0.1), "bin": (0.2, -0.1)}, ())
    reply = json.dumps({"say": "ok", "version": 2, "hints": {"banana": ["hard"], "apple": ["rolls"]},
                        "goal": [{"rel": "inside", "obj": "banana", "to": "bowl"}, {"rel": "inside", "obj": "blue_block", "to": "bin"},
                                 {"rel": "inside", "obj": "apple", "to": "bowl"}]})
    s = Session(StubClient(reply), Executive(t.skills(), t), scene, positions_fn=lambda: pos)
    s.say("tidy")
    assert t.calls == ["apple", "blue_block", "banana"]          # the apple rolls (first), the banana is hard (last)
    s2_t = Table()
    s2 = Session(StubClient(reply), Executive(s2_t.skills(), s2_t), scene, positions_fn=lambda: pos, order="naive")
    s2.say("tidy")
    assert s2_t.calls == ["banana", "blue_block", "apple"]       # naive: as written
