"""Goal graph v2: the relation registry, validation, `order`, NO_SKILL, and the simulator checks."""
import json

import pytest

from smartarm.core import (
    REGISTRY, Executive, FailureCode, GoalError, GoalGraph, Relation, SkillResult, check_camera, check_truth, decompose,
)
from smartarm.core.relations import aligned_ok

OBJECTS = {"apple", "banana", "red_block", "blue_block", "green_block", "cup"}
CONTAINERS = {"bowl", "bin"}
REGIONS = {"left_half", "right_half", "table_edge"}
FIXTURES = {"drawer"}


def parse(d):
    return GoalGraph.from_dict(d, OBJECTS, CONTAINERS, REGIONS, FIXTURES)


def problems(d):
    with pytest.raises(GoalError) as e:
        parse(d)
    return "\n".join(e.value.problems)


# ---- schema ----------------------------------------------------------------------------
def test_v1_goal_is_unchanged():
    d = {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]}
    g = parse(d)
    assert g.to_dict() == d and g.order == ()           # no version key is added to a plain v1 goal


def test_every_relation_parses_and_roundtrips():
    d = {"version": 2, "goal": [
        {"rel": "inside", "obj": "apple", "to": "bowl"},
        {"rel": "on", "obj": "red_block", "to": "blue_block"},
        {"rel": "on", "obj": "green_block", "to": "table"},
        {"rel": "in_region", "obj": "banana", "to": "table_edge"},
        {"rel": "aligned", "objs": ["red_block", "blue_block", "green_block"], "axis": "x"},
        {"rel": "state", "obj": "drawer", "value": "open"},
        {"rel": "poured_into", "obj": "cup", "to": "bowl"},
    ], "order": [[1, 0]]}
    g = parse(d)
    assert len(g.relations) == 7 and g.order == ((1, 0),)
    assert g.to_dict() == d and parse(g.to_dict()) == g
    assert g.relations[4].objs == ("red_block", "blue_block", "green_block")
    assert set(REGISTRY) == {"inside", "on", "in_region", "aligned", "state", "poured_into"}


def test_new_relations_report_every_problem():
    text = problems({"version": 2, "goal": [
        {"rel": "on", "obj": "apple", "to": "bowl"},                       # a container is not an object
        {"rel": "on", "obj": "apple", "to": "apple"},
        {"rel": "in_region", "obj": "banana", "to": "moon"},
        {"rel": "aligned", "objs": ["apple"], "axis": "z"},
        {"rel": "state", "obj": "drawer", "value": "ajar"},
        {"rel": "poured_into", "obj": "cup", "to": "shelf"},
        {"rel": "on", "obj": "red_block", "to": "blue_block", "extra": 1},
    ]})
    for needle in ("'on'", "itself", "moon", "at least 2", "'z'", "ajar", "shelf", "exactly the keys"):
        assert needle in text, needle


def test_unknown_version_and_keys():
    assert "version" in problems({"version": 3, "goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]})
    assert "top-level" in problems({"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}], "plan": []})


def test_object_cannot_be_on_two_things():
    assert "both" in problems({"goal": [{"rel": "on", "obj": "apple", "to": "red_block"}, {"rel": "on", "obj": "apple", "to": "blue_block"}]})


def test_regions_and_fixtures_must_exist_in_the_scene():
    with pytest.raises(GoalError):
        GoalGraph.from_dict({"goal": [{"rel": "in_region", "obj": "apple", "to": "left_half"}]}, OBJECTS, CONTAINERS)
    with pytest.raises(GoalError):
        GoalGraph.from_dict({"goal": [{"rel": "state", "obj": "drawer", "value": "open"}]}, OBJECTS, CONTAINERS)


# ---- order -------------------------------------------------------------------------------
def test_order_validation():
    item = {"rel": "on", "obj": "red_block", "to": "blue_block"}
    other = {"rel": "on", "obj": "blue_block", "to": "table"}
    assert "cycle" in problems({"goal": [item, other], "order": [[0, 1], [1, 0]]})
    assert "order entry" in problems({"goal": [item, other], "order": [[0, 5]]})
    assert "order entry" in problems({"goal": [item, other], "order": [[0, 0]]})
    assert "order entry" in problems({"goal": [item, other], "order": [["a", 1]]})


def test_order_survives_merged_repeats_and_removal():
    a = {"rel": "on", "obj": "blue_block", "to": "table"}
    b = {"rel": "on", "obj": "red_block", "to": "blue_block"}
    g = parse({"goal": [a, a, b], "order": [[1, 2]]})        # the repeat of `a` is merged, so index 2 becomes 1
    assert len(g.relations) == 2 and g.order == ((0, 1),)
    assert g.prerequisites(g.relations[1]) == [g.relations[0]]
    g2 = g.without(g.relations[0])
    assert len(g2.relations) == 1 and g2.order == ()


# ---- decompose / Executive ---------------------------------------------------------------
def test_decompose():
    assert decompose(Relation("inside", "apple", "bowl")) == [("pick", {"object": "apple"}), ("place", {"container": "bowl"})]
    assert decompose(Relation("on", "red_block", "blue_block"))[1] == ("place_on", {"target": "blue_block"})
    assert decompose(Relation("in_region", "banana", "left_half"))[1] == ("place_at", {"region": "left_half"})
    assert [s for s, _ in decompose(Relation("poured_into", "cup", "bowl"))] == ["pour"]
    assert [s for s, _ in decompose(Relation("state", "drawer", value="open"))] == ["pull"]


class StackTable:
    """Blocks on a fake table; place_on works only if the target is already on the table or on something."""

    def __init__(self):
        self.on = {}
        self.held = None
        self.calls = []

    def holds(self, rel):
        return self.on.get(rel.obj) == rel.to, 1.0

    def pick(self, args):
        self.calls.append(("pick", args["object"]))
        self.held = args["object"]
        self.on.pop(self.held, None)
        return SkillResult.ok("pick", args)

    def place_on(self, args):
        self.calls.append(("place_on", args["target"]))
        self.on[self.held] = args["target"]
        self.held = None
        return SkillResult.ok("place_on", args)


def test_order_is_respected_even_when_the_goal_lists_the_top_first():
    t = StackTable()
    g = parse({"goal": [
        {"rel": "on", "obj": "red_block", "to": "blue_block"},     # listed first, but the base must go down first
        {"rel": "on", "obj": "blue_block", "to": "table"},
    ], "order": [[1, 0]]})
    rep = Executive({"pick": t.pick, "place_on": t.place_on}, t).run(g)
    assert rep.success
    assert t.calls == [("pick", "blue_block"), ("place_on", "table"), ("pick", "red_block"), ("place_on", "blue_block")]


def test_missing_skill_fails_cleanly_with_no_skill():
    t = StackTable()
    g = parse({"goal": [{"rel": "poured_into", "obj": "cup", "to": "bowl"}, {"rel": "state", "obj": "drawer", "value": "open"}]})
    rep = Executive({"pick": t.pick}, t).run(g)
    assert not rep.success and len(rep.unmet) == 2 and t.calls == []        # nothing was attempted
    codes = {r.failure_code for r in rep.failures()}
    assert codes == {FailureCode.NO_SKILL}
    assert "pour" in rep.failures()[0].visual_diff or "pull" in rep.failures()[0].visual_diff
    assert not rep.failures()[0].retryable


def test_no_skill_does_not_stop_the_other_relations():
    t = StackTable()
    g = parse({"goal": [{"rel": "poured_into", "obj": "cup", "to": "bowl"}, {"rel": "on", "obj": "blue_block", "to": "table"}]})
    rep = Executive({"pick": t.pick, "place_on": t.place_on}, t).run(g)
    assert [r.rel for r in rep.unmet] == ["poured_into"] and t.on == {"blue_block": "table"}


# ---- checks on the real simulator ---------------------------------------------------------
def settle(world):
    world.step(0.5)


def test_inside_matches_container_check(world):
    world.reset(3)
    world.put_object("apple", *world.containers["bowl"]["center"], z=world.containers["bowl"]["floor_z"] + 0.03)
    settle(world)
    assert check_truth(Relation("inside", "apple", "bowl"), world) == (True, 1.0)
    assert check_truth(Relation("inside", "apple", "bin"), world)[0] is False


def test_in_region_on_aligned_and_table(world):
    world.reset(3)
    world.put_object("banana", 0.30, -0.25)
    world.put_object("blue_block", 0.30, 0.20)
    world.put_object("green_block", 0.20, 0.20)
    world.put_object("red_block" if "red_block" in world.object_cfg else "purple_block", 0.10, 0.205)
    settle(world)
    assert check_truth(Relation("in_region", "banana", "right_half"), world)[0]
    assert not check_truth(Relation("in_region", "banana", "left_half"), world)[0]
    assert check_truth(Relation("on", "banana", "table"), world)[0]
    third = "red_block" if "red_block" in world.object_cfg else "purple_block"
    r = Relation("aligned", objs=(third, "green_block", "blue_block"), axis="x")      # y within 1 cm, increasing x
    assert check_truth(r, world)[0]
    assert not check_truth(Relation("aligned", objs=("blue_block", "green_block", third), axis="x"), world)[0]   # wrong order


def test_on_another_object(world):
    world.reset(3)
    world.put_object("blue_block", 0.20, 0.10)
    settle(world)
    base = world.object_poses()["blue_block"].position
    top = base[2] + world.object_cfg["blue_block"]["size"][2]
    world.put_object("green_block", base[0], base[1], z=top + world.object_cfg["green_block"]["_rest_z"] + 0.0005)
    settle(world)
    assert check_truth(Relation("on", "green_block", "blue_block"), world)[0]
    assert not check_truth(Relation("on", "green_block", "table"), world)[0]
    assert not check_truth(Relation("on", "blue_block", "green_block"), world)[0]


def test_unchecked_relations_say_they_cannot_tell(world):
    for r in (Relation("state", "drawer", value="open"), Relation("poured_into", "cup", "bowl")):
        assert check_truth(r, world) == (False, 0.0)
        assert check_camera(r, None) == (False, 0.0)


def test_aligned_helper():
    assert aligned_ok([(0.0, 0.10), (0.05, 0.105), (0.10, 0.095)], "x")
    assert not aligned_ok([(0.0, 0.10), (0.05, 0.13)], "x")           # 3 cm off the line
    assert not aligned_ok([(0.10, 0.1), (0.05, 0.1)], "x")            # wrong order
    assert aligned_ok([(0.1, 0.0), (0.1, 0.05)], "y")


def test_what_fell_off_the_table_is_not_on_the_table():
    from types import SimpleNamespace as NS
    from smartarm.core.relations import check_truth
    w = NS(object_poses=lambda: {"candle": NS(position=(0.5, 0.0, z))}, object_cfg={"candle": {"_rest_z": 0.05}}, containers={}, regions={"left_half": (0, 1, -1, 1)})
    for z, on in ((0.05, True), (0.012, True), (-1.5, False), (0.2, False)):        # standing, tipped over, on the floor, in the air
        assert check_truth(Relation("on", "candle", "table"), w)[0] is on and check_truth(Relation("in_region", "candle", "left_half"), w)[0] is on
