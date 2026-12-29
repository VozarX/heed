"""Making room between crowded objects (skills/make_room.py) and the shape of the hand it goes by."""
import numpy as np
import pytest

from smartarm.core import Executive, FailureCode, SkillResult
from smartarm.skills.depth_grasp import Grasp, Jaws, hand_hits
from smartarm.skills.make_room import may_move
from test_core import FakeTable, goal


@pytest.mark.parametrize("name, how", [("candle", "lift"), ("insulin pen", "lift"), ("coffee mug", "lift"), ("cat", ""), ("my hand", ""), ("hand cream", "push"), ("blue_block", "push"), ("teddy bear", "push")])
def test_what_may_be_moved_and_how(name, how):
    assert may_move(name) == how


def test_the_hand_is_wider_above_the_pads():
    g = Grasp(0.0, 0.0, 0.002, 0.0, 0.03, 1.0, {}, 0.018)          # closes along x, pads open to 48 mm: their inner faces at +-24 mm
    at = lambda x, y, h: hand_hits(g, np.array([[x, y, h]] * 3), np.full(3, h), Jaws())  # noqa: E731
    assert at(0.030, 0.0, 0.010) and not at(0.0, 0.0, 0.040)        # under a finger; between them
    assert not at(0.050, 0.0, 0.015) and at(0.050, 0.0, 0.060)      # beside the finger: free for something low, the linkage hits something tall
    assert not at(0.030, 0.030, 0.060) and at(0.030, 0.030, 0.120)  # beside the hand: only the palm reaches there


class Crowded(FakeTable):
    """The banana cannot be reached until the apple is moved aside."""

    def __init__(self, stuck=False):
        super().__init__({"banana": "table", "apple": "table"})
        self.free, self.stuck, self.at = False, stuck, 0.0

    def pick(self, args):
        if args["object"] == "banana" and not self.free:
            return SkillResult.fail("pick", args, FailureCode.COLLISION, visual_diff="its neighbours leave no room")
        return super().pick(args)

    def make_room(self, args):
        if self.stuck:
            return SkillResult.fail("make_room", args, FailureCode.COLLISION, visual_diff="must not move apple")
        self.free, self.at = True, 0.1
        return SkillResult.ok("make_room", args, post={"moved_aside(apple)": (True, 1.0)})

    def skills(self, **kw):
        return {**super().skills(**kw), "make_room": self.make_room}

    def snapshot(self):
        return {"apple": ("on the table", (self.at, 0.0, 0.0)), "banana": ("on the table", (0.5, 0.0, 0.0))}


def test_a_blocked_pick_makes_room_and_tries_again_without_an_alarm():
    t, asked = Crowded(), []
    rep = Executive(t.skills(with_recover=True), t, replanner=lambda g, f: asked.append(f)).run(goal(("banana", "bin")))
    assert rep.success and rep.moved == ["apple"] and "moved aside: apple" in rep.summary()
    assert [r.skill for r in rep.results if r.skill != "recover"] == ["pick", "make_room", "pick", "place"]
    assert asked == [] and rep.disturbed == {}                       # it was meant: nobody is asked about it


def test_when_no_room_can_be_made_it_says_so():
    t = Crowded(stuck=True)
    rep = Executive(t.skills(with_recover=True), t).run(goal(("banana", "bin")))
    assert not rep.success and rep.moved == [] and any("must not move apple" in r.visual_diff for r in rep.results)
