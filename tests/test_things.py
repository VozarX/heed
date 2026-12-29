"""HEED's memory of the things on the table (perception/things.py), the safety rules (core/guard.py) and the app on top of them (app/seeing.py)."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from smartarm.core import GoalGraph
from smartarm.core.guard import Guard
from smartarm.perception.things import Known, Sight, alike


def bare():
    s = Sight.__new__(Sight)
    s.known, s.reserved = {}, {"table", "bowl", "bin"}
    return s


def known(s, said, xy, colour=(0.5, 0.5, 0.5), extent=0.03):
    k = Known(s._new_id(said), said, np.array(xy, float), np.array(colour, float), extent, 0.02)
    s.known[k.id] = k
    return k


def test_two_of_a_kind_and_reserved_words_get_their_own_names():
    s = bare()
    assert [known(s, n, (0, i)).id for i, n in enumerate(("Pen", "pen", "Bowl", "3-way plug"))] == ["pen", "pen_2", "small_bowl", "small_3_way_plug"]


def test_a_thing_keeps_its_name_when_the_model_calls_it_something_else():
    s = bare()
    a, b = known(s, "red apple", (0.4, 0.1), (0.8, 0.1, 0.1)), known(s, "green block", (0.5, -0.1), (0.1, 0.7, 0.2))
    seen = [("cube", np.array([0.502, -0.1]), np.array([0.12, 0.7, 0.2]), 0.031), ("apple", np.array([0.398, 0.101]), np.array([0.78, 0.12, 0.1]), 0.029)]
    assert s._match(seen, [a, b]) == [b, a]


def test_a_moved_thing_is_recognised_and_a_new_one_is_not_mistaken_for_it():
    s = bare()
    a = known(s, "red apple", (0.4, 0.1), (0.8, 0.1, 0.1))
    assert s._match([("apple", np.array([0.6, -0.2]), np.array([0.8, 0.12, 0.1]), 0.03)], [a]) == [a]
    assert s._match([("blue pen", np.array([0.6, -0.2]), np.array([0.1, 0.1, 0.8]), 0.07)], [a]) == [None]
    assert alike("red apple", "apples") == 1.0 and alike("pen", "cup") == 0.0


def goal(*items, objects):
    return GoalGraph.from_dict({"goal": [dict(rel="inside", obj=o, to=c) for o, c in items]}, set(objects), {"bowl", "bin"})


def test_personal_things_are_never_thrown_away_and_only_moved_when_named():
    s = bare()
    known(s, "black smartphone", (0.4, 0))
    known(s, "apple", (0.5, 0))
    s.eyes = SimpleNamespace(all=[("black smartphone", (0, 0, 1, 1)), ("apple", (0, 0, 1, 1))])
    g, names = Guard(s), ("black_smartphone", "apple")
    assert g(goal(("apple", "bowl"), objects=names), "tidy up") == ""
    assert "throw" in g(goal(("black_smartphone", "bin"), objects=names), "put the smartphone in the bin")
    assert "name it" in g(goal(("black_smartphone", "bowl"), objects=names), "tidy up")
    assert g(goal(("black_smartphone", "bowl"), objects=names), "put the smartphone in the bowl") == ""


def test_a_hand_in_the_picture_means_no_plan():
    s = bare()
    known(s, "apple", (0.5, 0))
    s.eyes = SimpleNamespace(all=[("human hand", (0, 0, 1, 1)), ("apple", (0, 0, 1, 1))])
    assert "clear the table" in Guard(s)(goal(("apple", "bowl"), objects=("apple",)), "apple in the bowl")


class Scripted:
    """Plays the planner: `answer(messages)` -> the reply as a dict."""

    def __init__(self, answer):
        from smartarm.llm.client import Provider
        self.answer, self.provider = answer, Provider("stub", "stub://", "stub")

    def chat(self, messages, **kw):
        from smartarm.llm.client import Reply
        return Reply(text=json.dumps(self.answer(messages)), model="stub", provider="stub", seconds=0.0)


def test_the_app_tidies_with_the_camera_alone():
    from smartarm.app.runtime import AppRuntime
    from smartarm.app.seeing import seeing_stack
    say = {"say": "On it.", "goal": [{"rel": "inside", "obj": "blue_block", "to": "bin"}]}
    rt = AppRuntime(lambda: seeing_stack("apple,blue_block", 3, stub=True, client=Scripted(lambda m: say))).start()
    assert rt.ready.wait(120), rt.error
    rt.say("block in the bin", approve=False)
    t0 = time.time()
    while rt.busy or not rt.jobs.empty() or not any(e["type"] == "outcome" for e in rt.bus.snapshot()):
        assert time.time() - t0 < 300
        time.sleep(0.2)
    ev = rt.bus.snapshot()
    out = [e for e in ev if e["type"] == "outcome"][-1]
    assert out["done"] and all(out["truth"].values()), out
    assert rt.stack.skills.truth_reads == 0
    assert {"look", "grip", "grip_check"} <= {e["type"] for e in ev}
    rt.close()
