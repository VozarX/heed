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


def test_what_falls_over_during_a_command_keeps_its_name():
    """Dec 29, the first run in the new app: a bottle toppled out of the bowl, became "white and green bottle", and "white cup" counted as in the bowl."""
    s = bare()
    s._in_container = lambda xy: False
    cup, box = known(s, "white cup", (0.4, -0.1), (0.9, 0.9, 0.9), 0.027), known(s, "white small box", (0.4, 0.2), (0.8, 0.8, 0.8), 0.04)
    ball = known(s, "small gray ball", (0.6, -0.1), (0.6, 0.62, 0.6), 0.02)
    ball.seen = False                                                     # in the bowl
    bottle, lost_ball = ("yellow bottle", np.array([0.55, -0.26]), np.array([0.6, 0.6, 0.1]), 0.055), ("gray ball", np.array([0.5, -0.25]), np.array([0.7, 0.72, 0.7]), 0.021)
    s.handled = "white_cup"
    s.closed, s.gripping = False, lambda: False
    assert s._who_else([bottle], [None]) == [None], "between two commands somebody may have brought it"
    s.closed = True
    assert s._who_else([bottle], [None]) == [cup]
    s.gripping = lambda: True
    assert s._who_else([bottle], [None]) == [None], "the fingers hold the cup, so this is not the cup"
    assert s._who_else([lost_ball], [None]) == [ball], "the ball came out of the bowl"
    assert s._who_else([bottle, lost_ball], [box, None]) == [box, ball], "what was recognised stays"


def test_a_container_that_filled_up_holds_the_thing_nobody_can_see_in_it():
    from smartarm.perception.worldmodel import WorldModel
    m = WorldModel.__new__(WorldModel)
    m.area, m.rise = {"shoe": 100.0}, {}
    empty = np.zeros((20, 20))
    full = empty.copy()
    full[5:12, 5:12] = 0.025
    m.level = {"bin": full}
    m._note_rise("shoe", "bin", empty)
    assert m._still_risen("shoe", "bin") and not m._still_risen("shoe", "bowl")
    m.level = {"bin": empty}
    assert not m._still_risen("shoe", "bin"), "it has been taken out"
    m.level = {"bin": empty + np.random.default_rng(0).normal(0, 0.003, empty.shape)}
    m._note_rise("shoe", "bin", empty)
    assert not m._still_risen("shoe", "bin"), "3 mm of camera noise is not a thing"


def test_what_was_put_away_is_remembered_until_there_is_proof_of_the_opposite():
    """Dec 30: things at the bottom of the bin were forgotten as soon as something covered them."""
    from smartarm.perception.worldmodel import WorldModel
    m = WorldModel.__new__(WorldModel)
    m.scans, m.new_eyes, m.believed = 5, False, {"shoe": "bin", "stick": "bin", "ball": "bowl"}
    m.locator = SimpleNamespace(container_of=lambda c: c.box)
    m._volume = lambda box: m.vol[box]
    m.vol = {"bin": 10.0, "bowl": 10.0}
    see = lambda label, box=None: SimpleNamespace(label=label, box=box)  # noqa: E731
    m._remember([], {"bin": [], "bowl": [see("shoe")]}, {})
    assert m.believed == {"shoe": "bin", "stick": "bin", "ball": "bowl"}, "seen nowhere, or a wrong name in a container: no proof"
    m._remember([see("ball"), see("shoe", "bin")], {"bin": [], "bowl": []}, {})
    assert m.believed == {"shoe": "bin", "stick": "bin"}, "the ball lies on the table; the shoe only sticks out"
    m.taken("shoe")
    assert m.believed == {"stick": "bin"}
    m.vol["bin"] = 2.0
    m._remember([], {"bin": [], "bowl": []}, {"bin": 10.0})
    assert m.believed == {}, "somebody has emptied the bin between two commands"


def test_what_sticks_out_of_the_bin_is_not_the_ball_that_went_missing():
    s = bare()
    s.closed, s.handled, s.believed = True, None, {"white_cup": "bowl"}
    cup, ball = known(s, "white cup", (0.45, -0.4), (0.9, 0.9, 0.9)), known(s, "small gray ball", (0.5, -0.2), (0.8, 0.8, 0.8))
    found = [("white cup", np.array([0.45, -0.40]), np.array([0.9, 0.9, 0.9]), 0.03), ("white thing", np.array([0.3, 0.1]), np.array([0.9, 0.9, 0.9]), 0.03)]
    may = s._allow(found, ["bowl", None], [cup, ball])
    assert may[0, "white_cup"] and not may[0, "small_gray_ball"]
    assert may[1, "small_gray_ball"] and not may[1, "white_cup"]


def test_a_thing_that_cannot_be_placed_goes_back_where_it_was_and_rows_fit_this_arm():
    pytest.importorskip("mink")
    from smartarm.app.seeing import seeing_stack
    st = seeing_stack("unseen:6", 3, stub=True, client=SimpleNamespace(provider=None, chat=None))
    sk, w = st.skills, st.arm.world
    name = next(n for n in st.session.scene_fn().objects if "golf" in n)
    was = w.object_poses()["golf_ball"].position[:2].copy()
    assert sk.pick({"object": name}).succeeded
    assert np.linalg.norm(sk._tip()[:2] - was) < 0.05, "it does not go to the rest position first"
    sk.recover({})
    assert np.linalg.norm(w.object_poses()["golf_ball"].position[:2] - was) < 0.05 and name in st.sight.names()
    names = sorted(st.sight.names())[:3]
    x, y = sk._roomy_line("y", tuple(names))
    assert x > 0.28 and sk.line_spacing >= 0.055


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
    move = goal(("black_smartphone", "bowl"), objects=names)
    assert "Do you really" in g(move, "tidy up")
    assert "Do you really" in g(move, "put everything away"), "asking for everything is not a yes"
    assert "Do you really" in g(move, "tidy up") and g(move, "yes please") == "", "a yes to that question counts"
    assert g(move, "put the smartphone in the bowl") == ""
    assert g(move, "look again, it is not in the bowl") == "", "the thing was named a sentence ago (Dec 29: HEED asked for the name again)"
    assert "throw" in g(goal(("black_smartphone", "bin"), objects=names), "yes")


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
