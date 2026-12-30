"""Dec 30, memory: the diary, and leaving a personal thing out of a goal without giving up the rest."""
from types import SimpleNamespace

from smartarm.core.goal import GoalGraph
from smartarm.core.guard import Guard
from smartarm.perception.memory import Diary


def test_the_diary_tells_apart_what_heed_moved_and_what_the_person_moved():
    d = Diary()
    start = {"cup": ("table", (0.3, -0.2)), "ball": ("table", (0.5, 0.0))}
    assert d.began(start) == []
    moved = d.ended({"cup": ("bowl", None), "ball": ("table", (0.51, 0.0))}, "cup in the bowl")      # 1 cm is the camera's wobble
    assert [(m.name, m.by) for m in moved] == [("cup", "HEED")]
    by_hand = d.began({"cup": ("bowl", None), "ball": ("table", (0.4, 0.2))})
    assert [(m.name, m.by) for m in by_hand] == [("ball", "you")]
    assert d.old_places({"cup": ("bowl", None)}) == {"cup": (1, (0.3, -0.2))}
    assert d.old_places({"cup": ("table", (0.31, -0.2))}) == {}, "it is back there"


def test_a_thing_that_is_covered_up_has_not_been_moved():
    d = Diary()
    d.began({"box": ("bin", None)})
    assert d.ended({}, "tidy") == []
    assert d.began({"box": ("bin", None)}) == []


def test_a_personal_thing_is_left_out_with_the_reason_and_the_rest_is_done():
    g = Guard()
    goal = GoalGraph.from_dict({"goal": [{"rel": "inside", "obj": "wallet", "to": "bin"}, {"rel": "inside", "obj": "ball", "to": "bowl"}]},
                               {"wallet", "ball"}, {"bin", "bowl"})
    kept, why = g.sort(goal, "tidy the table")
    assert [r.obj for r in kept.relations] == ["ball"]
    assert "wallet" in why and "personal list" in why
    person = SimpleNamespace(eyes=SimpleNamespace(all=[("hand", None)]))
    kept, why = Guard(person).sort(goal, "tidy the table")
    assert kept is None and "will not move" in why
