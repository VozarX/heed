"""Rows 2.3 and 2.4: scene description, parser and repair loop, against a scripted model (no network)."""
import json

import pytest

from smartarm.core import GoalGraph
from smartarm.llm import StubClient
from smartarm.llm.client import LLMError
from smartarm.llm.planner import Planner, extract_json, system_prompt
from smartarm.llm.scene import SceneDescription, Thing
from smartarm.sim.world import SimWorld
from smartarm.tasks import ORDER, TASKS, parse_goal


@pytest.fixture(scope="module")
def world():
    return SimWorld()


def hero(world, seed=3):
    world.reset(seed)
    return SceneDescription.from_truth(world, fixtures=("drawer",), extra=("cup",))


def reply(goal, say="ok", **kw):
    return json.dumps({"say": say, **goal, **kw})


TIDY = {"version": 2, "goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}, {"rel": "inside", "obj": "blue_block", "to": "bin"}]}


def test_scene_text_names_everything(world):
    s = hero(world)
    t = s.text()
    assert "apple" in t and "Container bowl" in t and "Container bin" in t and "empty" in t
    assert "left_half" in t and "drawer" in t
    assert {"apple", "orange", "banana", "blue_block", "cup"} <= s.objects
    assert set(s.containers) == {"bowl", "bin"}


def test_scene_marks_objects_already_in_a_container(world):
    world.reset(3)
    world.put_object("apple", *world.containers["bowl"]["center"], z=world.containers["bowl"]["floor_z"] + 0.03)
    world.step(0.6)
    s = SceneDescription.from_truth(world)
    apple = next(t for t in s.things if t.name == "apple")
    assert apple.inside == "bowl" and "Container bowl" in s.text()
    assert "apple (" not in s.text()          # it is listed inside the bowl, not on the table


def test_scene_counts_unknown_objects_without_naming_them():
    s = SceneDescription([Thing("apple", (0.2, 0.1))], {"bowl": (0.2, -0.1)}, ("left_half",), (), unknown=2)
    assert "2" in s.text() and "cannot be used" in s.text()
    assert s.objects == {"apple"}


def test_prompt_has_relations_and_scene(world):
    p = system_prompt(hero(world))
    assert "mishearing" in p and "EVERY" in p and "back where it was" in p and "BEFORE the arm moves" in p
    assert '"inside"' in p and '"aligned"' in p and "Container bowl" in p and "json" in p.lower()


def test_extract_json_accepts_fences_and_chatter():
    d = {"a": 1}
    assert extract_json(json.dumps(d)) == d
    assert extract_json("```json\n" + json.dumps(d) + "\n```") == d
    assert extract_json("Sure! Here you go: " + json.dumps(d) + " Hope that helps {x}") == d
    assert extract_json('{"s": "a } brace in a string", "n": {"k": 2}}') == {"s": "a } brace in a string", "n": {"k": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")
    with pytest.raises(ValueError):
        extract_json("[1, 2]")


def test_valid_reply_gives_a_goal(world):
    c = StubClient(reply(TIDY, "Tidying."))
    p = Planner(c).plan("tidy the table", hero(world))
    assert p.ok and p.attempts == 1 and p.say == "Tidying." and len(p.goal.relations) == 2
    assert c.calls[0][0]["role"] == "system" and c.calls[0][-1] == {"role": "user", "content": "tidy the table"}


def test_fenced_reply_is_accepted(world):
    p = Planner(StubClient("Here:\n```json\n" + reply(TIDY) + "\n```")).plan("tidy", hero(world))
    assert p.ok


def test_all_problems_come_back_in_one_repair_message(world):
    bad = {"version": 2, "goal": [{"rel": "inside", "obj": "pear", "to": "bowl"}, {"rel": "inside", "obj": "apple", "to": "tray"},
                                  {"rel": "in_region", "obj": "apple", "to": "left_half", "extra": 1}]}
    c = StubClient([reply(bad), reply(TIDY)])
    p = Planner(c).plan("tidy", hero(world))
    assert p.ok and p.attempts == 2
    msg = c.calls[1][-1]["content"]
    assert c.calls[1][-2]["role"] == "assistant"
    assert "item 0" in msg and "item 1" in msg and "item 2" in msg and "pear" in msg and "tray" in msg


def test_not_json_is_repaired(world):
    c = StubClient(["I would put the apple in the bowl.", reply(TIDY)])
    p = Planner(c).plan("tidy", hero(world))
    assert p.ok and p.attempts == 2 and "not valid JSON" in c.calls[1][-1]["content"]


def test_gives_up_after_the_repair_budget(world):
    c = StubClient(reply({"goal": [{"rel": "inside", "obj": "pear", "to": "bowl"}]}))
    p = Planner(c, repairs=2).plan("tidy", hero(world))
    assert p.goal is None and not p.ok and p.attempts == 3 and p.problems and len(c.calls) == 3


def test_empty_goal_is_a_question_not_an_error(world):
    p = Planner(StubClient(reply({"goal": []}, "Which fruit do you mean?"))).plan("put it away", hero(world))
    assert p.goal is None and p.problems == [] and p.attempts == 1 and "Which" in p.say


def test_history_is_sent_before_the_request(world):
    c = StubClient(reply(TIDY))
    Planner(c).plan("and the apple too", hero(world), history=[("user", "blocks in the bin"), ("assistant", "done")])
    roles = [m["role"] for m in c.calls[0]]
    assert roles == ["system", "user", "assistant", "user"]


def test_stacking_goal_keeps_its_order(world):
    g = {"version": 2, "goal": [{"rel": "on", "obj": "green_block", "to": "blue_block"}, {"rel": "on", "obj": "purple_block", "to": "green_block"}],
         "order": [[0, 1]]}
    p = Planner(StubClient(reply(g))).plan("stack the blocks", hero(world))
    assert p.ok and p.goal.order == [[0, 1]] or list(map(list, p.goal.order)) == [[0, 1]]


def test_a_later_skill_is_still_a_valid_goal(world):
    g = {"version": 2, "goal": [{"rel": "poured_into", "obj": "cup", "to": "bowl"}]}
    assert Planner(StubClient(reply(g, "I may not be able to pour yet."))).plan("pour the cup", hero(world)).ok


def test_cost_and_tokens_add_up_over_repairs(world):
    from smartarm.llm.client import Reply

    class Priced(StubClient):
        def chat(self, *a, **k):
            r = super().chat(*a, **k)
            return Reply(text=r.text, prompt_tokens=100, completion_tokens=20, seconds=0.5, cost_usd=0.001)

    p = Planner(Priced(["nope", reply(TIDY)])).plan("tidy", hero(world))
    assert p.attempts == 2 and p.prompt_tokens == 200 and p.completion_tokens == 40 and abs(p.cost_usd - 0.002) < 1e-9


def test_model_errors_propagate(world):
    with pytest.raises(LLMError):
        Planner(StubClient(LLMError("down", 503))).plan("tidy", hero(world))


@pytest.mark.parametrize("tid", ORDER)
def test_every_s8_hand_goal_passes_as_a_model_reply(tid, world):
    """The hand-written goals are what the model should write: they must validate against the scene the planner is shown."""
    task = TASKS[tid]
    if task.novel:
        from smartarm.sim.novel import novel_config
        w = SimWorld(novel_config())
    else:
        w = world
    w.reset(5, list(task.names) if task.names else None)
    scene = SceneDescription.from_truth(w, names=task.names, flat=task.flat, fixtures=("drawer",), extra=("cup",))
    hand = parse_goal(task, w)
    p = Planner(StubClient(reply(hand.to_dict()))).plan(task.text, scene)
    assert p.ok and p.attempts == 1
    assert isinstance(p.goal, GoalGraph) and len(p.goal.relations) == len(hand.relations)


def test_prompt_marks_only_the_relations_without_skills(world):
    p = system_prompt(hero(world))
    lines = {l.split('"')[1]: l for l in p.splitlines() if l.startswith('- "') and "(" in l}
    for rel in ("inside", "on", "in_region", "aligned"):
        assert "no skill for this yet" not in lines[rel], rel
    for rel in ("state", "poured_into"):
        assert "no skill for this yet" in lines[rel], rel
    assert "out of a container" in p
