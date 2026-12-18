"""Row 2.7: the dialogue loop with a fake table and a scripted model (no simulator, no network)."""
import json

from smartarm.core import Executive, FailureCode, SkillResult
from smartarm.llm import StubClient
from smartarm.llm.scene import SceneDescription, Thing
from smartarm.session import MAX_TURNS, Session


class Table:
    def __init__(self, stuck=()):
        self.placed, self.stuck, self.held = {}, set(stuck), None

    def holds(self, rel):
        return (self.placed.get(rel.obj) == rel.to, 1.0)

    def skills(self):
        def pick(a):
            if a["object"] in self.stuck:
                return SkillResult.fail("pick", a, FailureCode.IK_UNREACHABLE, visual_diff="too far")
            self.held = a["object"]
            return SkillResult.ok("pick", a)

        def place(a):
            self.placed[self.held] = a["container"]
            return SkillResult.ok("place", a)

        return {"pick": pick, "place": place}


def scene_of(table):
    def fn():
        things = [Thing(n, (0.2, 0.0)) for n in ("apple", "banana") if n not in table.placed]
        things += [Thing(n, None, c) for n, c in table.placed.items()]
        return SceneDescription(things, {"bowl": (0.2, 0.1), "bin": (0.2, -0.1)}, ("left_half",))
    return fn


def r(goal, say="ok"):
    return json.dumps({"say": say, **goal})


APPLE = {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]}
BANANA = {"goal": [{"rel": "inside", "obj": "banana", "to": "bowl"}]}


def make(replies, stuck=()):
    t = Table(stuck)
    client = StubClient(replies)
    return Session(client, Executive(t.skills(), t), scene_of(t), truth_fn=lambda g: {x.key(): t.holds(x)[0] for x in g.relations}), client, t


def test_a_command_runs_and_reports():
    s, client, t = make([r(APPLE, "On it.")])
    out = s.say("apple in the bowl")
    assert out.done and out.reply == "Done." and t.placed == {"apple": "bowl"} and out.steps == 2 and all(out.truth.values())


def test_state_carries_over_and_the_second_scene_shows_it():
    s, client, t = make([r(APPLE), r(BANANA)])
    s.say("apple in the bowl")
    s.say("and the banana")
    assert t.placed == {"apple": "bowl", "banana": "bowl"}
    second_system = client.calls[1][0]["content"]
    assert "Container bowl" in second_system and "apple" in second_system.split("Container bowl")[1].splitlines()[0]
    roles = [m["role"] for m in client.calls[1]]
    assert roles == ["system", "user", "assistant", "user"]              # the first exchange is in the second prompt


def test_a_question_can_be_answered_with_yes():
    s, client, t = make([r({"goal": []}, "Did you mean put the apple in the bowl?"), r(APPLE, "Ok.")])
    q = s.say("I did a bowl")
    assert q.goal is None and q.reply.startswith("Did you mean") and t.placed == {}
    a = s.say("yes")
    assert a.done and t.placed == {"apple": "bowl"}
    last = client.calls[1]
    assert last[-1]["content"] == "yes" and "Did you mean" in last[-2]["content"]


def test_failure_gives_the_models_explanation():
    s, client, t = make([r(BANANA, "On it."), r({"goal": []}, "The banana is out of reach.")], stuck={"banana"})
    out = s.say("banana in the bowl")
    assert not out.done and out.reply == "The banana is out of reach." and out.replans == 1 and out.failures.count("IK_UNREACHABLE") >= 1
    assert out.truth == {"inside(banana, bowl)": False} or list(out.truth.values()) == [False]


def test_gives_up_politely_when_the_model_cannot_be_parsed():
    s, _, t = make(["not json at all"])
    out = s.say("do something")
    assert out.goal is None and out.reply.startswith("Sorry") and t.placed == {}


def test_history_is_capped():
    s, client, _ = make([r({"goal": []}, "?")])
    for i in range(MAX_TURNS + 4):
        s.say(f"sentence {i}")
    assert len(s.history) == 2 * MAX_TURNS and s.history[-2][1] == f"sentence {MAX_TURNS + 3}"


def test_cost_and_log_accumulate():
    s, _, _ = make([r(APPLE), r(BANANA)])
    s.say("a")
    s.say("b")
    assert len(s.log) == 2 and [o.sentence for o in s.log] == ["a", "b"]


def test_the_plan_is_said_before_the_arm_moves():
    s, _, t = make([r(APPLE, "I will put the apple in the bowl and leave the banana.")])
    heard = []
    s.on_say = lambda text: heard.append((text, dict(t.placed)))
    out = s.say("apple please")
    assert heard == [("I will put the apple in the bowl and leave the banana.", {})]      # nothing had moved yet
    assert out.plan_say.startswith("I will") and out.done


def test_no_plan_is_said_for_a_question():
    s, _, _ = make([r({"goal": []}, "Which one?")])
    heard = []
    s.on_say = heard.append
    s.say("put it away")
    assert heard == []
