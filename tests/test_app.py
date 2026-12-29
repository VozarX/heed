"""Row 2.9: the app's event flow with a fake table and a scripted model (no browser, no simulator, no network)."""
import json
import threading
import time

import pytest

from smartarm.app.events import EventBus, Scrubber
from smartarm.app.hooks import RecordingClient
from smartarm.app.runtime import AppRuntime, Busy, Stack
from smartarm.core import Executive, FailureCode, SkillResult
from smartarm.llm import StubClient
from smartarm.llm.scene import SceneDescription, Thing
from smartarm.session import Session


class Table:
    def __init__(self, hook=None):
        self.placed, self.held, self.hook, self.picks = {}, None, hook, 0

    def holds(self, rel):
        return (self.placed.get(rel.obj) == rel.to, 1.0)

    def skills(self):
        def pick(a):
            self.picks += 1
            if self.hook:
                self.hook(self.picks)
            self.held = a["object"]
            return SkillResult.ok("pick", a)

        def place(a):
            self.placed[self.held] = a["container"]
            return SkillResult.ok("place", a)

        return {"pick": pick, "place": place}

    def scene(self):
        things = [Thing(n, (0.2, 0.0)) for n in ("apple", "banana") if n not in self.placed]
        things += [Thing(n, None, c) for n, c in self.placed.items()]
        return SceneDescription(things, {"bowl": (0.2, 0.1), "bin": (0.2, -0.1)}, ("left_half",))


def r(goal, say="ok"):
    return json.dumps({"say": say, **goal})


APPLE = {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}]}
BOTH = {"goal": [{"rel": "inside", "obj": "apple", "to": "bowl"}, {"rel": "inside", "obj": "banana", "to": "bowl"}]}


def make_runtime(replies, hook=None, leftovers=None):
    t = Table(hook)
    client = StubClient(replies)
    sess = Session(client, Executive(t.skills(), t), t.scene, truth_fn=lambda g: {x.key(): t.holds(x)[0] for x in g.relations})
    rt = AppRuntime(lambda: Stack(session=sess, leftovers_fn=leftovers, info={"seed": 1}), bus=EventBus(scrub=Scrubber()))
    rt.start()
    assert rt.ready.wait(5), rt.error
    return rt, t, client


def wait_idle(rt, timeout=10):
    t0 = time.time()
    time.sleep(0.05)
    while rt.busy or not rt.jobs.empty():
        assert time.time() - t0 < timeout, "the worker did not finish"
        time.sleep(0.02)


def types(rt):
    return [e["type"] for e in rt.bus.snapshot()]


def test_one_command_publishes_the_whole_story_in_order():
    rt, t, _ = make_runtime([r(APPLE, "On it.")])
    rt.say("apple in the bowl")
    wait_idle(rt)
    ts = types(rt)
    order = [ts.index(x) for x in ("heard", "llm_call", "plan", "skill", "outcome")]
    assert order == sorted(order), ts
    ev = rt.bus.snapshot()
    skills = [e for e in ev if e["type"] == "skill"]
    assert [(s["name"], s["state"]) for s in skills] == [("pick", "start"), ("pick", "end"), ("place", "start"), ("place", "end")]
    assert [e["state"] for e in ev if e["type"] == "relation"][-1] == "met"
    out = [e for e in ev if e["type"] == "outcome"][-1]
    assert out["done"] and all(out["truth"].values()) and out["total_cost_usd"] >= 0
    plan = [e for e in ev if e["type"] == "plan"][0]
    assert plan["say"] == "On it." and plan["relations"][0]["key"].startswith("inside")
    assert t.placed == {"apple": "bowl"}
    rt.close()


def test_stop_ends_the_command_after_the_running_skill():
    holder = {}
    rt, t, _ = make_runtime([r(BOTH)], hook=lambda n: holder["rt"].request_stop() if n == 1 else None)
    holder["rt"] = rt
    rt.say("tidy")
    wait_idle(rt)
    assert t.picks == 1 and t.placed == {}, "the running pick finished, the next skill never started"
    out = [e for e in rt.bus.snapshot() if e["type"] == "outcome"][-1]
    assert out["stopped"] or out["reply"] == "Stopped."
    assert not rt.busy
    rt.say("apple in the bowl")                      # and the next command works
    wait_idle(rt)
    rt.close()


def test_approve_cancel_runs_nothing_and_run_runs_the_plan():
    rt, t, _ = make_runtime([r(APPLE)])
    rt.say("apple in the bowl", approve=True)
    t0 = time.time()
    while "plan" not in types(rt):
        assert time.time() - t0 < 5
        time.sleep(0.02)
    plan = [e for e in rt.bus.snapshot() if e["type"] == "plan"][0]
    assert plan["needs_approval"] and t.picks == 0
    time.sleep(0.1)
    rt.approve(False)
    wait_idle(rt)
    assert t.picks == 0 and [e for e in rt.bus.snapshot() if e["type"] == "outcome"][-1]["reply"] == "Okay, I will not do that."
    rt.say("apple in the bowl", approve=True)
    time.sleep(0.3)
    rt.approve(True)
    wait_idle(rt)
    assert t.placed == {"apple": "bowl"}
    rt.close()


def test_a_model_question_becomes_a_question_event_and_the_answer_goes_back_with_history():
    rt, t, client = make_runtime([json.dumps({"say": "Do you mean the apple?", "goal": []}), r(APPLE)])
    rt.say("do the fruit thing")
    wait_idle(rt)
    q = [e for e in rt.bus.snapshot() if e["type"] == "question"]
    assert q and q[0]["kind"] == "model" and q[0]["options"] == []
    rt.say("Yes, the apple")
    wait_idle(rt)
    assert t.placed == {"apple": "bowl"}
    sent = json.dumps(client.calls[-1]["messages"] if isinstance(client.calls[-1], dict) else client.calls[-1])
    assert "Do you mean the apple?" in sent, "the second call carries the first exchange"
    rt.close()


def test_tidy_it_runs_the_persons_goal_without_asking_the_model():
    rt, t, client = make_runtime([r(APPLE)])
    n = len(client.calls)
    rt.answer_tidy("banana", "bowl")
    wait_idle(rt)
    assert t.placed == {"banana": "bowl"} and len(client.calls) == n
    plan = [e for e in rt.bus.snapshot() if e["type"] == "plan"][0]
    assert plan["by"] == "you"
    rt.close()


def test_the_key_never_appears_in_events():
    secret = "sk-abcdef0123456789abcdef"
    rt, t, _ = make_runtime([r(APPLE, f"my key is {secret}")])
    rt.say("apple in the bowl")
    wait_idle(rt)
    assert secret not in json.dumps(rt.bus.snapshot())
    rt.close()


def test_a_crash_in_a_skill_ends_the_command_not_the_app():
    def boom(n):
        raise RuntimeError("motor on fire")
    rt, t, _ = make_runtime([r(APPLE)], hook=boom)
    rt.say("apple in the bowl")
    wait_idle(rt)
    ev = rt.bus.snapshot()
    assert any(e["type"] == "error" or (e["type"] == "outcome" and e.get("error")) or e["type"] == "outcome" for e in ev)
    assert not rt.busy
    rt.close()


def test_a_busy_app_refuses_a_second_command():
    from smartarm.app.runtime import Busy
    gate = threading.Event()
    rt, t, _ = make_runtime([r(APPLE)], hook=lambda n: gate.wait(5))
    rt.say("apple in the bowl")
    time.sleep(0.3)
    with pytest.raises(Busy):
        rt.say("again")
    gate.set()
    wait_idle(rt)
    rt.close()


def test_the_web_layer_round_trip():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from smartarm.app.server import create_app

    rt, t, _ = make_runtime([r(APPLE)])
    app = create_app(rt)
    with TestClient(app) as c:
        assert "HEED" in c.get("/").text
        assert c.get("/static/app.js").status_code == 200
        assert c.post("/api/say", json={"text": ""}).status_code == 400
        with c.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello" and hello["status"]["sim"] == "ready"
            assert c.post("/api/say", json={"text": "apple in the bowl", "approve": False}).json()["ok"]
            seen = []
            for _ in range(80):
                e = ws.receive_json()
                seen.append(e["type"])
                if e["type"] == "outcome":
                    break
            assert "plan" in seen and "skill" in seen and seen[-1] == "outcome"
        wait_idle(rt)
        assert c.get("/api/status").json()["busy"] is False
    rt.close()


def test_a_command_waits_for_a_yes_unless_told_otherwise_and_the_new_page_is_served():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from smartarm.app.server import create_app

    rt, t, _ = make_runtime([r(APPLE)])
    with TestClient(create_app(rt, page="web")) as c:
        page = c.get("/").text
        for f in ("/static/assets/app.js", "/static/assets/index.css"):
            assert f in page and c.get(f).status_code == 200
        assert c.post("/api/resume").status_code == 409, "nothing to carry on with"
        assert c.post("/api/views", json={"views": ["top"]}).json()["ok"]
        assert c.post("/api/say", json={"text": "apple in the bowl"}).json()["ok"]
        t0 = time.time()
        while "plan" not in types(rt):
            assert time.time() - t0 < 5
            time.sleep(0.02)
        time.sleep(0.2)
        assert t.picks == 0 and rt.busy
        assert c.post("/api/approve", json={"run": True}).json()["ok"]
        wait_idle(rt)
        assert t.placed == {"apple": "bowl"}
    rt.close()


def test_after_a_stop_the_plan_can_be_carried_on_without_asking_the_model_again():
    holder = {}
    rt, t, client = make_runtime([r(APPLE)], hook=lambda n: holder["rt"].request_stop() if n == 1 else None)
    holder["rt"] = rt
    rt.say("apple in the bowl")
    wait_idle(rt)
    assert t.placed == {}
    rt.resume()
    wait_idle(rt)
    assert t.placed == {"apple": "bowl"} and types(rt).count("llm_call") == 1
    assert [e for e in rt.bus.snapshot() if e["type"] == "plan"][-1]["resumed"]
    rt.home()
    wait_idle(rt)
    assert "rested" in types(rt)
    with pytest.raises(Busy):
        rt.resume()                                  # the plan was dropped
    rt.close()


def test_slow_drawing_gives_fewer_pictures_not_a_slower_arm():
    from types import SimpleNamespace
    from smartarm.app.hooks import FrameSampler

    arm = SimpleNamespace(world=SimpleNamespace(data=SimpleNamespace(time=0.0)))
    arm.wait = lambda s: setattr(arm.world.data, "time", arm.world.data.time + s)
    fs, n = FrameSampler(arm, EventBus(), None, min_wall_s=0.0), []

    def publish():
        n.append(arm.world.data.time)
        fs._last_sim, fs._cost = arm.world.data.time, 1.0       # a picture takes a whole second
    fs.publish = publish
    fs.attach()
    arm.wait(12.0)
    assert 8 <= len(n) <= 11, n


def test_recording_client_status_never_holds_the_key():
    bus = EventBus()
    rc = RecordingClient(StubClient([r(APPLE)]), bus)
    rc.chat([{"role": "system", "content": "x"}, {"role": "user", "content": "y"}])
    assert "sk-" not in json.dumps(rc.status())


def test_stop_interrupts_a_motion_in_progress_and_the_trip_home_still_runs():
    from types import SimpleNamespace
    from smartarm.app.hooks import FrameSampler, StopFlag
    from smartarm.session import Stopped

    class Arm:
        def __init__(self):
            self.world = SimpleNamespace(data=SimpleNamespace(time=0.0))

        def wait(self, s):
            self.world.data.time += s

    arm, stop = Arm(), StopFlag()
    fs = FrameSampler(arm, EventBus(), lambda: (None, None), stop=stop)
    fs.publish = lambda: stop.set() if arm.world.data.time > 1.0 and not fs._pressed else None      # Stop arrives one simulated second in
    fs._pressed = False
    fs.attach()
    with pytest.raises(Stopped):
        arm.wait(5.0)
    assert arm.world.data.time < 2.0, "the motion ended early, it did not run its 5 seconds"
    fs._pressed = True
    stop.clear()
    arm.wait(1.0)                                   # after the flag is cleared (what after_stop does) the arm can move again
