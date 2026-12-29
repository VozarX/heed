"""The vision model finds, SAM 2 traces (perception/eyes.py), and one outline is one object (outlines.join_instances)."""
import json

import numpy as np

from smartarm.llm.client import StubClient
from smartarm.perception.eyes import Eyes, boxes_from
from smartarm.perception.outlines import join_instances
from smartarm.skills.depth_grasp import CheckedPick

H, W = 480, 640


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


class Tracer:
    """Fills the box; the first one runs out over the whole table."""

    def __init__(self, leak=False):
        self.leak, self.asked = leak, []

    def segment(self, rgb, boxes):
        self.asked.append(list(boxes))
        return [np.ones((H, W), bool) if self.leak and i == 0 else box(*(int(v) for v in b)) for i, b in enumerate(boxes)]


def answer(*boxes):
    return json.dumps({"objects": [{"name": f"thing {i}", "box": b} for i, b in enumerate(boxes)]})


RGB, FLAT, NONE = np.zeros((H, W, 3), np.uint8), np.zeros((H, W)), np.zeros((H, W), bool)


def test_boxes_are_read_in_pixels_and_nonsense_is_left_out():
    text = "Here you are: " + json.dumps({"objects": [{"name": "mug", "box": [100, 200, 300, 400]}, {"name": "x", "box": [1, 2]}, "y", {"box": [5, 5, 5, 5]}, {"name": "edge", "box": [900, 900, 1100, 1100]}]})
    assert boxes_from(text, W, H) == [("mug", (64.0, 96.0, 192.0, 192.0)), ("edge", (576.0, 432.0, 640.0, 480.0))]
    assert boxes_from("no", W, H) == boxes_from("[1]", W, H) == boxes_from('{"objects": 3}', W, H) == []


def test_it_asks_once_more_when_the_answer_cannot_be_read_and_then_gives_up():
    c = StubClient(["sorry", answer([100, 100, 200, 200])])
    assert len(Eyes(c, Tracer())(RGB, FLAT, NONE)) == 1 and len(c.calls) == 2
    c, t = StubClient("sorry"), Tracer()
    e = Eyes(c, t)
    assert e(RGB, FLAT, NONE) == [] and len(c.calls) == 2 and t.asked == [] and e.log[0]["boxes"] == 0


def test_a_tracer_that_runs_out_is_cut_back_and_doubles_and_containers_are_dropped():
    e = Eyes(StubClient(answer([100, 100, 200, 200], [500, 500, 600, 600], [501, 500, 600, 601], [800, 100, 900, 200])), Tracer(leak=True))
    masks = e(RGB, FLAT, box(500, 40, 600, 110))              # the last box is the bowl
    assert len(masks) == 2 and masks[0].sum() < 2.2 * 64 * 48
    assert [n for n, _, _ in e.named] == ["thing 0", "thing 1"]


def test_touching_objects_stay_two_and_what_the_model_missed_is_still_an_object():
    a, b, lone = box(100, 100, 140, 140), box(140, 100, 180, 140), box(400, 300, 430, 330)
    got = join_instances([a | b, lone], [a, b], 8)
    assert sorted(int(m.sum()) for m, _ in got) == [900, 1600, 1600] and not (got[0][0] & got[1][0]).any()
    assert sum(s == {"depth"} for _, s in got) == 1
    assert len(join_instances([lone], [], 8)) == 1 and join_instances([], [], 8) == []


def test_the_smear_of_an_outlined_object_is_not_a_second_one_and_small_things_are_cut_out_of_what_they_lie_on():
    plate, cherry = box(100, 100, 200, 200), box(140, 140, 150, 150)
    got = join_instances([box(94, 94, 206, 206)], [plate, cherry], 8, halo_px=10)
    assert sorted(int(m.sum()) for m, _ in got) == [100, 100 * 100 - 100]


def test_a_flat_thing_that_was_taken_away_no_longer_looks_the_same():
    m = box(10, 10, 40, 40)
    before = RGB.copy()
    before[m] = (200, 30, 30)
    assert CheckedPick.looks_same(before, before, m) == 1.0 and CheckedPick.looks_same(before, RGB, m) == 0.0
