import numpy as np
import pytest

from smartarm.perception import OpenVocabDetector, PerceptionLocator
from smartarm.perception.openvocab import iou
from smartarm.skills import GroundTruthLocator


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


class FakeBackend:
    """Stands in for OWLv2 + SAM2. Real objects get boxes from the simulator's masks and FAINT logits (as OWLv2 gives small cubes:
    own name -6, others -9), plus the junk a real detector produces. Logits are raw, only their comparison is meaningful."""

    def __init__(self, world, junk=True, drop=()):
        self.world, self.junk, self.drop = world, junk, set(drop)
        self.queries_seen: list[str] = []

    def candidates(self, rgb, queries):
        self.queries_seen = list(queries)
        masks = self.world.render_masks("overhead")
        names = list(self.world.object_cfg)
        boxes, obj, logits = [], [], []

        def add(box, o, row):
            boxes.append(box), obj.append(o), logits.append(row)

        for i, n in enumerate(names):
            if n in self.drop:
                continue
            row = np.full(len(names), -9.0)
            row[i] = -6.0
            add(bbox(masks[n]), 2.0, row)
        if self.junk:
            blue = names.index("blue_block")
            decoy = np.full(len(names), -9.0)
            decoy[blue] = -2.0                                                   # the bin: LOUDER for "blue" than the real cube
            decoy[names.index("green_block")] = -2.5                             # ...but nearly as loud for "green": a poor match
            add((150.0, 225.0, 245.0, 330.0), 5.0, decoy)                        # 95x105 px: too big for an object
            add((10.0, 10.0, 600.0, 400.0), 9.0, np.full(len(names), 4.0))       # the table
            a = bbox(masks["apple"])
            add((a[0] + 1, a[1], a[2] + 1, a[3]), 1.0, np.full(len(names), -3.0))  # duplicate of the apple's box, wrong shares
            add((300.0, 20.0, 330.0, 50.0), 3.0, np.full(len(names), -5.0))        # object-sized junk, no preference at all
        return boxes, np.array(obj), np.array(logits)

    def segment(self, rgb, boxes):
        masks = self.world.render_masks("overhead")
        return [next((m for m in masks.values() if m.any() and bbox(m) == b), np.zeros_like(rgb[..., 0], bool)) for b in boxes]


def test_faint_scores_still_find_everything_and_junk_is_ignored(world):
    world.reset(100)
    be = FakeBackend(world)
    det = OpenVocabDetector(list(world.object_cfg), backend=be)
    got = det.detect(world.render("overhead", depth=True), list(world.object_cfg))
    assert "a photo of a blue block" in be.queries_seen and len(be.queries_seen) == len(world.object_cfg)
    truth = world.render_masks("overhead")
    for n in world.object_cfg:
        assert got[n] is not None and (got[n] & truth[n]).sum() / truth[n].sum() > 0.99, n


def test_a_louder_decoy_does_not_take_a_name_from_the_real_object(world):
    """The bin scores higher than the cube for 'blue block' (as in the first real run after the lighting fix); the cube is still
    the better match relative to its other names, and the bin is also too big to be an object."""
    world.reset(100)
    det = OpenVocabDetector(list(world.object_cfg), backend=FakeBackend(world))
    taken = det.assign(world.render("overhead").rgb)
    masks = world.render_masks("overhead")
    from smartarm.perception.openvocab import iou as _iou
    assert _iou(taken["blue_block"][1], bbox(masks["blue_block"])) > 0.9
    # same trap, small enough to pass the size filter: the assignment itself must prefer the real cube
    det2 = OpenVocabDetector(list(world.object_cfg), backend=FakeBackend(world), max_box_area_frac=0.5)
    taken2 = det2.assign(world.render("overhead").rgb)
    assert _iou(taken2["blue_block"][1], bbox(masks["blue_block"])) > 0.9 or "blue_block" not in taken2


def test_each_box_serves_one_name_and_duplicates_are_merged(world):
    world.reset(100)
    det = OpenVocabDetector(list(world.object_cfg), backend=FakeBackend(world))
    taken = det.assign(world.render("overhead").rgb)
    boxes = list(taken.values())
    assert len(taken) == len(world.object_cfg)
    assert all(iou(a[1], b[1]) < 0.4 for i, a in enumerate(boxes) for b in boxes[i + 1:])
    assert len(det.last_table) == len(world.object_cfg) + 1        # the six objects plus the object-sized junk box


def test_a_missing_object_stays_missing_instead_of_taking_junk(world):
    world.reset(100)
    det = OpenVocabDetector(list(world.object_cfg), backend=FakeBackend(world, drop=("banana",)))
    got = det.detect(world.render("overhead", depth=True), ["banana", "apple"])
    assert got["banana"] is None and got["apple"] is not None     # the no-preference junk box was not handed to the banana


def test_nothing_found_gives_none_not_a_guess(world):
    class Empty:
        def candidates(self, rgb, queries): return [], np.zeros(0), np.zeros((0, len(queries)))
        def segment(self, rgb, boxes): return []
    world.reset(100)
    det = OpenVocabDetector(list(world.object_cfg), backend=Empty())
    assert det.detect(world.render("overhead", depth=True), ["apple"]) == {"apple": None}


def test_full_pipeline_through_the_detector_plumbing(world):
    world.reset(101)
    pl = PerceptionLocator(world, OpenVocabDetector(list(world.object_cfg), backend=FakeBackend(world)))
    gt = GroundTruthLocator(world)
    for n in world.object_cfg:
        assert np.linalg.norm(pl(n).position[:2] - gt(n).position[:2]) < 0.004, n


def test_hf_backend_import_fails_clearly_without_torch(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError):
        OpenVocabDetector(["apple"])
