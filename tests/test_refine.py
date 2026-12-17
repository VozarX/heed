"""1.7.2 SAM refinement of candidates. A stand-in backend (the sim's own masks under the prompt pixel) replaces SAM2 here;
the real model is run with `perception_eval --detector geometry --refine sam` on a machine that can download it."""
import numpy as np
import pytest
from scipy import ndimage

from smartarm.perception import SamRefiner, SimPromptSegmenter, TableDiscovery


class Fixed:
    """Backend that returns whatever masks it is told to, for the disagreement case."""
    def __init__(self, fn):
        self.fn = fn

    def segment_points(self, rgb, points, boxes=None):
        return self.fn(rgb, points, boxes)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def run(world, backend, seed=100, **kw):
    world.reset(seed)
    disc = TableDiscovery.from_world(world, refiner=SamRefiner(backend, **kw) if backend else None)
    return disc(world.render("overhead", depth=True)), world.render_masks("overhead")


def best(cands, truth):
    return {n: max(cands, key=lambda c: iou(c.mask, tm)) for n, tm in truth.items()}


def test_refined_masks_match_the_simulators_masks(world):
    for seed in (100, 101, 102):
        cands, truth = run(world, SimPromptSegmenter(world), seed)
        assert len(cands) == len(truth) and not any(c.ambiguous for c in cands)
        for n, c in best(cands, truth).items():
            assert iou(c.mask, truth[n]) > 0.9, (seed, n)


def test_loose_sam_masks_are_trimmed_to_what_stands_above_the_table(world):
    cands, truth = run(world, SimPromptSegmenter(world, grow=3))
    for n, c in best(cands, truth).items():
        assert iou(c.mask, truth[n]) > 0.8, n          # 3 px of bleed onto the table is cut by the height filter


def test_geometry_is_recomputed_from_the_refined_mask(world):
    cands, _ = run(world, SimPromptSegmenter(world, grow=3))
    for c in cands:
        assert len(c.points) == c.mask.sum()                 # points, centroid and top come from the new mask
        assert (c.points[:, 2] > 0.003 - 1e-9).all()         # the bled-in table pixels are gone
        assert np.allclose(c.points.mean(axis=0), c.centroid)


def test_disagreeing_sam_keeps_the_depth_mask_and_flags_it(world):
    empty = Fixed(lambda rgb, pts, boxes: [np.zeros(rgb.shape[:2], bool) for _ in pts])
    cands, _ = run(world, empty)
    plain, _ = run(world, None)
    assert cands and all(c.ambiguous for c in cands)
    assert [c.mask.sum() for c in cands] == [c.mask.sum() for c in plain]


def test_two_touching_blocks_are_flagged_not_merged_silently(world):
    world.reset(100)
    for n in ("apple", "orange", "banana", "purple_block"):
        world.put_object(n, 0.30 + 0.05 * ["apple", "orange", "banana", "purple_block"].index(n), 0.20, None, 0.0)
    world.put_object("blue_block", 0.22, -0.02, None, 0.0)
    world.put_object("green_block", 0.22, -0.02 + 0.0301, None, 0.0)       # side by side, 0.1 mm gap
    frame = world.render("overhead", depth=True)
    plain = TableDiscovery.from_world(world)(frame)
    merged = [c for c in plain if abs(c.centroid[0] - 0.22) < 0.02 and abs(c.centroid[1] - 0.0) < 0.03]
    assert len(merged) == 1 and merged[0].width > 0.028 and merged[0].length > 0.05, "layout did not produce one merged cluster"
    cands = TableDiscovery.from_world(world, refiner=SamRefiner(SimPromptSegmenter(world)))(frame)
    pair = [c for c in cands if abs(c.centroid[0] - 0.22) < 0.02 and abs(c.centroid[1] - 0.0) < 0.03]
    assert len(pair) == 1 and pair[0].ambiguous


class MergingSam:
    """A SAM that, given a box, returns everything inside it as one mask (a typical failure on touching objects) but answers
    single points correctly - so only the end-point probes can reveal that the cluster is two objects."""
    def __init__(self, world):
        self.oracle, self.world = SimPromptSegmenter(world), world

    def segment_points(self, rgb, points, boxes=None):
        if boxes is None:
            return self.oracle.segment_points(rgb, points)
        masks = list(self.world.render_masks("overhead").values())
        out = []
        for x0, y0, x1, y1 in boxes:
            box = np.zeros(rgb.shape[:2], bool)
            box[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
            out.append(np.any([m for m in masks if (m & box).sum() > 0.5 * m.sum()] or [box & False], axis=0))
        return out


def test_split_probes_catch_merged_masks_that_agree_with_depth(world):
    world.reset(100)
    for i, n in enumerate(("apple", "orange", "banana", "purple_block")):
        world.put_object(n, 0.30 + 0.05 * i, 0.20, None, 0.0)
    world.put_object("blue_block", 0.22, -0.02, None, 0.0)
    world.put_object("green_block", 0.22, -0.02 + 0.0301, None, 0.0)
    frame = world.render("overhead", depth=True)
    cands = TableDiscovery.from_world(world, refiner=SamRefiner(MergingSam(world)))(frame)
    pair = [c for c in cands if abs(c.centroid[0] - 0.22) < 0.02 and abs(c.centroid[1] - 0.0) < 0.03]
    assert len(pair) == 1 and pair[0].ambiguous
    assert sum(c.ambiguous for c in cands) == 1            # the single objects are not flagged by the probes


def test_a_single_long_object_is_not_called_a_split(world):
    cands, truth = run(world, SimPromptSegmenter(world))
    assert not best(cands, truth)["banana"].ambiguous


def test_clusters_wider_than_the_jaws_are_flagged(world):
    cands, truth = run(world, SimPromptSegmenter(world), max_width=0.035)    # blocks are 30 mm, the fruit 45-50 mm
    flagged = {n: c.ambiguous for n, c in best(cands, truth).items()}
    assert flagged["apple"] and flagged["orange"] and not flagged["blue_block"]    # (a curved banana reads wide too: PCA width)


class OneOfTwo:
    """A SAM that answers a box over a touching pair with one block plus a scatter of the other (IoU about 0.6 with the pair: it passes an
    IoU-only test but misses 40% of the cluster), and single points correctly."""
    def __init__(self, world):
        self.oracle, self.world = SimPromptSegmenter(world), world

    def segment_points(self, rgb, points, boxes=None):
        if boxes is None:
            return self.oracle.segment_points(rgb, points)
        allm = np.any(list(self.world.render_masks("overhead").values()), axis=0)
        rr, cc = np.mgrid[0:allm.shape[0], 0:allm.shape[1]]
        out = []
        for m in self.oracle.segment_points(rgb, points):
            out.append(m | (allm & ~m & ((rr + cc) % 4 == 0)))
        return out


def test_a_sam_mask_that_is_only_half_the_cluster_is_not_trusted(world):
    world.reset(100)
    for i, n in enumerate(("apple", "orange", "banana", "purple_block")):
        world.put_object(n, 1.0 + 0.3 * i, 1.0, -0.2, 0.0)
    world.put_object("blue_block", 0.22, -0.02, None, 0.0)
    world.put_object("green_block", 0.22, -0.02 + 0.0301, None, 0.0)
    frame = world.render("overhead", depth=True)
    cands = TableDiscovery.from_world(world, refiner=SamRefiner(OneOfTwo(world)))(frame)
    assert len(cands) == 1                      # the second block was not lost
    c = cands[0]
    assert c.ambiguous and c.parts is not None and len(c.parts) == 2
    assert c.mask.sum() > 1300                  # still the whole pair (two blocks of ~700 px), not a single block


class RealisticSam:
    """What SAM2 really does on touching blocks (logged on the laptop): the single best mask for a point is the whole pair (score ~0.9),
    the single block is only one of three alternatives (score ~0.5), plus a scene-sized one. Boxes are answered correctly."""
    def __init__(self, world, whole_only=False, halve_singles=False):
        self.oracle, self.world, self.whole_only, self.halve = SimPromptSegmenter(world), world, whole_only, halve_singles

    def segment_points(self, rgb, points, boxes=None):
        return [self._whole(rgb, x, y)[1] for x, y in points]       # point alone or box + point: the whole cluster, as real SAM does

    def _whole(self, rgb, x, y):
        truth = self.world.render_masks("overhead")
        hit = [m for m in truth.values() if m[y, x]]
        own = hit[0] if hit else np.zeros(rgb.shape[:2], bool)
        whole = own.copy()
        for m in truth.values():                                  # everything touching the object it sits in
            if (m & ndimage.binary_dilation(own, iterations=3)).any():
                whole |= m
        return own, whole

    def segment_options(self, rgb, points):
        out = []
        for x, y in points:
            own, whole = self._whole(rgb, x, y)
            scene = np.ones(rgb.shape[:2], bool)
            part = whole if self.whole_only else own
            if self.halve and own.sum() == whole.sum() and own.any():       # a lone object: SAM offers a lit and a shaded half
                ys, xs = np.nonzero(own)
                d = np.array([x - xs.mean(), y - ys.mean()], float)
                d = d / max(np.linalg.norm(d), 1e-6)
                gy, gx = np.mgrid[0:own.shape[0], 0:own.shape[1]]
                part = own & (((gx - xs.mean()) * d[0] + (gy - ys.mean()) * d[1]) > 0)
            opts = [scene, part, whole]
            out.append((np.array(opts), np.array([0.1, 0.5, 0.95])))
        return out


def test_probes_use_sams_part_sized_alternatives_not_its_best_mask(world):
    world.reset(100)
    for i, n in enumerate(("apple", "orange", "banana", "purple_block")):
        world.put_object(n, 1.0 + 0.3 * i, 1.0, -0.2, 0.0)
    world.put_object("blue_block", 0.22, -0.02, None, 0.0)
    world.put_object("green_block", 0.22, -0.02 + 0.0301, None, 0.0)
    frame = world.render("overhead", depth=True)
    cands = TableDiscovery.from_world(world, refiner=SamRefiner(RealisticSam(world)))(frame)
    pair = [c for c in cands if abs(c.centroid[0] - 0.22) < 0.02 and abs(c.centroid[1] - 0.0) < 0.03]
    assert len(pair) == 1 and pair[0].ambiguous and pair[0].parts is not None
    assert sum(c.ambiguous for c in cands) == 1


def test_a_sam_with_no_part_alternative_flags_nothing(world):
    world.reset(100)
    for i, n in enumerate(("apple", "orange", "banana", "purple_block")):
        world.put_object(n, 1.0 + 0.3 * i, 1.0, -0.2, 0.0)
    world.put_object("blue_block", 0.22, -0.02, None, 0.0)
    world.put_object("green_block", 0.22, -0.02 + 0.0301, None, 0.0)
    frame = world.render("overhead", depth=True)
    cands = TableDiscovery.from_world(world, refiner=SamRefiner(RealisticSam(world, whole_only=True)))(frame)
    assert not any(c.ambiguous for c in cands)              # documents the limit: no alternative, no way to see the pair



def test_a_lone_sphere_cut_in_two_by_sam_is_not_a_pair(world):
    world.reset(100)
    for i, n in enumerate(("orange", "banana", "purple_block", "blue_block", "green_block")):
        world.put_object(n, 1.0 + 0.3 * i, 1.0, -0.2, 0.0)
    world.put_object("apple", 0.22, 0.0, None, 0.0)
    frame = world.render("overhead", depth=True)
    cands = TableDiscovery.from_world(world, refiner=SamRefiner(RealisticSam(world, halve_singles=True)))(frame)
    assert len(cands) == 1 and not cands[0].ambiguous
    cands = TableDiscovery.from_world(world, refiner=SamRefiner(RealisticSam(world, halve_singles=True), min_split_aspect=0.0))(frame)
    assert cands[0].ambiguous                                  # without the shape rule the halves would flag it
