"""1.7.4 naming: a label decides the destination and whether to touch, never whether the object is on the table."""
from types import SimpleNamespace

import dataclasses

import numpy as np
import pytest

from smartarm.config import load_config
from smartarm.core import GoalGraph
from smartarm.core.goal import GoalError
from smartarm.perception import CandidateNamer, ColourBackend, LabelSet, tidy_goal
from smartarm.perception.discovery import Candidate
from smartarm.perception.naming import crop_candidate

CFG = load_config()
LSG = LabelSet.from_config(CFG)       # with the 1.7.7 tidy rule (tau, margin, geometry gate) from configs/default.yaml
LS = dataclasses.replace(LSG, tau_bowl=0.0, tau_bin=0.0, margin=0.0, size_priors=None)    # naming semantics alone


class Scripted:
    """Backend that returns prepared logits, one row per crop, in candidate order. `rows` maps label -> logit per candidate."""
    def __init__(self, names, rows):
        self.names, self.rows = names, rows

    def score_crops(self, crops, queries):
        assert len(crops) == len(self.rows)
        z = np.full((len(crops), len(queries)), -8.0)
        for i, row in enumerate(self.rows):
            for label, v in row.items():
                z[i, self.names.index(label)] = v
        return z


def cand(i=0, length=0.03, width=0.03):
    m = np.zeros((60, 80), bool)
    m[10 + 5 * i:25 + 5 * i, 20:40] = True
    return Candidate(id=f"c{i}", mask=m, points=np.zeros((int(m.sum()), 3)), centroid=np.zeros(3), top_z=0.03, yaw=0.0,
                     length=length, width=width, sources={"depth"})


def frame():
    return SimpleNamespace(rgb=np.full((60, 80, 3), 200, np.uint8))


def name(rows, n=None, labels=None):
    labels = labels or LS
    cands = [cand(i) for i in range(len(rows))]
    CandidateNamer(labels, Scripted(labels.labels, rows))(frame(), cands)
    return cands


def with_policy(policy, **kw):
    return dataclasses.replace(LS, unknown_policy=policy, **kw)


def test_labels_cover_objects_categories_and_do_not_touch():
    assert LS.labels[:6] == ["apple", "orange", "banana", "blue_block", "green_block", "purple_block"]
    assert {"fruit", "paper", "phone", "keys", "wallet"} <= set(LS.labels)
    assert LS.query("blue_block") == "a photo of a blue block" and LS.query("paper").endswith("sheet of paper")


def test_known_object_gets_its_name_and_its_configured_destination():
    (c,) = name([{"apple": 6.0, "fruit": 3.0}])
    assert c.label == "apple" and c.destination == "bowl" and c.touch and c.label_score > 0.8


def test_a_category_label_sends_a_novel_object_to_the_categorys_container():
    a, b = name([{"paper": 5.0}, {"fruit": 5.0}])
    assert (a.label, a.destination) == ("paper", "bin") and (b.label, b.destination) == ("fruit", "bowl")


def test_nothing_fits_means_unknown_and_unknown_is_asked_about_not_binned():
    (c,) = name([{}])                       # flat logits: every label gets the same small share
    assert c.label == "unknown" and c.action == "ask" and c.destination is None and not c.touch


def test_the_unknown_policy_can_be_leave_or_bin():
    (c,) = name([{}], labels=with_policy("leave"))
    assert c.action == "leave" and not c.touch and c.destination is None
    (c,) = name([{}], labels=with_policy("bin"))
    assert c.action == "tidy" and c.touch and c.destination == "bin"
    with pytest.raises(ValueError):
        LabelSet.from_config({**CFG, "naming": {**CFG["naming"], "unknown_policy": "dump"}})


def test_a_personal_item_with_a_modest_share_beats_a_stronger_tidy_label():
    # blue_block leads (share about 0.5) but the phone has about 0.2: a false leave is cheap, a phone in the bin is not
    (c,) = name([{"blue_block": 3.0, "phone": 2.1}])
    assert c.label == "phone" and c.action == "leave" and not c.touch and c.destination is None
    (c,) = name([{"blue_block": 3.0, "phone": 0.0}])                      # phone far behind: the block is tidied
    assert c.label == "blue_block" and c.action == "tidy" and c.destination == "bin"


def test_all_five_personal_items_are_left_alone():
    assert set(LS.personal_items) == {"phone", "keys", "wallet", "glasses", "earbuds_case"}
    for item in LS.personal_items:
        (c,) = name([{item: 6.0}])
        assert c.label == item and c.action == "leave" and not c.touch


def test_the_old_do_not_touch_key_still_loads():
    old = {**CFG, "naming": {k: v for k, v in CFG["naming"].items() if k != "personal_items"} | {"do_not_touch": ["phone"]}}
    assert LabelSet.from_config(old).personal_items == ("phone",)


def test_do_not_touch_items_are_named_but_left_alone():
    (c,) = name([{"phone": 7.0}])
    assert c.label == "phone" and c.destination is None and not c.touch


def test_two_candidates_cannot_both_be_the_apple():
    a, b = name([{"apple": 6.0, "orange": 2.0}, {"apple": 5.0, "orange": 4.6}])
    assert a.label == "apple" and b.label == "orange"          # the weaker claim on 'apple' gets its next best label


def test_a_category_can_be_given_to_several_candidates():
    cs = name([{"block": 6.0}, {"block": 6.0}, {"block": 6.0}])
    assert [c.label for c in cs] == ["block"] * 3


def test_shares_are_kept_for_debugging_and_sum_to_one():
    (c,) = name([{"apple": 3.0}])
    assert abs(sum(c.shares.values()) - 1.0) < 1e-9 and max(c.shares, key=c.shares.get) == "apple"


def test_min_share_is_read_from_the_config_and_can_be_raised():
    assert LS.min_share == 0.3
    c = cand()
    CandidateNamer(LS, Scripted(LS.labels, [{"apple": 2.0, "orange": 1.5}]), min_share=0.9)(frame(), [c])
    assert c.label == "unknown"


def test_crop_has_a_20_percent_margin_and_a_grey_background():
    rgb = np.full((60, 80, 3), 200, np.uint8)
    m = np.zeros((60, 80), bool)
    m[20:40, 30:50] = True                          # 20 x 20
    crop = crop_candidate(rgb, m, margin=0.2, dilate=0)
    assert crop.shape == (28, 28, 3)                # 20 + 2 * 4
    assert (crop[4:24, 4:24] == 200).all() and (crop[0, 0] == 128).all()


def test_crop_stays_inside_the_image():
    rgb = np.full((60, 80, 3), 7, np.uint8)
    m = np.zeros((60, 80), bool)
    m[0:10, 0:10] = True
    assert crop_candidate(rgb, m).shape[:2] == (12, 12)


def test_tidy_goal_includes_everything_touchable_and_skips_the_rest():
    t = lambda i, d, touch=True: SimpleNamespace(id=i, destination=d, touch=touch)
    g = tidy_goal([t("apple", "bowl"), t("unknown_1", "bin"), t("phone_1", None, False)], {"bowl", "bin"})
    assert isinstance(g, GoalGraph)
    assert {(r.obj, r.to) for r in g.relations} == {("apple", "bowl"), ("unknown_1", "bin")}


def test_colour_backend_names_a_crop_by_its_colour_alone():
    be = ColourBackend.from_config(CFG, LS)
    blue = np.full((20, 20, 3), (38, 89, 217), np.uint8)
    z = be.score_crops([blue], [LS.query(n) for n in LS.labels])
    assert LS.labels[int(np.argmax(z[0]))] == "blue_block"
    assert z[0, LS.labels.index("fruit")] < -40       # categories have no colour: it never claims them


# ---- with the simulator (needs the scene assets) ---------------------------------------------------------------
from smartarm.perception import GenericLocator          # noqa: E402
from smartarm.skills.ground_truth import GroundTruthLocator    # noqa: E402


def locator(world, **kw):
    return GenericLocator(world, namer=CandidateNamer(LS, ColourBackend.from_config(CFG, LS)), **kw)


def test_locate_all_returns_one_target_per_object_with_unique_ids(world):
    world.reset(100)
    targets = locator(world).locate_all()
    assert len(targets) == 6 and len({t.id for t in targets}) == 6
    assert all(t.estimate.kind == "generic" and t.estimate.name == t.id for t in targets)


def test_colour_baseline_names_the_blocks_and_sends_them_to_the_bin(world):
    for seed in (100, 101, 102):
        world.reset(seed)
        by = {t.label: t for t in locator(world).locate_all()}
        for b in ("blue_block", "green_block", "purple_block"):
            assert b in by and by[b].destination == "bin" and by[b].touch, (seed, b)


def test_unnamed_targets_get_category_ids_and_follow_the_unknown_policy(world):
    world.reset(100)

    class Nothing:                                           # a backend that recognises nothing
        def score_crops(self, crops, queries):
            return np.zeros((len(crops), len(queries)))
    loc = GenericLocator(world, namer=CandidateNamer(LS, Nothing()))
    targets = loc.locate_all()
    assert len(targets) == 6 and all(t.label == "unknown" and t.destination is None and not t.touch for t in targets)
    assert sorted(t.id for t in targets) == [f"unknown_{k}" for k in range(1, 7)]
    with pytest.raises(GoalError):                           # default policy ask: nothing unnamed is touched, so there is no goal
        tidy_goal(targets, {"bowl", "bin"})
    loc = GenericLocator(world, namer=CandidateNamer(with_policy("bin"), Nothing()))
    goal = tidy_goal(loc.locate_all(), {"bowl", "bin"})
    assert len(goal.relations) == 6                          # policy bin: nothing is dropped just because nobody could name it


def test_locate_by_label_finds_the_target_the_namer_chose(world):
    world.reset(101)
    est = locator(world, by_label=True)("blue_block")
    truth = GroundTruthLocator(world)("blue_block")
    assert np.linalg.norm(est.position[:2] - truth.position[:2]) < 0.008
    assert locator(world, by_label=True)("not_a_thing") is None


def test_a_name_that_is_also_do_not_touch_is_one_label_and_wins_its_share():
    cfg = {"sim": {"objects": [{"name": "apple", "goal": "bowl"}, {"name": "phone", "goal": None}]},
           "naming": {"do_not_touch": ["phone", "keys"], "categories": {"fruit": "bowl"}}}
    ls = LabelSet.from_config(cfg)
    assert ls.labels.count("phone") == 1 and ls.labels == ["apple", "phone", "fruit", "keys"]
    namer = CandidateNamer(ls, Scripted(ls.labels, [{"phone": 4.0}]))
    c = namer(frame(), [cand()])[0]
    assert c.label == "phone" and c.touch is False and c.destination is None


# ---- 1.7.7: tidy only confident, geometrically plausible tidy-list matches --------------------------------------------------
def name_g(rows, sizes, labels=None):
    labels = labels or LSG
    cands = [cand(i, *sz) for i, sz in enumerate(sizes)]
    CandidateNamer(labels, Scripted(labels.labels, rows))(frame(), cands)
    return cands


def test_a_confident_block_of_block_size_is_tidied():
    (c,) = name_g([{"blue_block": 7.0}], [(0.03, 0.03)])
    assert c.action == "tidy" and c.destination == "bin" and c.why == ""


def test_geometry_gate_stops_a_wallet_called_a_block():
    (c,) = name_g([{"purple_block": 7.0}], [(0.09, 0.07)])      # wallet-sized footprint, confident (wrong) label
    assert c.label == "purple_block" and c.action == "ask" and c.why == "geometry" and c.destination is None and not c.touch


def test_margin_rule_asks_when_a_different_label_is_close():
    (c,) = name_g([{"green_block": 3.0, "blue_block": 2.8}], [(0.03, 0.03)])
    assert c.label == "green_block" and c.action == "ask" and c.why == "margin"
    (p,) = name_g([{"green_block": 3.0, "phone": 2.8}], [(0.03, 0.03)])        # a personal item that close wins and is left
    assert p.label == "phone" and p.action == "leave"


def test_bin_needs_more_than_bowl():
    labels = dataclasses.replace(LSG, tau_bowl=0.35, tau_bin=0.8, margin=0.0)
    a, b = name_g([{"apple": 2.6, "fruit": 1.0, "phone": 0.5, "blue_block": 0.3}, {"blue_block": 2.6, "green_block": 1.0, "phone": 0.5}],
                  [(0.045, 0.045), (0.03, 0.03)], labels)
    assert a.action == "tidy" and b.why == "below_tau"


def test_a_category_nobody_maps_to_cannot_be_tidied():
    (c,) = name_g([{"paper": 7.0}], [(0.04, 0.03)])
    assert c.why == "no_prior" and c.action == "ask"
