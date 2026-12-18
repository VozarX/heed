"""SigLIP namer wiring (1.7.7): prototype bonus has a floor, temperature divides, naming.siglip overrides apply, enrolment finds the seen objects."""
import numpy as np
import pytest

from smartarm.perception import GenericLocator, LabelSet
from smartarm.perception.backends import enroll, enroll_names, siglip_labels
from smartarm.perception.clipscore import PrototypeScorer
from smartarm.sim import SimWorld
from smartarm.sim.novel import novel_config, reset_novel

LABELS = ["apple", "orange", "wallet"]


class FakeBase:
    """Label j's text embedding is axis j; the image 'embedding' is the crop's mean colour direction (red crop -> [1,0,0]), scale 10, bias 0."""
    def embed_texts(self, queries):
        return np.eye(3)[: len(queries)]                      # one orthogonal direction per label


    def embed_images(self, crops):
        e = np.array([c.reshape(-1, 3).mean(0) for c in crops], float)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def scale_bias(self):
        return 10.0, 0.0


def crop(rgb):
    return np.full((8, 8, 3), rgb, np.uint8)


def test_no_shots_is_plain_text_logits_over_temperature():
    s = PrototypeScorer(FakeBase(), LABELS, temperature=2.0)
    z = s.score_crops([crop((255, 0, 0))], ["a", "b", "c"])
    assert np.allclose(z, [[5.0, 0.0, 0.0]])                    # 10 * cos / 2: a red crop points along axis 0


def test_prototype_bonus_has_a_floor():
    s = PrototypeScorer(FakeBase(), LABELS, gamma=1.0, c0=0.85)
    s.set_shots({"orange": [crop((255, 10, 0))]})
    plain = PrototypeScorer(FakeBase(), LABELS)
    q = ["a", "b", "c"]
    near = s.score_crops([crop((250, 20, 0))], q)[0] - plain.score_crops([crop((250, 20, 0))], q)[0]     # cos ~ 1 to the prototype -> bonus
    far = s.score_crops([crop((0, 0, 255))], q)[0] - plain.score_crops([crop((0, 0, 255))], q)[0]       # cos ~ 0 -> none
    assert near[1] > 1.0 and far[1] == pytest.approx(0.0)
    assert near[0] == near[2] == 0.0                                       # only the enrolled label moves


def test_siglip_overrides_apply_only_to_the_siglip_labels():
    cfg = novel_config()
    base, sg = LabelSet.from_config(cfg), siglip_labels(cfg)
    s = cfg["naming"]["siglip"]
    assert (sg.tau_bowl, sg.tau_bin, sg.margin, sg.personal_share) == (s["tau_bowl"], s["tau_bin"], s["margin"], s["personal_share"])
    assert base.margin != sg.margin or base.tau_bowl != sg.tau_bowl


def test_enrol_finds_every_seen_object():
    cfg = novel_config()
    w = SimWorld(cfg)
    try:
        got = {}

        class Sink:
            def set_shots(self, shots):
                got.update(shots)

        from smartarm.hardware.sim_arm import SimArm  # noqa: F401  (the world alone is enough: no arm motion in enrolment)
        shots = enroll(Sink(), w, lambda seed: reset_novel(w, seed), GenericLocator(w), enroll_names(cfg), k=1, max_layouts=60)
        assert set(shots) == set(enroll_names(cfg)) and all(len(v) == 1 for v in shots.values()), {k: len(v) for k, v in shots.items()}
        assert all(v[0].ndim == 3 and v[0].shape[2] == 3 and v[0].size > 0 for v in shots.values())
    finally:
        w.close()


def test_config_footprints_match_what_the_camera_sees():
    """The geometry gate trusts the config footprint; a visible shape far from it (the banana mesh vs its capsule) makes an object un-tidyable. Personal items are
    exempt: glasses are a thin frame from above by design."""
    from smartarm.perception.naming import footprint

    cfg = novel_config()
    w = SimWorld(cfg)
    try:
        for o in cfg["sim"]["objects"]:
            if o["name"] in set(LabelSet.from_config(cfg).personal_items):
                continue
            w.reset(1, names=[])
            w.put_object(o["name"], 0.20, 0.0, None, 0.7)
            w.step(1.0)
            t = GenericLocator(w).locate_all()
            assert t, o["name"]
            c = max((x.candidate for x in t), key=lambda c: c.length * c.width)
            fl, fw = footprint(o)
            assert 1 / 1.45 < c.length / fl < 1.45 and 1 / 1.45 < c.width / fw < 1.45, f"{o['name']}: config {fl*1000:.0f}x{fw*1000:.0f} mm, camera {c.length*1000:.0f}x{c.width*1000:.0f} mm"
    finally:
        w.close()


def test_pick_target_with_a_category_label_has_a_body_to_exclude():
    """A candidate the namer called 'paper_1' used to crash the pad-collision check (no body obj_paper_1)."""
    from smartarm.skills.ground_truth import ObjectEstimate
    from smartarm.skills import ClassicalSkills

    cfg = novel_config()
    w = SimWorld(cfg)
    try:
        w.reset(1, names=[])
        w.put_object("notepad", 0.20, 0.0, None, 0.0)
        w.step(1.0)
        sk = ClassicalSkills.__new__(ClassicalSkills)
        sk.world = w
        pos = w.object_poses()["notepad"].position
        mk = lambda name, p: ObjectEstimate(name=name, position=p, yaw=0.0, kind="generic", half_height=0.005, resting_z=0.005, half_width=0.04)
        assert sk._target_body(mk("paper_1", pos)) == "notepad"
        assert sk._target_body(mk("notepad", pos)) == "notepad"
        assert sk._target_body(mk("paper_1", pos + np.array([0.2, 0.2, 0]))) == ""
    finally:
        w.close()
