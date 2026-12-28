"""The unseen-objects test: the list is frozen and sound, and a scan behaves in the simulator."""
import numpy as np
import pytest

from smartarm.sim.shapes import SHAPE_CONFIG
from smartarm.sim.unseen import CLASSES, files_of, load_list, unseen_config

OBJECTS = load_list()


def test_the_list():
    test = [o for o in OBJECTS if o["split"] == "test"]
    assert len(test) == 100 and len({o["name"] for o in OBJECTS}) == len(OBJECTS)
    assert not {(o["src"], o["source_name"]) for o in test} & {(o["src"], o["source_name"]) for o in OBJECTS if o["split"] == "dev"}
    assert all(sum(o["shape_class"] == c for o in test) >= 16 for c in CLASSES)
    assert all(abs(sum(o["hull_share"]) - 1) < 1e-2 and 0 < o["mass"] <= 0.7 and o["size"][0] >= o["size"][1] - 1e-4 for o in OBJECTS)
    known = SHAPE_CONFIG.read_text()
    assert not [o["name"] for o in test if f"name: {o['name']}," in known]            # nothing the project already uses


@pytest.mark.parametrize("name", ["hammer", "golf_ball", "strawberry"])
def test_a_scan_lies_still_and_is_seen(name):
    if not files_of(next(o for o in OBJECTS if o["name"] == name))[0].exists():
        pytest.skip("scans not downloaded (scripts/fetch_unseen.py)")
    from smartarm.sim.world import SimWorld
    cfg, target, others = unseen_config(name, 0, distractors=1)
    w = SimWorld(cfg)
    w.reset(3, [target, *others])
    a = w.object_poses()[target].position.copy()
    w.step(1.0)
    b = w.object_poses()[target].position
    assert np.linalg.norm(a - b) < 0.005 and abs(b[2] - w.object_cfg[target]["_rest_z"]) < 0.006
    assert w.render_masks("overhead")[target].sum() > 60


def test_smooth_targets_reach_the_same_place():
    """Gliding to each target must end where jumping to it ends."""
    from smartarm.config import load_config
    from smartarm.hardware.sim_arm import SimArm
    ends = []
    for smooth in (False, True):
        cfg = load_config(arm="ur5e")
        cfg["sim"]["smooth_targets"] = smooth
        arm = SimArm(cfg=cfg)
        q = arm.get_joint_targets()
        q[0] += 0.4
        arm.move_to_joints(q)
        arm.wait(0.5)
        ends.append(arm.get_joint_state().position[:6])
        t = arm.world.data.time
        arm.wait(0.1)
        assert abs(arm.world.data.time - t - 0.1) < 1e-6
    assert abs(ends[0] - ends[1]).max() < 1e-3


def test_a_reset_drops_a_half_finished_move():
    from smartarm.config import load_config
    from smartarm.hardware.sim_arm import SimArm
    arm = SimArm(cfg=load_config(arm="ur5e"))
    assert arm.world.cfg["sim"]["smooth_targets"]            # on for the UR5e
    q = arm.get_joint_targets()
    q[0] += 0.5
    arm.set_joint_targets(q)
    arm.wait(0.004)                                          # two steps into the move
    arm.world.reset(1)
    arm.wait(0.5)
    home = arm.cfg["arm"]["home"]
    assert abs(arm.get_joint_state().position[0] - home[0]) < 0.01


def test_a_garbled_line_is_skipped_and_its_trial_runs_again(tmp_path):
    import json

    from scripts.unseen_test import read_rows
    row = lambda t, k: json.dumps(dict(target=t, trial=k, held=True))  # noqa: E731
    (tmp_path / "trials.jsonl").write_text(row("a", 0) + "\n\"let_go\": 0}\n" + row("a", 1)[:20] + "\n")
    (tmp_path / "trials.2of6.jsonl").write_text(row("b", 0) + "\n" + row("a", 0) + "\n")
    assert {(r["target"], r["trial"]) for r in read_rows(tmp_path)} == {("a", 0), ("b", 0)}
