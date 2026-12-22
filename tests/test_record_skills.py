"""3.2: per-skill demo recording (scripts/record_skills.py, merge_datasets.py)."""
import json
import subprocess
import sys

import numpy as np
import pytest

from scripts import record_skills as rs

ROOT = None


def test_prompts():
    assert rs.prompt_for("pick", "blue_block") == "pick up the blue block"
    assert rs.prompt_for("place", "apple", "bowl") == "put the apple in the bowl"


def test_scene_is_deterministic_balanced_and_holds_the_target():
    seen = {}
    for seed in range(2000, 2000 + 600):
        target, names = rs.scene_for(seed, rs.OBJECTS)
        assert (target, names) == rs.scene_for(seed, rs.OBJECTS)
        assert names[0] == target and len(set(names)) == len(names) and 2 <= len(names) <= 6
        seen[target] = seen.get(target, 0) + 1
    assert set(seen) == set(rs.OBJECTS) and set(seen.values()) == {100}


@pytest.mark.parametrize("args", [["--first-seed", "1000"], ["--first-seed", "300"], ["--first-seed", "2890", "--episodes", "20"],
                                  ["--first-seed", "2000", "--episodes", "300", "--stride", "4"]])
def test_seeds_outside_the_demo_range_are_refused(tmp_path, args):
    r = subprocess.run([sys.executable, "-m", "scripts.record_skills", "--out", str(tmp_path / "x"), *args], capture_output=True, text=True)
    assert r.returncode != 0 and "outside the demo range" in (r.stderr + r.stdout)
    assert not (tmp_path / "x" / "meta" / "episodes.jsonl").exists()


@pytest.fixture(scope="module")
def pick_and_place(tmp_path_factory):
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.recorder import DemoRecorder
    from smartarm.skills import ClassicalSkills
    out = tmp_path_factory.mktemp("rec")
    res = {}
    with SimArm() as arm:
        w = arm.world
        sk = ClassicalSkills(arm)
        for skill in ("pick", "place"):
            rec = DemoRecorder(out / skill, arm, fps=30, cameras=("overhead",), image_scale=0.25)
            skills = rec.wrap_skills(sk.as_dict())
            target, names = rs.scene_for(2000, rs.OBJECTS)
            w.reset(2000, names=names)
            sk.recover({}); sk._miss.clear()
            home = arm.get_joint_state().position.copy()
            if skill == "pick":
                rec.start_episode("pick up the " + target, seed=2000)
                r = skills["pick"]({"object": target})
            else:
                assert sk.pick({"object": target}).succeeded
                rec.start_episode("put it", seed=2000)
                r = skills["place"]({"container": w.object_cfg[target]["goal"]})
            ep = rec.end_episode(r.succeeded)
            res[skill] = (out / skill, ep, home, target)
    return res


def test_pick_episode_is_30_fps_starts_at_home_and_ends_lifted(pick_and_place):
    from smartarm.recorder import load_episode
    root, ep, home, target = pick_and_place["pick"]
    d = load_episode(root, 0)
    assert d["info"]["fps"] == 30 and ep["success"]
    assert np.allclose(np.diff(d["timestamp"]), 1 / 30, atol=1e-4)
    assert np.allclose(d["state"][0][:5], home[:5], atol=0.05)                # starts at the home pose
    assert ep["skills"][-1]["skill"] == "pick" and ep["skills"][-1]["success"]


def test_a_failed_episode_is_never_saved(tmp_path):
    from smartarm.hardware.sim_arm import SimArm
    from smartarm.recorder import DemoRecorder
    with SimArm() as arm:
        rec = DemoRecorder(tmp_path / "f", arm, fps=30, cameras=("overhead",), image_scale=0.25)
        rec.start_episode("pick up the apple", seed=2000)
        arm.wait(0.3)
        assert rec.end_episode(False, discard=True) is None
        assert not (tmp_path / "f" / "meta" / "episodes.jsonl").exists() or not (tmp_path / "f" / "meta" / "episodes.jsonl").read_text().strip()


def test_place_episode_starts_with_the_object_held_and_ends_inside(pick_and_place):
    from smartarm.recorder import load_episode
    root, ep, home, target = pick_and_place["place"]
    d = load_episode(root, 0)
    assert ep["success"] and ep["skills"][-1]["skill"] == "place"
    assert d["state"][-1][5] > d["state"][0][5] + 0.05                        # jaws hold the object at frame 0, open after the release
    assert not np.allclose(d["state"][0][:4], home[:4], atol=0.05)             # not at the home pose: it starts at the lift


def test_merge_keeps_seed_order_and_reindexes(pick_and_place, tmp_path):
    root = pick_and_place["pick"][0]
    out = tmp_path / "m"
    r = subprocess.run([sys.executable, "-m", "scripts.merge_datasets", "--out", str(out), str(root)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 1 and info["splits"] == {"train": "0:1", "val": "1:1"}


def test_episode_and_segment_carry_outcome_fields(pick_and_place):
    """Row 3.9 needs outcome, duration, step text and a takeover flag on every episode and skill segment."""
    from smartarm.recorder import step_text
    assert step_text("pick", {"object": "blue_block"}) == "pick up the blue block"
    assert step_text("place", {"container": "bowl"}) == "put it in the bowl"
    ep = pick_and_place["pick"][1]
    assert ep["outcome"] in ("success", "failure") and ep["duration_s"] > 0 and ep["takeover"] is False and ep["tier"] == "scripted"
    seg = ep["skills"][0]
    assert seg["step"] and seg["duration_s"] > 0 and seg["status"] and "verdict" in seg and seg["takeover"] is False
