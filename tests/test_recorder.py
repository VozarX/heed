import json

import numpy as np
import pytest

from smartarm.hardware.sim_arm import SimArm
from smartarm.recorder import DemoRecorder, load_episode
from smartarm.skills import ClassicalSkills


@pytest.fixture(scope="module")
def arm():
    with SimArm() as a:
        yield a


def test_a_short_episode_round_trips_with_matching_state_action_and_video(arm, tmp_path):
    w = arm.world
    w.reset(404)
    sk = ClassicalSkills(arm)
    rec = DemoRecorder(tmp_path / "ds", arm, fps=5, cameras=("overhead",), image_scale=0.25)
    skills = rec.wrap_skills(sk.as_dict())
    rec.start_episode("pick the blue block", seed=404)
    t0 = w.data.time
    skills["recover"]({})
    r = skills["pick"]({"object": "blue_block"})
    out = rec.end_episode(r.succeeded)
    assert out is not None and out["length"] > 10
    assert "wait" not in arm.__dict__                                          # the arm's own wait is back

    ep = load_episode(tmp_path / "ds", 0)
    n = out["length"]
    assert ep["state"].shape == (n, 6) and ep["action"].shape == (n, 6)
    assert np.allclose(np.diff(ep["timestamp"]), 1 / 5, atol=1e-5)
    assert abs(n - 1 - (w.data.time - t0) * 5) <= 1.01                         # one sample per 1/fps of simulated time
    assert np.abs(ep["state"][1:] - ep["action"][:-1]).max() < 1.5           # state follows the earlier targets
    assert np.abs(ep["state"][0] - ep["state"][-1]).max() > 0.05              # the arm really moved
    seg = out["skills"]
    assert [s["skill"] for s in seg] == ["recover", "pick"] and seg[0]["start"] == 0 and n - 2 <= seg[1]["end"] <= n - 1 and seg[0]["end"] <= seg[1]["start"]
    info = json.loads((tmp_path / "ds/meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["total_episodes"] == 1 and info["total_frames"] == n
    h, wd, _ = info["features"]["observation.images.overhead"]["shape"]
    import imageio
    frames = imageio.v3.imread(tmp_path / "ds/videos/chunk-000/observation.images.overhead/episode_000000.mp4")
    assert frames.shape == (n, h, wd, 3)


def test_a_second_episode_appends_and_discarded_ones_leave_no_trace(arm, tmp_path):
    w = arm.world
    rec = DemoRecorder(tmp_path / "ds", arm, fps=5, cameras=("overhead",), image_scale=0.25)
    for keep in (True, False, True):
        rec.start_episode("t")
        arm.wait(1.0)
        assert (rec.end_episode(True, discard=not keep) is not None) == keep
    again = DemoRecorder(tmp_path / "ds", arm, fps=5, cameras=("overhead",), image_scale=0.25)
    assert [e["episode_index"] for e in again.episodes] == [0, 1]
    ep = load_episode(tmp_path / "ds", 1)
    assert ep["index"][0] == again.episodes[0]["length"]                        # global frame index continues
