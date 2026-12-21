"""5.1: arm profiles. The SO-101 default is unchanged; the UR5e + Robotiq 2F-85 profile builds, moves, grips and renders."""
import numpy as np
import pytest

from smartarm.config import arm_profiles, load_config, with_arm
from smartarm.hardware.base import JOINT_NAMES


def test_default_is_the_so101_and_unchanged():
    cfg = load_config(arm="so101")
    assert cfg["arm"]["name"] == "so101" and tuple(cfg["arm"]["joints"]) == JOINT_NAMES
    assert with_arm(cfg, None) is cfg and with_arm(cfg, "so101") is cfg


def test_profiles_listed_and_unknown_refused():
    assert {"so101", "ur5e"} <= set(arm_profiles())
    with pytest.raises(ValueError):
        load_config(arm="kuka")


def test_ur5e_profile_merges_without_touching_the_default():
    base = load_config(arm="so101")
    ur = with_arm(base, "ur5e")
    assert ur["arm"]["name"] == "ur5e" and len(ur["arm"]["joints"]) == 7 and len(ur["arm"]["home"]) == 7
    assert ur["sim"]["objects"] == base["sim"]["objects"]                       # real-sized objects, same list
    assert ur["sim"]["containers"]["bowl"]["floor_radius"] == base["sim"]["containers"]["bowl"]["floor_radius"]
    assert base["arm"]["name"] == "so101" and base["sim"]["arm_model"].endswith("so101_new_calib.xml")


def test_so101_arm_keeps_six_joints():
    from smartarm.hardware.sim_arm import SimArm
    with SimArm(cfg=load_config(arm="so101")) as arm:
        assert arm.joint_names == JOINT_NAMES and arm.get_joint_state().position.shape == (6,)


@pytest.fixture(scope="module")
def ur():
    from smartarm.hardware.sim_arm import SimArm
    arm = SimArm(cfg=load_config(arm="ur5e"))
    yield arm
    arm.close()


def test_ur5e_has_seven_joints_and_starts_at_home(ur):
    st = ur.get_joint_state().position
    assert ur.joint_names[-1] == "g_right_driver_joint" and st.shape == (7,)
    assert np.allclose(st[:6], ur.cfg["arm"]["home"][:6], atol=0.02)
    tip = ur.get_ee_pose().position
    assert tip[0] < 0.0 and tip[2] > 0.15                                        # folded behind the base, out of the camera's way


def test_ur5e_moves_and_grips(ur):
    q = ur.get_joint_targets()
    q[:4] = [0.4, -1.6, 1.9, -1.87]
    ur.move_to_joints(q)
    ur.wait(0.5)
    assert np.allclose(ur.get_joint_state().position[:6], q[:6], atol=0.03)
    tip = ur.get_ee_pose()
    assert 0.3 < tip.position[0] < 0.7 and tip.position[2] > 0.0
    ur.set_gripper(0.0, 0.8); ur.wait(0.5)
    assert ur.get_joint_state().position[-1] > 0.7                               # 2F-85 closes as the driver joint grows
    ur.set_gripper(1.0, 0.8); ur.wait(0.5)
    assert ur.get_joint_state().position[-1] < 0.1


def test_ur5e_layouts_fit_and_cameras_render(ur):
    w = ur.world
    for seed in range(2000, 2010):
        poses = w.reset(seed)
        assert len(poses) == 6 and all(0.25 < float(np.hypot(*p.position[:2])) < 0.7 for p in poses.values())
    frames = ur.get_frames(depth=True)
    for name in ("overhead", "wrist"):
        f = frames[name]
        assert f.rgb.std() > 5 and f.depth is not None and np.isfinite(f.depth).all()
    # the overhead camera sees the whole spawn area: every object projects inside the image
    from smartarm.sim.world import SimWorld  # noqa: F401
    pos, R = w.camera_pose("overhead")
    c = ur.cfg["sim"]["cameras"]["overhead"]
    f = c["height"] / 2 / np.tan(np.radians(c["fovy"]) / 2)
    for p in w.object_poses().values():
        v = R.T @ (p.position - pos)
        u, vv = f * v[0] / -v[2] + c["width"] / 2, -f * v[1] / -v[2] + c["height"] / 2
        assert 0 <= u < c["width"] and 0 <= vv < c["height"]


def test_recorder_writes_seven_joint_names(ur, tmp_path):
    from smartarm.recorder import DemoRecorder
    rec = DemoRecorder(tmp_path / "d", ur, fps=10, cameras=("overhead",), image_scale=0.25)
    rec.start_episode("look", seed=2000)
    ur.wait(0.3)
    assert rec.end_episode(True) is not None
    import json
    info = json.loads((tmp_path / "d" / "meta" / "info.json").read_text())
    assert info["features"]["action"]["shape"] == [7] and info["features"]["action"]["names"][0] == "shoulder_pan_joint"
