"""Camera-only evaluation mode (1.12): the row carries the simulator's verdict as `success` and the camera's own verdict beside it."""
from smartarm.evaluation import run_episode


def test_camera_only_episode_row_fields():
    row = run_episode("S0", 1000, perception={"namer": "oracle"})
    assert "error" not in row, row.get("error")
    assert {"camera_success", "agree", "truth_reads", "seen", "not_tidy"} <= set(row)
    assert row["success"] == (row["placed"] == 6)            # success is the simulator's verdict, not the camera's
    assert row["agree"] == (row["camera_success"] == row["success"])


def test_ground_truth_row_has_no_camera_fields():
    row = run_episode("S0", 1000)
    assert "camera_success" not in row and "agree" not in row
