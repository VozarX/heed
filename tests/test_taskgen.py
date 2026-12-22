"""Row 4.12: the goal grammar, the horizon fit, the leakage audit and the evaluation row format. Only the last test touches the simulator."""
import json

import numpy as np
import pytest

from smartarm.core import GoalGraph
from smartarm.taskgen import fit_horizon, generate, ladder, leakage, training_steps

OBJECTS = {"apple", "orange", "banana", "blue_block", "green_block", "purple_block"}


@pytest.mark.parametrize("kind,size", [("tidy", 1), ("tidy", 6), ("stack", 2), ("stack", 3), ("mix", 1), ("mix", 3)])
def test_every_generated_goal_parses_and_uses_each_moved_object_once(kind, size):
    for seed in (20000, 20007):
        t = generate(kind, size, seed)
        g = GoalGraph.from_dict(t.goal, OBJECTS, {"bowl", "bin"})
        moved = [r.obj for r in g.relations]
        assert len(moved) == len(set(moved)) and set(moved) <= set(t.names)
        assert t.length == 2 * len(g.relations) and len(t.steps()) == t.length


def test_generation_is_deterministic_and_ladder_covers_every_length():
    assert generate("tidy", 4, 20123) == generate("tidy", 4, 20123)
    assert generate("tidy", 4, 20123).goal != generate("tidy", 4, 20124).goal
    tasks = ladder(2, 20000)
    assert sorted({t.length for t in tasks}) == [2, 4, 6, 8, 10, 12]
    assert len({t.id for t in tasks}) == len(tasks)                       # no seed is reused
    with pytest.raises(ValueError):
        generate("tidy", 7, 1)


def test_horizon_fit_finds_the_crossing_and_refuses_when_there_is_none():
    d = np.array([10, 20, 40, 80, 160, 320] * 6, float)
    rng = np.random.default_rng(0)
    y = (rng.random(len(d)) < 1 / (1 + (d / 80) ** 2.0)).astype(float)     # true 50% horizon at 80 s
    h, slope, _ = fit_horizon(d, y)
    assert h is not None and 40 < h < 160 and slope < 0
    assert fit_horizon(d, np.ones_like(d))[0] is None and fit_horizon(d, np.zeros_like(d))[0] is None


def test_leakage_audit_counts_steps_seen_in_training(tmp_path):
    (tmp_path / "meta").mkdir()
    eps = [{"skills": [{"step": "pick up the apple"}, {"step": "put it in the bowl"}]}, {"tasks": ["pick up the banana"], "skills": []}]
    (tmp_path / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    train = training_steps(tmp_path)
    assert train == {"pick up the apple", "put it in the bowl", "pick up the banana"}
    t = generate("tidy", 1, 20000)
    leak = leakage(t, train)
    assert leak["steps"] == 2 and 0 <= leak["seen"] <= 2 and leak["all_seen"] == (leak["seen"] == 2)
    assert leakage(t, set())["fraction"] == 0.0


def test_analysis_reports_successes_per_hour_and_an_open_horizon():
    from scripts.horizon_eval import analyse
    rows = [dict(task=f"t{i}", condition=c, length=2 + 2 * (i % 3), success=True, progress=1.0, sim_seconds=36.0, failure_codes={})
            for c in ("classical", "no_retry") for i in range(6)]
    res = analyse(rows)
    assert res["classical"]["successes_per_hour"] == pytest.approx(6 / (6 * 36 / 3600))
    assert res["classical"]["horizon_s"] == ">max"


def test_horizon_run_one_episode_in_the_simulator():
    from scripts.horizon_eval import run_one
    from smartarm.hardware.sim_arm import SimArm
    with SimArm() as arm:
        row = run_one(generate("tidy", 1, 20000), "classical", arm)
    assert row["success"] and row["progress"] == 1.0 and row["sim_seconds"] > 0 and "error" not in row
