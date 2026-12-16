import json

import numpy as np
import pytest

from smartarm.evaluation import (SEED_BASE, SHIFTS_CM, append_row, load_rows, make_cfg, prepare_resume, summarize,
                                 to_markdown, write_report)
from smartarm.stats import wilson


def row(split, seed, ok, **kw):
    r = dict(split=split, seed=seed, success=ok, placed=6 if ok else 5, placed_start=0, sim_seconds=80.0,
             failure_codes={} if ok else {"GRASP_MISSED": 2}, unmet=[] if ok else ["orange"],
             destructive=[], redundant_picks=0, variant={})
    r.update(kw)
    return r


def test_wilson_known_values():
    lo, hi = wilson(87, 95)
    assert 0.84 < lo < 0.85 and 0.95 < hi < 0.96
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0


def test_s1_shifts_containers_by_the_stated_distance_and_cycles():
    base = {"sim": None}
    from smartarm.config import load_config
    cfg0 = load_config()
    for i, d in enumerate(SHIFTS_CM * 2):
        cfg, v = make_cfg("S1", SEED_BASE["S1"] + i)
        assert v["shift_cm"] == d
        for name in ("bowl", "bin"):
            moved = np.linalg.norm(np.array(cfg["sim"]["containers"][name]["center"]) - cfg0["sim"]["containers"][name]["center"])
            assert moved <= d / 100 + 1e-3          # equal, unless clipped to stay on the table
        assert np.linalg.norm(np.array(cfg["sim"]["containers"]["bowl"]["center"]) - cfg["sim"]["containers"]["bin"]["center"]) > 0.16


def test_splits_are_deterministic_and_do_not_touch_the_base_config():
    from smartarm.config import load_config
    base = load_config()
    snapshot = json.dumps(base, sort_keys=True)
    a, va = make_cfg("S2", 3004, base)
    b, vb = make_cfg("S2", 3004, base)
    assert va == vb and a == b
    assert json.dumps(base, sort_keys=True) == snapshot
    assert a["sim"]["objects"][0]["size"] != base["sim"]["objects"][0]["size"]
    assert make_cfg("S0", 1000, base)[1] == {}


def test_unknown_split_raises():
    with pytest.raises(ValueError):
        make_cfg("S9", 1)


def test_summary_counts_and_interval():
    rows = [row("S0", 1000 + i, i < 8) for i in range(10)] + [row("S6", 6000, False, destructive=["apple"])]
    s = summarize(rows)
    assert s["S0"]["successes"] == 8 and s["S0"]["n"] == 10
    assert s["S0"]["ci"][0] < 0.8 < s["S0"]["ci"][1]
    assert s["S0"]["failure_codes"] == {"GRASP_MISSED": 4} and s["S0"]["unmet_objects"] == {"orange": 2}
    assert s["S6"]["destructive_moves"] == 1
    md = to_markdown(s)
    assert "8/10 = 80%" in md and "S6" in md


def test_resume_skips_finished_and_reports_roundtrip(tmp_path):
    append_row(tmp_path, row("S0", 1000, True))
    append_row(tmp_path, row("S0", 1001, False))
    append_row(tmp_path, row("S0", 1001, True))      # a re-run replaces the older row
    rows = load_rows(tmp_path)
    assert len(rows) == 2 and sum(r["success"] for r in rows) == 2
    write_report(tmp_path, "test")
    assert (tmp_path / "report.md").exists() and (tmp_path / "summary.json").exists()


def test_s6_starts_partly_tidied(world):
    world.reset(6000)
    info = prepare_resume(world, np.random.default_rng(6000))
    state = world.tidy_state()
    assert len(info["start_correct"]) >= 2                       # most of the 3 dropped in the right place stay there
    assert set(info["start_correct"]) == {n for n, ok in state.items() if ok}
    assert info["start_wrong_container"], "at least one object must start in the wrong container"
    assert not set(info["start_wrong_container"]) & set(info["start_correct"])


def test_episode_runs_and_logs_everything():
    from smartarm.evaluation import run_episode
    r = run_episode("S0", 1000)
    for key in ("success", "placed", "sim_seconds", "failure_codes", "unmet", "destructive", "redundant_picks", "variant"):
        assert key in r
    assert "error" not in r


def test_s1_layout_failure_is_redrawn_not_crashed():
    """Seed 2026 shifts a container into the spawn region on the first draw: the harness must redraw, not crash."""
    from smartarm.evaluation import run_episode
    r = run_episode("S1", 2026)
    assert "error" not in r and r["variant"]["attempt"] >= 0
