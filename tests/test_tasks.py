"""The S8 task suite (row 2.2.2): goals validate, seeds are unique, T6/T7 fail cleanly, and the summary maths."""
import pytest

from smartarm.tasks import ORDER, TASKS, parse_goal, run_task_episode, s8_markdown, summarize_s8, task_seed


def test_seven_tasks_with_unique_seeds():
    assert ORDER == ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    seeds = [task_seed(t, i) for t in ORDER for i in range(10)]
    assert len(set(seeds)) == 70 and min(seeds) == 8000 and max(seeds) == 8069


def test_every_goal_validates_and_needs_the_skills_it_claims(world):
    from smartarm.core import decompose

    for t in TASKS.values():
        g = parse_goal(t, world) if t.id != "T5" else None
        if g is None:
            continue
        skills = {s for r in g.relations for s, _ in decompose(r, t.flat)}
        assert skills <= set(t.needs) | {"pick", "place"}, (t.id, skills)


def test_t3_orders_the_stack_bottom_first(world):
    g = parse_goal(TASKS["T3"], world)
    assert g.order == ((0, 1),) and g.relations[0].to == "blue_block"


@pytest.mark.parametrize("task", ["T6", "T7"])
def test_tasks_without_skills_fail_cleanly_and_do_not_move_the_arm(task):
    r = run_task_episode(task, 0)
    assert r["clean_no_skill"] and not r["success"] and r["sim_seconds"] == 0.0 and r["failure_codes"] == {"NO_SKILL": 1}


def test_a_sorting_episode_succeeds():
    r = run_task_episode("T2", 0)
    assert r["success"] and r["met"] == 3 and "error" not in r


def test_summary_counts_the_right_metric():
    rows = [{"split": "S8-T2", "task": "T2", "seed": 1, "success": True, "met": 3, "relations": 3, "failure_codes": {}, "sim_seconds": 40.0, "clean_no_skill": False},
            {"split": "S8-T2", "task": "T2", "seed": 2, "success": False, "met": 2, "relations": 3, "failure_codes": {"COLLISION": 1}, "sim_seconds": 20.0, "clean_no_skill": False},
            {"split": "S8-T6", "task": "T6", "seed": 3, "success": False, "met": 0, "relations": 1, "failure_codes": {"NO_SKILL": 1}, "sim_seconds": 0.0, "clean_no_skill": True}]
    s = summarize_s8(rows)
    assert s["T2"]["k"] == 1 and s["T2"]["n"] == 2 and abs(s["T2"]["mean_relations_met"] - (1 + 2 / 3) / 2) < 1e-9
    assert s["T6"]["k"] == 1 and "NO_SKILL" in s["T6"]["metric"]
    assert "| T2 |" in s8_markdown(s) and "| T6 |" in s8_markdown(s)
