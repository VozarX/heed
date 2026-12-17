"""1.9: record scripted hero-task episodes as a LeRobot-style dataset (Phase 3 training data).

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.record_demos --out datasets/hero_gt --episodes 20

Skills run with ground-truth poses (the best demonstrations we can make); failed episodes are dropped unless --keep-failures.
"""
import argparse
import time

from smartarm.core import Executive, GoalGraph
from smartarm.hardware.sim_arm import SimArm
from smartarm.recorder import DemoRecorder
from smartarm.skills import ClassicalSkills, GroundTruthState

TASK = "tidy the table: fruit in the bowl, blocks in the bin"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/hero_gt")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=2000, help="0-99 dev, 100-199 grasp, 200-499 tuning, 1000+ evaluation: demos use 2000+")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--cameras", default="overhead,wrist")
    ap.add_argument("--scale", type=float, default=0.5, help="image scale (0.5 = 320x240 overhead)")
    ap.add_argument("--keep-failures", action="store_true")
    a = ap.parse_args()
    t0, kept = time.time(), 0
    with SimArm() as arm:
        w = arm.world
        rec = DemoRecorder(a.out, arm, fps=a.fps, cameras=tuple(a.cameras.split(",")), image_scale=a.scale)
        sk = ClassicalSkills(arm)
        ex = Executive(rec.wrap_skills(sk.as_dict()), GroundTruthState(w))
        for seed in range(a.first_seed, a.first_seed + a.episodes):
            w.reset(seed)
            sk.recover({}); sk._miss.clear()
            goal = GoalGraph.from_dict({"goal": [{"rel": "inside", "obj": n, "to": o["goal"]} for n, o in w.object_cfg.items()]},
                                       objects=set(w.object_cfg), containers=set(w.containers))
            rec.start_episode(TASK, seed=seed)
            rep = ex.run(goal)
            r = rec.end_episode(rep.success, discard=not rep.success and not a.keep_failures)
            kept += r is not None
            print(f"seed {seed}: {'OK ' if rep.success else 'FAIL'} {'saved ' + str(r['length']) + ' frames' if r else 'dropped'}", flush=True)
    print(f"\n{kept} episodes saved to {a.out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
