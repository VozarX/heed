"""3.2 stage 2: open-loop replay. Re-create each recorded scene from its seed, send the recorded action targets one frame at a time (no
camera, no skill code, no feedback) and check that the target object ends up lifted. Proves state/action are aligned and the timing is right.

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.replay_check datasets/pick_pilot_0 [datasets/pick_pilot_1 ...] [--n 10]
"""
import argparse

import numpy as np

from smartarm.config import load_config, with_preset
from smartarm.hardware.sim_arm import SimArm
from smartarm.recorder import load_episode
from smartarm.skills import ClassicalSkills


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--n", type=int, default=0, help="replay at most N episodes in total (0 = all)")
    ap.add_argument("--every", type=int, default=1, help="replay every Nth episode (spread the check over the whole set)")
    a = ap.parse_args()
    ok = total = 0
    cache: dict[str, SimArm] = {}
    for root in a.roots:
        import json
        from pathlib import Path
        eps = [json.loads(l) for l in (Path(root) / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()]
        for e in eps[:: a.every]:
            if a.n and total >= a.n:
                break
            cont = e.get("containers", "default")
            if cont not in cache:
                cache[cont] = SimArm(cfg=with_preset(load_config(), cont))
            arm = cache[cont]
            w = arm.world
            d = load_episode(root, e["episode_index"])
            fps = d["info"]["fps"]
            w.reset(e["seed"], names=e["objects"])
            sk = ClassicalSkills(arm)
            sk.recover({})
            tgt = e["target"]
            if e.get("skill") == "place":                       # a place episode starts with the object held: do the same set-up pick
                sk.pick({"object": tgt})
            z0 = float(w.object_poses()[tgt].position[2])
            for q in d["action"]:
                arm.set_joint_targets(q.astype(float))
                arm.wait(1.0 / fps)
            z1 = float(w.object_poses()[tgt].position[2])
            tip = np.asarray(arm.get_ee_pose().position)
            near = float(np.linalg.norm(np.asarray(w.object_poses()[tgt].position) - tip)) < 0.05
            if e.get("skill") == "place":                       # success: the object ended up inside its container
                good = bool(w.is_in_container(tgt, e["container"]))
            else:
                good = z1 > z0 + 0.03 and near
            ok += good
            total += 1
            print(f"{root} ep {e['episode_index']} seed {e['seed']} {tgt:13s} lift {1000 * (z1 - z0):5.0f} mm  near gripper {near}  -> {'OK' if good else 'FAIL'}", flush=True)
    print(f"\nopen-loop replay: {ok}/{total} lifted the target")
    for c in cache.values():
        c.close()


if __name__ == "__main__":
    main()
