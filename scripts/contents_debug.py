"""1.8 debug: after a tidy episode, what does the camera see inside each container, and what does the world model believe?"""
import argparse
import numpy as np
from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import GenericLocator, LabelSet, tidy_goal
from smartarm.perception.worldmodel import SimOracleNamer, WorldModel
from smartarm.skills import ClassicalSkills

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=404); a = ap.parse_args()
with SimArm() as arm:
    w = arm.world; w.reset(a.seed)
    labels = LabelSet.from_config(w.cfg); namer = SimOracleNamer(w, labels)
    sk = ClassicalSkills(arm); sk.recover({})
    pre = WorldModel(w, GenericLocator(w, namer=namer, by_label=True, use_reference=False)); pre.snapshot()
    for n, o in w.object_cfg.items():                      # tidy with ground truth, then ask the camera
        sk.recover({}); r = sk.pick({"object": n})
        if r.succeeded: sk.place({"container": o["goal"]})
    sk.recover({}); w.step(0.5)
    m = WorldModel(w, GenericLocator(w, namer=namer, by_label=True, use_reference=False))
    frame, table, contents = m.snapshot()
    print("areas", {k: int(v) for k, v in pre.area.items()})
    print("truth:", w.tidy_state()); print("table:", [(c.label, np.round(c.centroid[:2],3).tolist(), int(c.mask.sum())) for c in table])
    for c, cs in contents.items():
        print(c, [(x.label, int(x.mask.sum())) for x in cs])
