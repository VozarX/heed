"""Hand-off test helper: the scripted pick's own approach, stopped above the object, so that a learned policy can take over from there.

`go_to_hover(sk, arm, name, height)` does what ClassicalSkills.pick does before the descent (plan the grasp from above, open the jaws to the object's width,
move to the hover pose) with the fingertip `height` metres above the grasp point, then returns True. It returns False when the scripted pick would not
have a plan either (out of reach, blocked): such a scene says nothing about the policy. The policy then starts from a pose its demos pass through
(the scripted descent starts at hover = 0.07 m; 0.10 m is on the same descent).
"""
from __future__ import annotations


def go_to_hover(sk, arm, name: str, height: float = 0.10) -> bool:
    est = sk.plan_locate(name)
    if est is None:
        return False
    thin = sk.table_pinch and 2 * est.half_height <= sk.table_pinch["max_height"]
    floor = sk._floor_under(est.position[:2])
    z_grasp = sk.jaw_clearance + sk.table_pinch["margin"] + floor if thin else max(est.position[2] - sk.grasp_drop, sk.jaw_clearance + 0.004 + floor)
    old, sk.hover = sk.hover, height                      # _plan_grasp also checks the straight descent from this height
    try:
        plan = sk._plan_grasp(est, z_grasp + height)
    finally:
        sk.hover = old
    if plan is None or plan[4] > sk.max_tilt:
        return False
    q_hover, roll = plan[0], plan[1]
    opening = sk._opening_for(est)
    sk.open_cmd = arm.gripper_closed + opening * (arm.gripper_open - arm.gripper_closed)
    arm.set_gripper(opening, 0.3)
    arm.move_to_joints(sk._full(q_hover, roll, True, sk.open_cmd))
    return True
