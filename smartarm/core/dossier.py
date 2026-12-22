"""Row 2.13: the written state record the planner and the Executive work from.

It holds two things, both refreshed only from checks (the state provider and the locator), never from what a skill claims about itself:

  plan     each relation of the goal: open / done / failed (failed = tried this run and still not true)
  objects  each goal object's last verified position, where it is (container, table, gripper) and what the gripper holds

and it answers one question before every skill call, `check(skill, args)`: can this start? A failed check comes back as a typed
`SkillResult` (code PRECONDITION, NOT_DETECTED or IK_UNREACHABLE) and nothing moves. The same object gives the replanner a short
text (`to_text`) in place of the raw history, and puts the numbers behind a verdict into `SkillResult.evidence` (`evidence`).

Everything it needs is optional, so the Executive works the same without it:
    state    .holds(relation) -> (bool, confidence); optionally .evidence(relation) -> str and .where(name) -> str
    locate   name -> an estimate with .position, or None when the object cannot be found
    holding  () -> name of the object in the gripper, or None
    reach    estimate -> bool, can the arm get above it
"""
from __future__ import annotations

from .results import FailureCode, SkillResult, Status

NEEDS_EMPTY_GRIPPER = ("pick", "push_to", "nudge")
NEEDS_HELD_OBJECT = ("place", "place_on", "place_at")


class Dossier:
    def __init__(self, state, locate=None, holding=None, reach=None):
        self.state, self.locate, self.holding, self.reach = state, locate, holding, reach
        self.plan: dict[str, str] = {}
        self.objects: dict[str, dict] = {}
        self.held: str | None = None
        self.failed: set[str] = set()
        self.blocked: list[str] = []        # preconditions that stopped a skill, newest last

    # ---- bookkeeping ------------------------------------------------------------------
    def mark_failed(self, relation) -> None:
        self.failed.add(relation.key())

    def refresh(self, goal) -> None:
        """Re-read every relation and every goal object from the checks."""
        self.plan = {}
        for r in goal.relations:
            key = r.key()
            if self.state.holds(r)[0]:
                self.plan[key] = "done"
                self.failed.discard(key)
            else:
                self.plan[key] = "failed" if key in self.failed else "open"
        self.held = self.holding() if self.holding else None
        names = {o for r in goal.relations for o in ([r.obj] if r.obj else []) + list(r.objs)}
        for n in sorted(names):
            try:
                est = self.locate(n) if self.locate else None
            except Exception:             # an object the scene does not have (a pretend cup): not found, not a crash
                est = None
            try:
                where = "in the gripper" if n == self.held else (self.state.where(n) if hasattr(self.state, "where") else "")
            except Exception:
                where = ""
            self.objects[n] = {"position": None if est is None else [round(float(x), 3) for x in est.position],
                               "where": where or ("not found" if est is None else "on the table")}

    def evidence(self, relation) -> str:
        fn = getattr(self.state, "evidence", None)
        try:
            return fn(relation) if fn else ""
        except Exception:
            return ""

    # ---- preconditions ----------------------------------------------------------------
    def check(self, skill: str, args: dict) -> SkillResult | None:
        """None when the skill may start, else the failed result it would have produced (nothing has moved)."""
        held = self.holding() if self.holding else None
        if skill in NEEDS_EMPTY_GRIPPER and held:
            return self._stop(skill, args, FailureCode.PRECONDITION, f"the gripper already holds the {held}")
        if skill in NEEDS_HELD_OBJECT and self.holding and not held:
            return self._stop(skill, args, FailureCode.PRECONDITION, "nothing is in the gripper to put down")
        obj = args.get("object")
        if skill in NEEDS_EMPTY_GRIPPER and obj and self.locate:
            try:
                est = self.locate(obj)
            except Exception:
                est = None
            if est is None:
                return self._stop(skill, args, FailureCode.NOT_DETECTED, f"the {obj} is not visible", status=Status.FAILED)
            if self.reach is not None and not self.reach(est):
                return self._stop(skill, args, FailureCode.IK_UNREACHABLE,
                                  f"the {obj} at x={est.position[0]:.2f} y={est.position[1]:.2f} is out of the arm's reach")
        return None

    def _stop(self, skill, args, code, why, status=Status.ABORTED) -> SkillResult:
        self.blocked.append(f"{skill}({', '.join(str(v) for v in args.values())}): {why}")
        return SkillResult.fail(skill, args, code, status, visual_diff=f"not started: {why}", evidence=why)

    # ---- for the planner and the app ----------------------------------------------------
    def to_text(self) -> str:
        lines = ["Plan:"] + [f"- {k}: {v}" for k, v in self.plan.items()]
        lines += ["Objects:"] + [
            f"- {n}: {o['where']}" + (f" at x={o['position'][0]:.2f} y={o['position'][1]:.2f}" if o["position"] else "")
            for n, o in self.objects.items()]
        lines.append(f"Gripper: {'holds the ' + self.held if self.held else 'empty'}")
        if self.blocked:
            lines.append("Blocked before moving: " + "; ".join(self.blocked[-3:]))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"plan": dict(self.plan), "objects": {k: dict(v) for k, v in self.objects.items()},
                "held": self.held, "blocked": list(self.blocked)}
