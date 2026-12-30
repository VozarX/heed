"""The Executive: plain Python that turns a goal into skill calls and checks that they worked.

It holds no model. Loop: skip relations that already hold, run the skills for the next unmet one,
let the state provider (ground truth now, perception later) confirm it, retry simple failures, and
ask the planner for a new goal when it cannot fix something itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

from .goal import GoalGraph
from .relations import Relation, decompose
from .results import FailureCode, SkillResult, Status
from .watch import compare

Skill = Callable[[dict], SkillResult]
Replanner = Callable[[GoalGraph, list], "GoalGraph | None"]


class StateProvider(Protocol):
    def holds(self, relation: Relation) -> tuple[bool, float]:
        """(is the relation true right now, confidence)."""


@dataclass
class Report:
    goal: GoalGraph
    skipped: list = field(default_factory=list)   # already true at the start
    results: list = field(default_factory=list)   # every SkillResult, in order
    unmet: list = field(default_factory=list)
    replans: int = 0
    success: bool = False
    moved: list = field(default_factory=list)     # objects HEED moved aside on purpose, to reach another one
    disturbed: dict = field(default_factory=dict) # object -> what happened to it that no step was meant to do, unless it was put right later

    def failures(self) -> list:
        return [r for r in self.results if not r.succeeded]

    def summary(self) -> str:
        head = "done" if self.success else f"{len(self.unmet)} unmet: " + ", ".join(r.key() for r in self.unmet)
        side = f"; moved aside: {', '.join(self.moved)}" if self.moved else ""
        side += "; also: " + ", ".join(self.disturbed.values()) if self.disturbed else ""
        return f"{head}; {len(self.skipped)} already true, {len(self.failures())} failed steps, {self.replans} replans{side}"


class Executive:
    def __init__(
        self,
        skills: Mapping[str, Skill],
        state: StateProvider,
        replanner: Replanner | None = None,
        max_attempts: int = 3,
        max_replans: int = 2,
        recoveries: Mapping[FailureCode, str] | None = None,
        flat_objects=(),
        orderer=None,
        on_event=None,
        dossier=None,
    ):
        self.skills = dict(skills)
        self.dossier = dossier                # 2.13: preconditions before each skill, evidence on each verdict, text for the replanner
        self.state = state
        self.replanner = replanner
        self.max_attempts = max_attempts
        self.max_replans = max_replans
        self.on_event = on_event              # optional: on_event(kind, **fields) for a UI: 'relation' (key, state), 'replan' (failures, goal)
        self.orderer = orderer                # 2.8: reorders the relations that are ready at the same time (None = the planner's order)
        self.flat = frozenset(flat_objects)   # objects pushed, not picked (a card): in_region goals use push_to for them
        # failure code -> skill that may fix the cause; it gets the failed step's args. If it succeeds the
        # step is tried again even when its failure code is not retryable on its own. Add skills here as
        # the library grows (re-detect, re-grasp, ...); missing skills are simply skipped.
        self.precheck = None      # precheck(relation) -> a failed SkillResult when it is pointless to begin, else None
        self.afterwards = None    # afterwards(goal) -> relations to put right after the goal (what was lifted out to reach something)
        self.recoveries = dict(recoveries) if recoveries is not None else {FailureCode.COLLISION: ("make_room", "nudge")}

    def _emit(self, kind: str, **fields) -> None:
        if self.on_event is not None:
            try:
                self.on_event(kind, **fields)
            except Exception:       # a broken display must never stop the robot
                pass

    # ---- one skill call -----------------------------------------------------------------
    def _call(self, name: str, args: dict) -> SkillResult:
        skill = self.skills.get(name)
        if skill is None:
            return SkillResult.fail(name, args, FailureCode.ERROR, Status.ABORTED, visual_diff=f"no skill named {name}")
        try:
            return skill(args)
        except Exception as e:  # a crashing skill must not take the Executive down
            return SkillResult.fail(
                name, args, FailureCode.ERROR, Status.ABORTED, visual_diff=f"{type(e).__name__}: {e}"
            )

    # ---- the rest of the table ----------------------------------------------------------
    def _snapshot(self) -> dict:
        fn = getattr(self.state, "snapshot", None)
        try:
            return fn() if fn else {}
        except Exception:       # no picture, no comparison: never a reason to stop
            return {}

    def _side_effect(self, before: dict, relation: Relation, name: str, args: dict, report: Report, also=()) -> SkillResult | None:
        """What the last skill call did to objects it was not about. A failed result when the planner should hear of it."""
        if not before:
            return None
        mine = {relation.obj, *relation.objs, args.get("object"), *also}
        changes = compare(before, self._snapshot(), mine)
        if not changes:
            return None
        done = {r.obj for r in report.goal.relations if r.obj}      # part of the goal: the main loop sees by itself that its relation broke
        for c in changes:
            if c.serious:
                report.disturbed[c.name] = c.text
            if report.results:
                report.results[-1].evidence = "; ".join(x for x in (report.results[-1].evidence, c.text) if x)
        told = [c for c in changes if c.serious and c.name not in done]
        if not told:
            return None
        return SkillResult.fail("watch", {"after": name, "object": told[0].name}, FailureCode.OBJECT_MOVED, visual_diff="; ".join(c.text for c in told),
                                post={"lifted_along": (any(c.lifted for c in told), 1.0)},
                                retry_suggestion="nobody asked for this; if it matters, add to the goal what should be true for it, e.g. on(object, table)")

    # ---- one relation -------------------------------------------------------------------
    def _achieve(self, relation: Relation, report: Report) -> tuple[bool, list]:
        failures: list = []
        missing = [name for name, _ in decompose(relation, self.flat) if name not in self.skills]
        if missing:   # say so plainly instead of trying: the planner can tell the person "I can't do that yet"
            result = SkillResult.fail(
                "plan", {"relation": relation.key()}, FailureCode.NO_SKILL, Status.ABORTED,
                visual_diff=f"cannot achieve {relation.key()}: no skill {sorted(set(missing))} yet",
            )
            report.results.append(result)
            return False, [result]
        for attempt in range(1, self.max_attempts + 1):
            failed = side = None
            told = self.precheck(relation) if self.precheck else None
            if told is not None:                               # pointless to begin (the container is full): nothing is touched
                report.results.append(told)
                return False, [*failures, told]
            for name, args in decompose(relation, self.flat):
                before = self._snapshot()
                result = self.dossier.check(name, args) if self.dossier else None
                if result is None:
                    result = self._call(name, args)
                result.attempts = attempt
                report.results.append(result)
                side = self._side_effect(before, relation, name, args, report)
                if side is not None:
                    report.results.append(side)
                    self._ask.append(side)                     # the main loop asks what to do about it once this object is put down
                if not result.succeeded:
                    failed = result
                    break
                if side is not None and side.post["lifted_along"][0]:   # stop before it gets worse
                    failed = side
                    break
            if failed is None:
                holds, conf = self.state.holds(relation)
                if holds:
                    if self.dossier and report.results:
                        report.results[-1].evidence = report.results[-1].evidence or self.dossier.evidence(relation)
                    return True, failures
                failed = SkillResult.fail(
                    "verify", {"relation": relation.key()}, FailureCode.PLACED_OUTSIDE,
                    post={relation.key(): (False, conf)}, attempts=attempt,
                    visual_diff=f"skills finished but {relation.key()} is not true",
                    evidence=self.dossier.evidence(relation) if self.dossier else "",
                )
                report.results.append(failed)
            failures.append(failed)
            if "recover" in self.skills:  # e.g. open the gripper and go home so the camera sees the table
                report.results.append(self._call("recover", {}))
            if failed is side:
                break
            fixes = self.recoveries.get(failed.failure_code) or ()
            fixed = None
            for fix in (fixes,) if isinstance(fixes, str) else fixes:
                if fix not in self.skills or attempt >= self.max_attempts or "object" not in failed.args:   # nudge and friends act on one object
                    continue
                before = self._snapshot()
                fixed = self._call(fix, {"object": failed.args["object"]})
                fixed.attempts = attempt
                report.results.append(fixed)
                aside = [k[len("moved_aside("):-1] for k in fixed.post if k.startswith("moved_aside(")]
                report.moved += [n for n in aside if n not in report.moved]
                side = self._side_effect(before, relation, fix, {"object": failed.args["object"]}, report, also=aside)
                if side is not None:
                    report.results.append(side)
                    self._ask.append(side)
                if fixed.succeeded:
                    break
            if fixed is not None and fixed.succeeded:
                continue
            if not failed.retryable:
                break
        return False, failures

    def _replan(self, goal: GoalGraph, failures: list, report: Report) -> GoalGraph | None:
        report.replans += 1
        self._emit("replan", failures=[f.to_text() for f in failures], stage="asking")
        new_goal = self.replanner(goal, failures)
        self._emit("replan", failures=[], stage="answered", goal=None if new_goal is None else new_goal.to_dict())
        if new_goal is not None:
            report.goal = new_goal
        return new_goal

    # ---- the whole goal -----------------------------------------------------------------
    def run(self, goal: GoalGraph) -> Report:
        report = Report(goal=goal)
        if self.dossier:
            self.dossier.refresh(goal)
        report.skipped = [r for r in goal.relations if self.state.holds(r)[0]]
        for r in report.skipped:
            self._emit("relation", key=r.key(), state="met", note="already true")
        gave_up: set = set()      # failed since the last success; retried after anything else succeeds
        last_failures: list = []
        self._ask: list = []      # side effects the planner has not been asked about yet
        runs = 0
        while runs < 4 * len(goal.relations) + 4:
            # re-check everything each time: placing one object can knock another out
            pending = [r for r in goal.relations if r not in gave_up and not self.state.holds(r)[0]
                       and all(self.state.holds(p)[0] for p in goal.prerequisites(r))]   # `order`: wait for what must come first
            if pending and self.orderer is not None:
                pending = self.orderer(pending)
            if not pending:
                stuck = [r for r in goal.relations if not self.state.holds(r)[0]]
                if stuck and self.replanner and report.replans < self.max_replans:
                    new_goal = self._replan(goal, last_failures, report)
                    if new_goal is not None:
                        goal, gave_up = new_goal, set()
                        continue
                break
            runs += 1
            self._emit("relation", key=pending[0].key(), state="running")
            ok, failures = self._achieve(pending[0], report)
            self._emit("relation", key=pending[0].key(), state="met" if ok else "failed")
            if self.dossier:
                if not ok:
                    self.dossier.mark_failed(pending[0])
                self.dossier.refresh(goal)
                self._emit("dossier", **self.dossier.to_dict())
            asked, self._ask = self._ask, []
            if asked and self.replanner and report.replans < self.max_replans:
                goal = self._replan(goal, asked, report) or goal
                gave_up.clear()
                continue
            if asked and not ok:      # nobody to ask: try again, the table is different now
                last_failures = failures
                if runs >= 2 * len(goal.relations) + 2:
                    gave_up.add(pending[0])
                continue
            if ok:
                gave_up.clear()       # the scene changed (a blocked object may be free now): try everything again
            else:
                last_failures = failures
                gave_up.add(pending[0])
        for r in self.afterwards(goal) if self.afterwards else []:
            self._emit("relation", key=r.key(), state="running")
            ok, _ = self._achieve(r, report)
            self._emit("relation", key=r.key(), state="met" if ok else "failed")
        report.unmet = [r for r in goal.relations if not self.state.holds(r)[0]]
        report.success = not report.unmet
        put_right = {r.obj for r in goal.relations if r.obj and r not in report.unmet}
        report.disturbed = {n: t for n, t in report.disturbed.items() if n not in put_right}
        return report
