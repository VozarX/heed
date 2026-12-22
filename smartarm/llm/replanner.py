"""Row 2.5: when the Executive is stuck, ask the planner again, with what went wrong.

The Executive calls `replanner(goal, failures)` once nothing more can be tried (a relation failed all its attempts, or nothing else is
left to do). `LLMReplanner` turns that into one more planner call: the same conversation (the person's request, the goal that was tried),
then the failed steps as text lines (`SkillResult.to_text`: skill, status, failure code, what the camera saw, the skill's own hint) and a
fresh scene description. The model answers with a new goal or an empty one; an empty goal means "stop" and its `say` is the
explanation for the person. Failures that only mean "no such skill yet" are never sent: asking again cannot create a skill.
Everything the model said is kept in `self.said`, for the voice/text interface.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..core.results import FailureCode

MAX_LINES = 6


def failure_text(failures, unmet=()) -> str:
    lines, seen = [], set()
    for r in failures:
        line = r.to_text() + (f" (hint: {r.retry_suggestion})" if r.retry_suggestion else "")
        if line not in seen:
            seen.add(line)
            lines.append(line)
    lines = lines[-MAX_LINES:]
    out = "The goal above was tried and these steps failed (oldest first):\n" + "\n".join(f"- {l}" for l in lines)
    if unmet:
        out += "\nStill not true: " + ", ".join(str(u) for u in unmet)
    return out


FEEDBACK = (
    "\n\nThe scene in the system prompt is the table as it is NOW. Write the goal again: what should still be true at the end "
    "(relations that already hold are skipped). Change what failed, for example another container, another order, or leave out "
    "an object that cannot be handled and say so. If nothing sensible is left to try, answer with an empty goal and one sentence "
    "saying why. Answer with one JSON object."
)


@dataclass
class LLMReplanner:
    planner: object                  # Planner
    request: str                     # the person's sentence
    scene_fn: object                 # () -> SceneDescription of the table now
    history: list = field(default_factory=list)
    said: list = field(default_factory=list)       # what the model told the person, in order
    dossier_fn: object = None        # () -> str, the Executive's dossier (row 2.13): plan status, verified object states, gripper
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0

    def __call__(self, goal, failures):
        real = [r for r in failures if r.failure_code is not FailureCode.NO_SKILL]
        if not real:
            return None
        self.calls += 1
        scene = self.scene_fn()
        turns = list(self.history) + [("user", self.request), ("assistant", json.dumps(goal.to_dict()))]
        text = failure_text(real) + FEEDBACK
        if self.dossier_fn is not None:
            text = "State record (from checks, not from what the skills reported):\n" + self.dossier_fn() + "\n\n" + text
        plan = self.planner.plan(text, scene, history=turns)
        self.tokens += plan.prompt_tokens + plan.completion_tokens
        self.cost_usd += plan.cost_usd
        if plan.say:
            self.said.append(plan.say)
        if plan.goal is None:
            return None
        self.history = turns + [("user", "(the earlier goal failed)"), ("assistant", json.dumps(plan.goal.to_dict()))]
        return plan.goal
