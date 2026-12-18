"""Row 2.7: a conversation with the arm. One session keeps the world, the skills and the dialogue between commands.

    heard sentence -> planner (with the earlier turns) -> goal graph -> Executive (with the LLM replanner) -> a short reply

The table keeps its state from one command to the next (what is in the bowl stays there), and the model sees the earlier turns, so a question
it asked ("Did you mean tidy the table?") can be answered with "yes". A reply is always text; it is what a speaker or a screen would say.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .llm.planner import Planner
from .llm.replanner import LLMReplanner

MAX_TURNS = 6            # earlier (request, reply) pairs the model is shown


@dataclass
class Outcome:
    sentence: str
    reply: str                       # what to tell the person
    plan_say: str = ""                # what the model said it would do, before the arm moved
    goal: dict | None = None         # the goal that was executed (None: nothing was done)
    done: bool = False               # the robot's own verdict: every relation true
    unmet: list = field(default_factory=list)
    replans: int = 0
    steps: int = 0
    failures: list = field(default_factory=list)   # failure codes of failed steps
    cost_usd: float = 0.0
    tokens: int = 0
    seconds: float = 0.0             # model time + arm time (simulated)
    truth: dict | None = None        # the simulator's verdict per relation, when the session was given one


class Session:
    def __init__(self, client_or_planner, executive, scene_fn, truth_fn=None, now=lambda: 0.0, repairs: int = 2, on_say=None, positions_fn=None, order: str = "strategy"):
        """executive: an Executive wired to its skills and state. scene_fn(): a SceneDescription of the table now. truth_fn(goal): {relation key: bool} from
        the simulator, for evaluation only. now(): simulated time in seconds."""
        self.planner = client_or_planner if isinstance(client_or_planner, Planner) else Planner(client_or_planner, repairs=repairs)
        self.ex, self.scene_fn, self.truth_fn, self.now = executive, scene_fn, truth_fn, now
        self.positions_fn, self.order = positions_fn, order      # 2.8: which ready relation first (needs positions); order="naive" keeps the planner's order
        self.on_say = on_say          # called with the model's one-sentence plan BEFORE the arm moves (speak it, or print it)
        self.history: list = []
        self.log: list = []

    def _remember(self, sentence: str, raw_reply: str) -> None:
        self.history += [("user", sentence), ("assistant", raw_reply)]
        self.history = self.history[-2 * MAX_TURNS:]

    def say(self, sentence: str) -> Outcome:
        """Handle one spoken or typed command."""
        scene = self.scene_fn()
        plan = self.planner.plan(sentence, scene, history=self.history)
        out = Outcome(sentence, plan.say, cost_usd=plan.cost_usd, tokens=plan.prompt_tokens + plan.completion_tokens, seconds=plan.seconds)
        if plan.raw:
            self._remember(sentence, plan.raw[-1])
        if plan.goal is None:       # a question for the person, or the model gave up after its repairs
            out.reply = plan.say or "Sorry, I could not turn that into something I can do."
            self.log.append(out)
            return out
        out.plan_say = plan.say
        if self.on_say is not None and plan.say:
            self.on_say(plan.say)
        if self.positions_fn is not None and self.order != "naive":
            from .core.ordering import make_orderer
            hints = {o: tags for o, tags in plan.goal.hints}
            self.ex.orderer = make_orderer(self.order, self.positions_fn, lambda: hints)
        rp = LLMReplanner(self.planner, sentence, self.scene_fn, history=list(self.history[:-2]))
        self.ex.replanner = rp
        t0 = self.now()
        rep = self.ex.run(plan.goal)
        out.seconds += self.now() - t0
        out.goal, out.done, out.replans, out.steps = rep.goal.to_dict(), bool(rep.success), rep.replans, len(rep.results)
        out.unmet = [r.key() for r in rep.unmet]
        out.failures = [f.failure_code.value for f in rep.failures() if f.failure_code]
        out.cost_usd += rp.cost_usd
        out.tokens += rp.tokens
        if self.truth_fn is not None:
            out.truth = self.truth_fn(rep.goal)
        out.reply = self._reply(plan.say, rep, rp)
        self.log.append(out)
        return out

    @staticmethod
    def _reply(first: str, rep, rp) -> str:
        if rep.success:
            return "Done." if not rp.said else f"Done. {rp.said[-1]}"
        if rp.said:
            return rp.said[-1]       # the model's own explanation after the failure
        left = ", ".join(r.key() for r in rep.unmet)
        return f"I could not finish: {left}."
