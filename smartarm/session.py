"""Rows 2.7 and 2.9: a conversation with the arm. One session keeps the world, the skills and the dialogue between commands.

    heard sentence -> planner (with the earlier turns) -> goal graph -> [approve?] -> Executive (with the LLM replanner) -> a short reply

The table keeps its state from one command to the next (what is in the bowl stays there), and the model sees the earlier turns, so a question
it asked ("Did you mean tidy the table?") can be answered with "yes". A reply is always text; it is what a speaker or a screen would say.

`say` does everything. The app (2.9) calls the two halves itself, `plan` then `execute`, so the person can approve the plan in between, and
`run_goal` for a goal that came from a button ("Tidy it") and not from the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .llm.planner import Planner
from .llm.replanner import LLMReplanner

MAX_TURNS = 6            # earlier (request, reply) pairs the model is shown


class Stopped(BaseException):
    """The person pressed Stop. A BaseException, so the Executive's error handling does not turn it into a skill failure."""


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
    stopped: bool = False            # the person pressed Stop
    cancelled: bool = False          # the person did not approve the plan
    question: bool = False           # the reply is a question for the person (the model returned no goal and asked)


class Session:
    def __init__(self, client_or_planner, executive, scene_fn, truth_fn=None, now=lambda: 0.0, repairs: int = 2, on_say=None,
                 positions_fn=None, order: str = "strategy", after_stop=None, guard=None, fresh=None):
        """executive: an Executive wired to its skills and state. scene_fn(): a SceneDescription of the table now. truth_fn(goal): {relation key: bool} from
        the simulator, for evaluation only. now(): simulated time in seconds. after_stop(): called after a Stop (send the arm home).
        guard(goal, sentence) -> '' or why not (core/guard.py): asked for every goal, also after a replan. fresh(): called before every plan (look at the table again)."""
        self.guard, self.fresh = guard, fresh
        self.after_run = None     # after_run(sentence) -> sentences to add to the reply (the diary is written, the skills say what else they did)
        self._left = ""           # what the guard left out of this command
        self.on_stopped = None    # on_stopped(sentence): a command was cut off, what was moved is still HEED's doing
        self.planner = client_or_planner if isinstance(client_or_planner, Planner) else Planner(client_or_planner, repairs=repairs)
        self.ex, self.scene_fn, self.truth_fn, self.now = executive, scene_fn, truth_fn, now
        self.positions_fn, self.order = positions_fn, order      # 2.8: which ready relation first (needs positions); order="naive" keeps the planner's order
        self.after_stop = after_stop
        self.on_say = on_say          # called with the model's one-sentence plan BEFORE the arm moves (speak it, or print it)
        self.history: list = []
        self.log: list = []

    def _remember(self, sentence: str, raw_reply: str) -> None:
        self.history += [("user", sentence), ("assistant", raw_reply)]
        self.history = self.history[-2 * MAX_TURNS:]

    # ---- the two halves -----------------------------------------------------------------------------------------------
    def plan(self, sentence: str):
        """Ask the model. Returns (plan, outcome). `plan.goal is None` means there is nothing to run: outcome.reply is its question or its excuse."""
        if self.fresh is not None:
            self.fresh()
        scene = self.scene_fn()
        plan = self.planner.plan(sentence, scene, history=self.history)
        out = Outcome(sentence, plan.say, cost_usd=plan.cost_usd, tokens=plan.prompt_tokens + plan.completion_tokens, seconds=plan.seconds)
        if plan.raw:
            self._remember(sentence, plan.raw[-1])
        if plan.goal is None:       # a question for the person, or the model gave up after its repairs
            out.question = bool(plan.say) and not plan.problems
            out.reply = plan.say or "Sorry, I could not turn that into something I can do."
            self.log.append(out)
        elif self.guard is not None and self._sorted(plan, sentence):
            why = self._left
            self._left = ""
            out.reply, out.question = why, why.endswith("?")
            if self.history:                                  # the model must know that its plan was not carried out, or a "yes" means nothing to it
                self.history[-1] = ("assistant", __import__("json").dumps({"say": why, "goal": []}))
            self.log.append(out)
        return plan, out

    def _sorted(self, plan, sentence: str) -> bool:
        """Apply the guard. True: nothing may run (`_left` says why). Else what it left out is kept for the reply."""
        if hasattr(self.guard, "sort"):
            kept, why = self.guard.sort(plan.goal, sentence)
        else:
            why = self.guard(plan.goal, sentence)
            kept = None if why else plan.goal
        plan.goal, self._left = kept, why
        return kept is None

    def execute(self, plan, out: Outcome, approve=None) -> Outcome:
        """Run `plan.goal`. approve(plan) -> bool is asked once the plan is known and before anything moves; False cancels."""
        out.plan_say = plan.say
        if approve is not None and not approve(plan):
            out.reply, out.cancelled, out.goal = "Okay, I will not do that.", True, None
            self.log.append(out)
            return out
        if self.on_say is not None and plan.say:
            self.on_say(plan.say)
        return self._run(plan.goal, out, out.sentence, hints=dict(plan.goal.hints))

    def run_goal(self, goal, sentence: str, say: str = "") -> Outcome:
        """Run a goal the PERSON chose (a button), without asking the model. It is added to the history so the model knows what happened."""
        out = Outcome(sentence, say, plan_say=say)
        self._remember(sentence, '{"say": "%s", "goal": %s}' % (say.replace('"', "'"), __import__("json").dumps(goal.to_dict()["goal"])))
        return self._run(goal, out, sentence, hints=dict(goal.hints))

    def say(self, sentence: str, approve=None) -> Outcome:
        """Handle one spoken or typed command."""
        plan, out = self.plan(sentence)
        if plan.goal is None:
            return out
        return self.execute(plan, out, approve)

    # ---- running ------------------------------------------------------------------------------------------------------
    def _run(self, goal, out: Outcome, sentence: str, hints: dict) -> Outcome:
        if self.positions_fn is not None and self.order != "naive":
            from .core.ordering import make_orderer
            self.ex.orderer = make_orderer(self.order, self.positions_fn, lambda: hints)
        dossier = getattr(self.ex, "dossier", None)
        rp = LLMReplanner(self.planner, sentence, self.scene_fn, history=list(self.history[:-2]),
                          dossier_fn=dossier.to_text if dossier is not None else None)
        self.ex.replanner = rp if self.guard is None else self._guarded(rp, sentence)
        t0 = self.now()
        try:
            rep = self.ex.run(goal)
        except Stopped:
            if self.after_stop is not None:
                self.after_stop()
            if self.on_stopped is not None:
                self.on_stopped(sentence)
            out.reply, out.stopped, out.goal = "Stopped.", True, goal.to_dict()
            out.seconds += self.now() - t0
            self.log.append(out)
            return out
        out.seconds += self.now() - t0
        out.goal, out.done, out.replans, out.steps = rep.goal.to_dict(), bool(rep.success), rep.replans, len(rep.results)
        out.unmet = [r.key() for r in rep.unmet]
        out.failures = [f.failure_code.value for f in rep.failures() if f.failure_code]
        out.cost_usd += rp.cost_usd
        out.tokens += rp.tokens
        if self.truth_fn is not None:
            out.truth = self.truth_fn(rep.goal)
        out.reply = self._reply(rep, rp)
        more = [self._left, *(self.after_run(sentence) if self.after_run else [])]
        self._left = ""
        out.reply = " ".join([out.reply, *(m for m in more if m)])
        self.log.append(out)
        return out

    def _guarded(self, rp, sentence: str):
        def replan(goal, failures):
            new = rp(goal, failures)
            why = self.guard(new, sentence) if new is not None else ""
            if why:
                rp.said.append(why)
                return None
            return new
        return replan

    @staticmethod
    def _reply(rep, rp) -> str:
        if rep.success:
            return "Done." if not rp.said else f"Done. {rp.said[-1]}"
        if rp.said:
            return rp.said[-1]       # the model's own explanation after the failure
        left = ", ".join(r.key() for r in rep.unmet)
        return f"I could not finish: {left}."
