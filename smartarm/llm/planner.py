"""Row 2.4: the planner. A sentence from the person and a scene description go in; a validated goal graph comes out.

The model writes the goal state (what should be true at the end) as JSON, never a list of moves. The parser accepts a fenced or chatty reply,
the goal is validated against the scene with `GoalGraph.from_dict`, and every problem it finds is sent back in ONE repair message
(at most `repairs` times). Nothing here moves the arm, and a goal that names a skill that does not exist yet is still a valid goal: the
Executive reports NO_SKILL for it and the person is told.

Reply format the model is asked for:
  {"say": "one short sentence to the person", "version": 2, "goal": [ ...relations... ], "order": [[i, j], ...]}
An empty "goal" means "nothing to do or cannot tell": `say` then holds the question or the reason.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..core.goal import GoalError, GoalGraph
from ..core.relations import prompt_text

SYSTEM = """You are the planner of a robot arm working on one table. The person talks to you; you answer with a GOAL: what must be true when the arm is finished. You never write moves, the robot works those out.

Reply with one JSON object and nothing else:
{"say": "<one short sentence to the person>", "version": 2, "goal": [<relations>], "order": [[i, j], ...], "hints": {"<object>": ["<tag>"]}}

Relations (each item has "rel" plus exactly the keys listed, nothing more):
%(relations)s

Rules:
- The request may come from speech recognition and contain a mishearing ("tie to the table", "stag the blocks"). Read it as the person most likely meant it given the scene; if two readings are possible, ask in "say" with an empty goal.
- Use only names from the scene description below: objects, containers, regions, things that open and close. Never invent a name.
- "order" is optional: [i, j] means item i must be true before item j is tried (numbers count from 0 in "goal"). Use it for stacking: the lower block first.
- Stacking a, b, c (a at the bottom) is on(b, a) and on(c, b) with "order": [[0, 1]].
- Axis "x" goes away from the arm, "y" goes to the arm's left.
- An object cannot be in two places: one "inside" and one "on" per object.
- "hints" is optional notes about objects in the goal that help the arm choose the order: "rolls" (round things that roll away if bumped: apple, orange, ball), "hard" (long, thin or awkward to grasp: banana, pen), "fragile". Leave an object out of "hints" if none applies.
- "Tidy the table" means: fruit and other food goes in the bowl, blocks and rubbish go in the bin. Include EVERY such object that is on the table (not already in its container). Leave out what is neither, name each thing you leave out in "say", and ask where it should go.
- "say" is spoken aloud BEFORE the arm moves: one short sentence that says what you are going to do, and names anything you are leaving out.
- The scene below is what the camera sees NOW. It wins over everything said earlier: an object listed on the table is on the table, even if you put it in a container before.
- "Put it back where it was" / "put them back where they were": if the thing stood on the table, use in_region with its region "where_<name>_was" listed in the scene; if the list of moves shows it came out of a container, use inside that container. If neither is listed, say you did not see where it was and ask which region the person means.
- "Undo" / "undo that": reverse the moves of the last command in the list of moves, in the same way.
- "What did you move?" and the like: answer in "say" from the list of moves, with an empty goal. Do not invent moves that are not listed.
- If the request is unclear, impossible with these relations, or about things not on the table, return "goal": [] and use "say" to ask one short question or give the reason.
- If a relation is marked "no skill for this yet", still write it (the robot will report it cleanly) and tell the person plainly that it cannot do that yet. Never say that about the other relations: pick, place, place_on, place_at and push_to all exist.
- The arm can take an object out of a container again, also when other things lie on it (it moves them out of the way and puts them back). Do it when the person asks for it, or when something got into a container by mistake. An object listed in a container can be used in a goal even though the camera may not see it.

Scene:
%(scene)s
"""


@dataclass
class Plan:
    goal: GoalGraph | None          # None: nothing to execute (see `say`)
    say: str = ""
    attempts: int = 0
    problems: list = field(default_factory=list)   # problems left over when it gave up
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    raw: list = field(default_factory=list)        # every model reply, for logs

    @property
    def ok(self) -> bool:
        return self.goal is not None and not self.problems


def system_prompt(scene) -> str:
    return SYSTEM % {"relations": prompt_text(), "scene": scene.text()}


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text: str):
    """The first JSON object in a reply: plain, in a code fence, or with chatter around it. Raises ValueError with a repair hint."""
    candidates = [text.strip()] + [m.strip() for m in _FENCE.findall(text)]
    start = text.find("{")
    if start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    err = "no JSON object found"
    for c in candidates:
        try:
            data = json.loads(c)
        except ValueError as e:
            err = str(e)
            continue
        if isinstance(data, dict):
            return data
        err = "the JSON is not an object"
    raise ValueError(err)


def _parse(text: str, scene) -> tuple[GoalGraph | None, str]:
    """(goal or None for an empty goal, say). Raises GoalError / ValueError for repairable problems."""
    data = extract_json(text)
    say = str(data.pop("say", "") or "")
    items = data.get("goal")
    if isinstance(items, list) and not items:
        return None, say
    graph = GoalGraph.from_dict(data, scene.objects, set(scene.containers), set(scene.regions), set(scene.fixtures))
    return graph, say


class Planner:
    def __init__(self, client, repairs: int = 2, temperature: float = 0.0, max_tokens: int = 700):
        self.client, self.repairs, self.temperature, self.max_tokens = client, repairs, temperature, max_tokens

    def plan(self, request: str, scene, history: list | None = None) -> Plan:
        """`history`: earlier (role, text) turns of this conversation, so "now put the apple in the bin too" has context."""
        messages = [{"role": "system", "content": system_prompt(scene)}]
        messages += [{"role": r, "content": t} for r, t in (history or [])]
        messages.append({"role": "user", "content": request})
        out = Plan(None)
        for attempt in range(1, self.repairs + 2):
            reply = self.client.chat(messages, temperature=self.temperature, max_tokens=self.max_tokens, json_mode=True)
            out.attempts = attempt
            out.raw.append(reply.text)
            out.prompt_tokens += reply.prompt_tokens
            out.completion_tokens += reply.completion_tokens
            out.cost_usd += reply.cost_usd
            out.seconds += reply.seconds
            try:
                out.goal, out.say = _parse(reply.text, scene)
                out.problems = []
                return out
            except GoalError as e:
                out.problems = list(e.problems)
            except ValueError as e:
                out.problems = [f"the reply is not valid JSON ({e}); answer with exactly one JSON object"]
            messages.append({"role": "assistant", "content": reply.text})
            messages.append({"role": "user", "content": "That goal was rejected. Fix every problem and answer again with one JSON object:\n"
                             + "\n".join(f"- {p}" for p in out.problems)})
        out.goal = None
        return out
