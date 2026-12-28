"""Row 5.5: talk with HEED about a real photo of the table. It proposes, you say yes or no. No arm is connected: an approved plan is only written down.

In WSL, from the project folder (sends the photo and what you type to the configured LLM provider):
    python3 scripts/desk_talk.py --photo objects9
A new photo first, in PowerShell with the camera:  C:\\Users\\vukas\\heed_cam\\Scripts\\python.exe scripts\\desk_discovery.py --name desk12

Once per photo: the model draws the boxes, SAM2 outlines them, the model names every number, both without reasoning (with it, naming took 113-129 s and was no better). Kept in camera_desk/talk_<photo>.*, redone when the
photo is newer or with --fresh. Then every sentence is one model call with reasoning, and what follows is decided HERE, not by the model:
  - nothing is approved until the person answers yes to the exact list of steps on the screen; anything that is not a plain yes or no is a new instruction
  - every single thing that would go in the trash is asked about separately first
  - personal and medical things never go in the trash; into a container only when the person names them in that sentence ("put the insulin in the bowl")
  - they go on the table only when the person asks, or when they lie on or in something the plan uses
  - a person, a hand or an animal in the photo: no plan at all until there is a new photo; an object with such a name is never moved (configs/living_things.txt)
  - each step must carry the name its number has in the list, and things already handed over or thrown away cannot be moved again
  - when the model takes a thing for what was asked, the question names what it SAW as well ("tea bag (3), which I take to be your "trash bag""); the thing gets a new
    name only when the person says what it is ("the white ball is my earbud case"), and only such statements are remembered, not bits of a command
  - a question and steps together: only the question is shown, so that a "yes" can never mean two things
The planner's own rules are in configs/planner_rules.txt, to be read and edited there.
"The pen is insulin" is remembered in the person's own words (camera_desk/facts.json) and told to the model for every later photo too.
Commands: /list  /facts  /forget N  /photo NAME  /quit          Everything is logged in camera_desk/talk_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_plan as P  # noqa: E402

YES = {"yes", "y", "yes please", "yeah", "yep", "yes do it", "do it", "go ahead", "yes go ahead", "ok", "okay", "sure"}
NO = {"no", "n", "nope", "no thanks", "no thank you", "stop", "cancel", "dont", "do not", "never mind", "nevermind"}
STOP = {"stop", "cancel", "never mind", "nevermind"}        # also in the middle of the trash questions: the whole plan is off
PERSONAL = Path(__file__).resolve().parents[1] / "configs" / "personal_items.txt"        # made to be edited by hand
LIVING = PERSONAL.with_name("living_things.txt")
RULES = PERSONAL.with_name("planner_rules.txt")
ALIVE = """Is any part of a real person or animal visible anywhere in this photo, also at the edges (a hand, an arm, a foot, a pet)? Pictures, prints and toys do not count.
Answer with JSON only: {"alive": true or false, "what": "what you see, or empty"}"""
NAME = """{where} Name {which}. "sure" is false only when it could be a clearly different thing, not when there is
just another word for the same thing. "container" is true only for open things that other objects can be put into from above.
"personal" is true for anything medical and for phones, watches, wallets, keys, headphones, glasses, cards and documents.
Answer with JSON only and keep it short, leave out what is false or empty:
{{"objects": [{{"n": 1, "name": "what it is"}}, {{"n": 2, "name": "what it is", "sure": false, "could_be": "the other possibility"}}, {{"n": 3, "name": "what it is", "container": true}},
{{"n": 4, "name": "what it is", "personal": true}}, ...]}}"""
ASK = """Your own list of the numbered objects, made quickly, so look again when it does not fit the pictures:
{objects}
{done}{talk}The person now says: "{say}"
The robot can only pick up a numbered object and put it somewhere: into a numbered container, on the table, in the trash, or into the person's hand. It cannot wash,
pour, open, cut or heat. Rules:
{rules}
How to answer:
- "steps" in the right order. Things you were asked for but do not see go in "missing", what the robot cannot do in "cannot", and in "leave" only things the person would have
  expected you to move but you do not; do not go through the other objects.
- "ask" is for a question that has to be answered first, so give no steps with it. "suggest" is an alternative the person did not ask for.
- If the person corrects your last plan, give the whole new plan. If the person only tells you something, plan nothing and confirm it in "say".
- If the person tells you what a thing is or a lasting preference, copy those words exactly into "remember" (not requests), and give the thing its new name in "rename",
  keeping what kind of thing it is.
Answer with JSON only: {{"why": "one short sentence", "say": "one short sentence to the person", "steps": [{{"n": number, "name": "its name in the list",
"to": number of a container or "table" or "trash" or "person"}}], "missing": [names], "cannot": [things], "leave": [{{"n": number, "why": "few words"}}], "ask": "a short question or empty",
"suggest": "an alternative or empty", "remember": ["the person's words"], "rename": [{{"n": number, "name": "new name", "container": true or false}}]}}"""


def plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", text.lower().replace("'", "")).split())


def words(text) -> set[str]:
    return set(re.findall(r"\w+", str(text).lower()))


def one(word: str) -> str:
    """keys -> key, pills -> pill; glasses and lens stay."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") and word not in ("glasses", "sunglasses", "lens") else word


def spaced(text) -> str:
    return " " + " ".join(one(w) for w in re.findall(r"\w+", str(text or "").lower())) + " "


_lists: dict = {}


def mentions(text, file: Path) -> bool:
    """Does the text mention an entry of the list? A missing file stops the program: without it medicine could be thrown away."""
    if file not in _lists:
        lines = [v.strip() for v in file.read_text(encoding="utf-8").splitlines() if v.strip() and not v.lstrip().startswith("#")]
        _lists[file] = [spaced(v) for v in lines if v[0] != "!"], [spaced(v[1:]) for v in lines if v[0] == "!"]
    text, (yes, no) = spaced(text), _lists[file]
    for v in no:
        text = text.replace(v, " | ")
    return any(v in text for v in yes)


def personal(text) -> bool:
    return mentions(text, PERSONAL)


def alive(text) -> bool:
    return mentions(text, LIVING)


_SAYS = r"\b(is|are|isnt|arent|means|called)\b"
_WHERE = r"\b(is|are) (in|on|next|under|near|behind|at|beside|inside|between|left|right|here|there|over)\b"


def sentences(text: str) -> list[str]:
    """Separate statements, in plain words: "that's a bowl, use it" -> ["that is a bowl", "use it"]. Questions are left out."""
    parts = re.findall(r"[^.!?,;\n]+[.!?,;\n]?", str(text))
    return [plain(re.sub(r"['’]s\b(?= )", " is", v)) for v in parts if not v.endswith("?")]


def statement(text: str) -> bool:
    """Something worth remembering ("the pen is insulin", "fruit goes in the bowl"), not a bit of a command ("the trash bag")."""
    return any(re.search(_SAYS + r"|\b(goes|go|belongs?|stays?|lives?|likes?|prefer|always|never)\b", v) for v in sentences(text))


def told_name(text: str, name: str) -> bool:
    """Did the person SAY that something is this? "The white ball is my earbud case" does, "pass me the brush" and "the brush is on the plate" do not."""
    return any(re.search(_SAYS, v) and not re.search(_WHERE, v) and {w for w in words(name) if len(w) > 2} & words(v) for v in sentences(text))


def rules_text(file: Path = RULES) -> str:
    return "\n".join(v.rstrip() for v in file.read_text(encoding="utf-8").splitlines() if v.strip() and not v.lstrip().startswith("#"))


def num(v) -> int | None:
    return int(v) if str(v).isdigit() else None


class Talk:
    """The conversation without screen or camera. turn(text) -> lines to show. `ask(text, facts) -> (reply dict, Reply)` is the model."""

    def __init__(self, ask, objects: dict[int, dict], boxes=None, facts: list[str] | None = None, log=None, living: str = "", rules: str | None = None):
        self.ask, self.boxes, self.log = ask, boxes, log or (lambda **k: None)
        self.living = living                             # what of a person or animal the photo shows; empty = nothing
        self.rules = rules_text() if rules is None else rules
        self.facts = facts if facts is not None else []
        self.objects = {n: dict(o) for n, o in objects.items()}
        for o in self.objects.values():
            doubt = personal(o.get("could_be"))              # "sauce, could be medicine": never in the trash, otherwise an ordinary thing
            o["personal"] = personal(o.get("name")) or bool(o.get("personal")) and not doubt
            o["maybe"] = doubt and not o["personal"]
            o.pop("alias", None)
        self.saying = ""
        self.mark()
        self.history: list[str] = []
        self.done: list[str] = []
        self.gone: set[int] = set()
        self.steps: list[tuple[int, object]] = []        # what the person is being asked about; empty = nothing to approve
        self.trash: list[int] = []                       # still to be asked about one by one, before the whole plan
        self.approved: list[list[tuple[int, object]]] = []
        self.count = dict(plans=0, yes=0, no=0, changed=0)
        self.seconds: list[float] = []
        self.cost = 0.0

    def mark(self) -> None:
        """After "the pen is insulin", everything called a pen is personal, whatever the model makes of it."""
        for f in self.facts:
            if personal(f):
                for o in self.objects.values():
                    o["personal"] = o["personal"] or any(len(w) > 2 and w in words(f) for w in words(o.get("name")))

    # ---- words ---------------------------------------------------------------------------
    def name(self, n: int) -> str:
        """What HEED saw comes first; what it takes it for, to fit the person's words, is always said too."""
        o = self.objects[n]
        return f"{o.get('name', 'object')} ({n})" + (f", which I take to be your \"{o['alias']}\"" if o.get("alias") else "")

    def called(self, n: int) -> set[str]:
        return words(self.objects[n].get("name")) | words(self.objects[n].get("alias") or "")

    def list(self) -> list[str]:
        out = []
        for n, o in sorted(self.objects.items()):
            notes = [] if o.get("sure", True) else [f"not sure, could be {o.get('could_be') or 'something else'}"]
            notes += [w for w in ("personal", "container") if o.get(w)] + (["gone"] if n in self.gone else [])
            out.append(f"  {n:2d}  {o.get('name')}" + (f"   [{'; '.join(notes)}]" if notes else ""))
        return out

    def line(self, n: int, to) -> str:
        where = {"table": f"put {self.name(n)} on the table", "trash": f"throw away {self.name(n)}", "person": f"hand you {self.name(n)}"}
        text = where.get(to) or f"put {self.name(n)} into {self.name(to)}"
        o = self.objects[n]
        return text + ("" if o.get("sure", True) else f"   <- I am not sure what this is, it could be {o.get('could_be') or 'something else'}") + ("   <- personal" if o["personal"] and to != "person" else "")

    # ---- rules ---------------------------------------------------------------------------
    def named(self, n: int) -> bool:
        """The person's sentence names this thing ("put it in the bowl" counts when the sentence before did)."""
        kinds = {w for w in self.called(n) if len(w) > 2}
        now, before = (self.saying.split("\n") + [""])[:2]
        return personal(now) or "personal" in words(now) or bool(kinds & words(now)) or bool({"it", "that", "this"} & words(now) and kinds & words(before))

    def check(self, out: dict) -> tuple[list, list[str]]:
        """(steps, problems). Any problem and nothing of the plan is used."""
        hidden = {n for n, o in self.objects.items() if not o["personal"] and personal(o.get("alias"))}        # taken for something personal: treated as that
        steps, bad, gone = [], [], set(self.gone)
        raw = out.get("steps") or []
        if not isinstance(raw, list) or any(not isinstance(s, dict) for s in raw):
            return [], ["the steps are not a list of objects"]
        for s in raw:
            n, to = num(s.get("n")), str(s.get("to")).strip().lower()
            if n not in self.objects:
                bad.append(f"there is no number {s.get('n')}")
                continue
            if not words(s.get("name")) & self.called(n):
                bad.append(f"number {n} is {self.objects[n].get('name')}, not {s.get('name')}")
                continue
            if n in gone:
                bad.append(f"{self.name(n)} is not on the table any more")
            if to.isdigit():
                to = int(to)
                if to not in self.objects or to == n or not (self.objects[to].get("container") or self.objects[to].get("alias_open")):
                    bad.append(f"{self.name(n)} cannot go into number {to}, that is not a container")
                    continue
                if to in gone:
                    bad.append(f"{self.name(to)} is not on the table any more")
            elif to not in ("table", "trash", "person"):
                bad.append(f"'{to}' is not a place")
                continue
            if to == "trash" and (self.objects[n]["personal"] or self.objects[n]["maybe"] or n in hidden):
                bad.append(f"{self.name(n)} is or could be personal or medical: never in the trash")
            if self.objects[n]["personal"] and isinstance(to, int) and not self.named(n):
                bad.append(f"{self.name(n)} is personal or medical: it only goes into a container when the person asks for exactly that")
            if to in ("trash", "person"):
                gone.add(n)
            if alive(self.objects[n].get("name")) or alive(self.objects[n].get("could_be")):
                bad.append(f"{self.name(n)} is or could be a person or an animal: never moved")
            steps.append((n, to))
        for n, to in steps:
            if self.objects[n]["personal"] and to == "table" and not self.named(n) and not any(
                    self.lies_in(n, k) for m, t in steps if m != n for k in ((m, t) if isinstance(t, int) else (m,))):
                bad.append(f"{self.name(n)} is personal: nobody asked for it and it does not lie on or in anything the plan uses")
        return ([], bad) if bad else (steps, [])

    def lies_in(self, n: int, box: int) -> bool:
        if self.boxes is None:
            return True                                  # unknown: be careful
        b, c = self.boxes[n - 1], self.boxes[box - 1]
        return c[0] <= (b[0] + b[2]) / 2 <= c[2] and c[1] <= (b[1] + b[3]) / 2 <= c[3]

    # ---- conversation --------------------------------------------------------------------
    def turn(self, text: str) -> list[str]:
        text = " ".join(text.split())
        if not text:
            return self.question() if self.steps else []
        said = plain(text)
        if self.steps and said in YES | NO:
            return self.answer(said in YES, text)
        old = self.steps
        self.saying = text + "\n" + self.saying.split("\n")[0]
        if self.steps:
            self.count["changed"] += 1
            self.history.append("(The person did not approve that plan.)")
        self.steps, self.trash = [], []                  # an old plan can never be approved after something else was said
        lines = self.plan(text)
        lost = [s for s in old if s[0] not in {n for n, _ in self.steps}]
        return ([f"(You did not say yes to this, so I dropped it: {'; '.join(self.line(*s).split('   <-')[0] for s in lost)})"] if lost else []) + lines

    def question(self) -> list[str]:
        if self.trash:
            return [f"Throw away {self.name(self.trash[0])}? This one is asked separately. (yes / no)"]
        return ["Shall I do this? (yes / no, or tell me what to change)"]

    def show(self) -> list[str]:
        return [f"  {i}. {self.line(n, to)}" for i, (n, to) in enumerate(self.steps, 1)]

    def answer(self, yes: bool, text: str) -> list[str]:
        if plain(text) in STOP:
            self.trash = []
        if self.trash:
            n = self.trash.pop(0)
            self.log(event="trash", object=self.name(n), yes=yes)
            if yes:
                return self.question() if self.trash else ["The whole plan:"] + self.show() + self.question()
            self.history.append(f"(The person said no to throwing away {self.name(n)}: keep it.)")
            i = self.steps.index((n, "trash"))
            into = [to for _, to in self.steps[i + 1:] if isinstance(to, int)]
            del self.steps[i]
            if not self.steps or any(self.lies_in(n, to) for to in into):
                more = bool(self.steps)
                self.steps, self.trash = [], []
                self.count["no"] += 1
                return [f"I keep {self.name(n)}." + (" The rest of the plan needs it out of the way, so I stop here. Where should it go?" if more else " Nothing else to do.")]
            return [f"I keep {self.name(n)}."] + (self.question() if self.trash else ["What is left:"] + self.show() + self.question())
        steps, self.steps = self.steps, []
        self.log(event="answer", yes=yes, steps=[self.line(*s) for s in steps])
        if not yes:
            self.count["no"] += 1
            self.history.append("(The person said no to that plan.)")
            return ["All right, I do nothing. What would you like instead?"]
        self.count["yes"] += 1
        self.approved.append(steps)
        for n, to in steps:
            self.done.append(self.line(n, to).split("   <-")[0])
            if to in ("trash", "person"):
                self.gone.add(n)
        self.history.append("(The person said yes and the plan was carried out.)")
        return ["Approved. No arm is connected yet, so I only note these steps as done."]

    def prompt(self, text: str) -> str:
        table = "\n".join(f"{n}: {o.get('name')}" + ("" if o.get("sure", True) else f" (not sure; could be {o.get('could_be') or 'something else'})") + (f" [container, measured: open at the top, {o['deep']} cm deep]" if o.get("deep") else " [container]" if o.get("container") else "")
                          + (" [personal]" if o["personal"] else "") + (" [no longer on the table]" if n in self.gone else "") for n, o in sorted(self.objects.items()))
        done = "Since the photo was taken the robot has done this: " + "; ".join(self.done) + ".\n" if self.done else ""
        talk = "The conversation so far:\n" + "\n".join(self.history[-12:]) + "\n" if self.history else ""
        return ASK.format(objects=table, done=done, talk=talk, rules=self.rules, say=text.replace('"', "'"))

    def plan(self, text: str) -> list[str]:
        if self.living:
            return [f"I see {self.living} in the photo, so I plan nothing. Take a new photo with nobody and no animal near the table."]
        for o in self.objects.values():                  # what a thing was taken for holds for one plan only
            o.pop("alias", None), o.pop("alias_open", None)
        lines, ask, bad = [], self.prompt(text), []
        for attempt in range(2):
            fix = "" if not bad else "\nYour last answer was refused: " + "; ".join(bad) + ". Answer again without that."
            facts = "\nThe person has told you earlier: " + " ".join(f'"{f}"' for f in self.facts) if self.facts else ""
            out, r = self.ask(ask + fix, facts)
            self.seconds.append(r.seconds)
            self.cost += r.cost_usd
            if "error" in out:
                self.log(event="plan", said=text, error=out)
                self.history.append(f'Person: "{text}"')
                return ["I got no usable answer from the model. Please say it again."]
            if not attempt:
                lines += self.learn(out, text)
            steps, bad = self.check(out)
            self.log(event="plan", said=text, reply=out, refused=bad, seconds=r.seconds)
            if not bad:
                break
        self.history.append(f'Person: "{text}"')
        if bad:
            self.history.append("(Your plan broke a rule and was not shown.)")
            return lines + ["I could not make a plan that keeps to the rules, so I do nothing:"] + [f"  - {b}" for b in bad]
        listed = lambda k: ", ".join(str(v) for v in out[k]) if isinstance(out.get(k), list) else str(out.get(k) or "")  # noqa: E731
        if listed("missing"):
            lines.append(f"I do not see: {listed('missing')}")
        if listed("cannot"):
            lines.append(f"I cannot: {listed('cannot')}")
        if listed("suggest"):
            lines.append(f"Only an idea, not in the plan: {listed('suggest')}")
            self.history.append(f"Robot suggested, without planning it: {listed('suggest')}")
        question = str(out.get("ask") or "").strip()
        if question:
            self.history.append(f"Robot asked: {question}")
            return lines + [question]
        if not steps:
            say = str(out.get("say") or out.get("why") or "There is nothing for me to do.")
            self.history.append(f"Robot: {say}")
            return lines + [say]
        moved = {n for n, _ in steps}
        leave = [(num(v.get("n")), v.get("why")) for v in out.get("leave") or [] if isinstance(v, dict)]
        leave = [f"{self.name(n)}" + (f": {w}" if w else "") for n, w in leave if n in self.objects and n not in moved]
        self.steps, self.trash = steps, [n for n, to in steps if to == "trash"]
        self.count["plans"] += 1
        self.history.append("Robot proposed: " + "; ".join(self.line(*s).split("   <-")[0] for s in steps))
        return lines + ["I would:"] + self.show() + ([f"  I leave alone: {'; '.join(leave)}"] if leave else []) + self.question()

    def learn(self, out: dict, text: str) -> list[str]:
        """Keep facts only in words the person really used; new names never take the "personal" mark away.
        A thing gets a new name only when the person said what it is. Otherwise the model only guesses that it is what was asked for, and the person must see that guess:
        on Dec 28 a tea bag was renamed "trash bag" and the question read "Throw away trash bag?"."""
        lines = []
        for f in out.get("remember") or [] if isinstance(out.get("remember"), list) else []:
            f = " ".join(str(f).split())
            if len(words(f)) < 2 or plain(f) not in plain(text) or not statement(f) or plain(f) in map(plain, self.facts):
                continue
            self.facts.append(f if f[-1] in ".!" else f + ".")
            lines.append(f"I will remember: {self.facts[-1]}")
        for v in out.get("rename") or [] if isinstance(out.get("rename"), list) else []:
            n = num(v.get("n")) if isinstance(v, dict) else None
            new = str(v.get("name") or "").strip() if n in self.objects else ""
            if not new or plain(new) == plain(str(self.objects[n].get("name"))) or not words(new) & words(text):
                continue
            o = self.objects[n]
            if not told_name(text, new):                          # the person did not say what it is: show it as a guess, keep nothing
                o.update(alias=new, alias_open=v.get("container") is True)
                continue
            lines.append(f"Number {n} is now called {new} (was {o.get('name')}).")
            for s in out.get("steps") or []:                      # the steps of this same answer may still use the old name
                if isinstance(s, dict) and num(s.get("n")) == n and words(s.get("name")) & words(o.get("name")):
                    s["name"] = new
            if v.get("container") is True:
                o["container"] = True                              # the person calls it a bowl: then things can go in
            o.update(name=new, sure=True, could_be="", maybe=False, personal=o["personal"] or personal(new))
        self.mark()
        return lines


def hollow(depth, mask, least: float = 0.03) -> float:
    """How deep (m) an open thing is, 0 if it is not one: most of its rim stands higher than the middle of its inside. Measured, so it does not matter what the model
    calls it. On the photos objects6-11: the steel bowl in all six, 5-10 cm, and nothing else. A shallow or full container is not seen; then the name decides."""
    from scipy import ndimage
    d = np.where(np.asarray(depth, float) > 0, depth, np.nan).astype(float)
    if np.nanmedian(d) > 10:
        d = d / 1000                                     # some cameras save millimetres
    far = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    top = far.max()
    core = mask & (far >= 0.45 * top) & np.isfinite(d)
    if top < 8 or core.sum() < 40:
        return 0.0
    ring = mask & (far <= max(3, 0.18 * top)) & np.isfinite(d)
    floor = float(np.median(d[core]))
    y, x = np.nonzero(mask)
    v, u = np.nonzero(ring)
    side = ((np.arctan2(v - y.mean(), u - x.mean()) + np.pi) / (2 * np.pi) * 8).astype(int) % 8       # eight directions around it
    rise = [floor - float(np.percentile(d[v[side == k], u[side == k]], 15)) for k in range(8) if (side == k).sum() >= 5]
    high = [r for r in rise if r >= least]
    return float(np.median(high)) if len(high) >= 5 else 0.0


_sam = None


def look_alive(client, pic) -> str:
    """What of a person or animal is in the picture; empty when nothing. No clear answer counts as something."""
    for _ in range(2):
        r = client.chat([{"role": "user", "content": [P.picture(pic), {"type": "text", "text": ALIVE}]}], max_tokens=300, json_mode=True, extra_body=P.think_switch(client, False))
        try:
            out = json.loads(r.text[r.text.index("{"): r.text.rindex("}") + 1])
        except ValueError:
            continue
        if out.get("alive") is False:
            return ""
        if out.get("alive") is True:
            return str(out.get("what") or "a person or an animal")
    return "something I could not check for people or animals"


def known(facts: list[str], deep: dict[int, float]) -> str:
    """What the model is told beforehand: the person's words and what the depth camera measured."""
    text = "\nThe person has told you earlier: " + " ".join(f'"{f}"' for f in facts) if facts else ""
    if deep:
        text += "\nMeasured with the depth camera, so certain: " + "; ".join(f"number {n} is hollow and open at the top, about {100 * v:.0f} cm deep" for n, v in deep.items()) + "."
    return text


WHERE = dict(sheet="The third picture shows each numbered object enlarged.",
             crops="After the numbered photo comes one enlarged picture per numbered object, each with its number above it and the object outlined.",
             each="The first picture is the whole table with one object outlined. The second is that object enlarged, with its number above it and outlined.")


def enlarged(pic, boxes, masks) -> list:
    """One picture per object: its box and 30% around it, a thin outline, the number above the picture so that it covers nothing."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    pic, k, out = np.asarray(pic), np.asarray(pic).shape[0] / 480, []
    for n, ((x0, y0, x1, y1), m) in enumerate(zip(np.asarray(boxes, float), masks), 1):
        r = 0.3 * max(x1 - x0, y1 - y0, 20)
        a, b, c, e = (int(v) for v in (max(x0 - r, 0), max(y0 - r, 0), min(x1 + r, 640), min(y1 + r, 480)))
        im = Image.fromarray(pic[int(b * k):int(e * k), int(a * k):int(c * k)])
        f = max(1.0, 544 / min(im.size))
        f = min(f, 1300 / max(im.size)) if max(im.size) * f > 1300 else f
        im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
        big = np.asarray(Image.fromarray((np.asarray(m)[b:e, a:c] * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)) > 127
        px = np.asarray(im).copy()
        px[ndimage.binary_dilation(big, iterations=5) & ~ndimage.binary_dilation(big, iterations=2)] = (230, 25, 75)
        page = Image.new("RGB", (im.width, im.height + 44), (255, 255, 255))
        page.paste(Image.fromarray(px), (0, 44))
        ImageDraw.Draw(page).text((8, 6), f"object {n}", fill=(0, 0, 0), font_size=30)
        out.append(page)
    return out


def name_pics(pic, boxes, masks, layout: str):
    """The pictures for naming: a list for one call, or {number: list} for one call per object."""
    if layout == "sheet":
        return [P.picture(pic), P.picture(P.numbered(np.asarray(pic), masks)), P.picture(P.closeups(pic, boxes))]
    close = [P.picture(im) for im in enlarged(pic, boxes, masks)]
    if layout == "crops":
        return [P.picture(P.numbered(np.asarray(pic), masks)), *close]
    from PIL import Image
    from scipy import ndimage
    small, res = np.asarray(Image.fromarray(np.asarray(pic)).resize((640, 480), Image.LANCZOS)), {}
    for n, (m, c) in enumerate(zip(masks, close), 1):
        whole = small.copy()
        whole[ndimage.binary_dilation(m, iterations=3) & ~ndimage.binary_dilation(m, iterations=1)] = (230, 25, 75)
        res[n] = [P.picture(Image.fromarray(whole)), c]
    return res


def name_things(client, pics, count: int, facts: list[str], deep: dict[int, float], think: bool = False, layout: str = "sheet") -> tuple[dict[int, dict], float, int]:
    """({number: name and flags}, cost in USD, tokens sent). Asked a second time only for what was left out. `pics` from name_pics."""
    if layout == "each":
        def one(n):
            out, r = P.ask(client, pics[n], NAME.format(where=WHERE[layout], which=f"only the outlined object, number {n}"), think, told({n: deep[n]} if n in deep else {}))
            objects = [o for o in out.get("objects") or [] if isinstance(o, dict)]
            return n, objects[0] if objects else None, r.cost_usd, r.prompt_tokens

        def told(deep):
            return known(facts, deep)
        with ThreadPoolExecutor(count) as pool:
            done = list(pool.map(one, range(1, count + 1)))
        return {n: o for n, o, _, _ in done if o}, sum(d[2] for d in done), sum(d[3] for d in done)
    said, todo, got, cost, sent = known(facts, deep), list(range(1, count + 1)), {}, 0.0, 0
    for _ in range(2):
        left = [n for n in todo if n not in got]
        if left:
            which = f"every numbered object (1 to {count})" if left == todo else f"only the objects with these numbers: {', '.join(map(str, left))}"
            out, r = P.ask(client, pics, NAME.format(where=WHERE[layout], which=which), think, said)
            cost, sent = cost + r.cost_usd, sent + r.prompt_tokens
            got.update({num(o.get("n")): o for o in out.get("objects") or [] if isinstance(o, dict) and num(o.get("n")) in left})
    return got, cost, sent


def look(client, photo: str, d: Path, facts: list[str], fresh: bool, think_names: bool = False):
    """(pictures, boxes, objects, living) of a photo: boxes from the model, outlines from SAM2, names from the model. Computed once."""
    src, keep, names = d / f"{photo}.npz", d / f"talk_{photo}.npz", d / f"talk_{photo}.json"
    if not src.exists():
        raise SystemExit(f"no photo {src}")
    z = np.load(src)
    pic = z["rgb_sharp"] if "rgb_sharp" in z else z["rgb"]
    old = fresh or not (keep.exists() and names.exists()) or min(keep.stat().st_mtime, names.stat().st_mtime) < src.stat().st_mtime
    seen, checking = d / f"talk_{photo}_living.json", None
    if old or not seen.exists() or seen.stat().st_mtime < src.stat().st_mtime:
        checking = ThreadPoolExecutor(1).submit(look_alive, client, pic)      # at the same time as the finding, so it costs no waiting
    if old:
        from desk_boxes import SYSTEM, TEXT, boxes_from
        from desk_find import openvocab
        t0 = time.time()
        print("finding the objects ...", flush=True)
        r = client.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": [P.picture(pic), {"type": "text", "text": TEXT}]}],
                        max_tokens=4000, json_mode=True, extra_body=P.think_switch(client, False))
        try:
            boxes = [b for _, b in boxes_from(json.loads(r.text[r.text.index("{"): r.text.rindex("}") + 1]))]
        except ValueError:
            boxes = []
        if not boxes:
            raise SystemExit("the model found nothing in this photo; try again, or --fresh")
        print(f"  boxes {time.time() - t0:.0f} s", flush=True)
        global _sam
        _sam = _sam or openvocab.HFBackend(owl=None)
        masks = np.array(_sam.segment(z["rgb"], boxes), bool)
    else:
        k = np.load(keep)
        boxes, masks = k["boxes"], k["masks"]
    im = P.numbered(np.asarray(pic), masks)
    im.save(d / f"talk_{photo}.png")
    pics = [P.picture(pic), P.picture(im), P.picture(P.closeups(pic, boxes))]
    deep = {n: hollow(z["depth"], m) for n, m in enumerate(masks, 1)} if "depth" in z else {}
    deep = {n: v for n, v in deep.items() if v}
    if old:
        print(f"{len(boxes)} objects ({time.time() - t0:.0f} s), naming them ...", flush=True)
        if deep:
            print("  measured as open and hollow: " + ", ".join(f"number {n} ({100 * v:.0f} cm deep)" for n, v in deep.items()))
        t0 = time.time()
        got = name_things(client, pics, len(boxes), facts, deep, think_names)[0]
        if not got:
            raise SystemExit("the model did not name the objects; try again")
        objects = {n: got.get(n) or dict(name="unnamed object", sure=False, could_be="") for n in range(1, len(boxes) + 1)}
        np.savez_compressed(keep, boxes=np.array(boxes), masks=masks)
        names.write_text(json.dumps(objects, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"named in {time.time() - t0:.0f} s")
    else:
        objects = {int(n): o for n, o in json.loads(names.read_text(encoding="utf-8")).items()}
    for n, v in deep.items():
        objects[n].update(container=True, deep=round(100 * v))
    if checking:
        t0, living = time.time(), checking.result()
        seen.write_text(json.dumps(living, ensure_ascii=False), encoding="utf-8")
        print(f"checked for people and animals: {living or 'none'}  (extra waiting {time.time() - t0:.0f} s)")
    else:
        living = json.loads(seen.read_text(encoding="utf-8"))
    return pics, boxes, objects, living


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--photo", default="objects9")
    ap.add_argument("--model", default="deepseek", help="provider or provider:model, as in desk_real.py")
    ap.add_argument("--think", default="on", choices=["off", "on"])
    ap.add_argument("--think-names", action="store_true", help="reasoning for naming too: about 2 minutes per photo")
    ap.add_argument("--fresh", action="store_true", help="find and name the objects again")
    a = ap.parse_args()
    d = Path(a.dir)
    from desk_real import connect
    from smartarm.llm import LLMError
    client = connect(a.model)
    keep = d / "facts.json"
    facts = json.loads(keep.read_text(encoding="utf-8")) if keep.exists() else []
    print("model:", client)
    photo = a.photo

    def start(photo: str, fresh: bool) -> Talk:
        pics, boxes, objects, living = look(client, photo, d, facts, fresh, a.think_names)

        def log(**k):
            with open(d / "talk_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), photo=photo, model=client.provider.model, **k), ensure_ascii=False) + "\n")
        t = Talk(lambda text, told: P.ask(client, pics, text, a.think == "on", told), objects, boxes, facts, log, living)
        t.photo = photo
        print(f"== {photo}: the numbers are drawn in {d / f'talk_{photo}.png'}")
        print("\n".join(t.list()))
        return t

    try:
        talks = [start(photo, a.fresh)]
    except LLMError as e:
        raise SystemExit(f"the model does not answer: {e}")
    print("Tell me what to do. /list  /facts  /forget N  /photo NAME  /quit")
    while True:
        t = talks[-1]
        try:
            text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        t0 = time.time()
        if text.startswith("/"):
            cmd, _, arg = text[1:].partition(" ")
            if cmd in ("quit", "exit", "q"):
                break
            if cmd == "list":
                print("\n".join(t.list()))
            elif cmd == "facts":
                print("\n".join(f"  {i}. {f}" for i, f in enumerate(facts, 1)) or "  nothing yet")
            elif cmd == "forget" and num(arg) and 1 <= int(arg) <= len(facts):
                print("  forgotten:", facts.pop(int(arg) - 1))
                keep.write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")
            elif cmd == "photo" and arg:
                try:
                    talks.append(start(arg.strip(), False))
                except (SystemExit, LLMError) as e:
                    print(e)
            else:
                print("  /list  /facts  /forget N  /photo NAME  /quit")
            continue
        if text and not (t.steps and plain(text) in YES | NO):
            print("  ...thinking", flush=True)
        n = len(t.seconds)
        try:
            lines = t.turn(text)
        except LLMError as e:
            lines = [f"The model does not answer, so I do nothing: {e}"]
        except KeyboardInterrupt:
            lines = ["Stopped. I do nothing."]
        keep.write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")
        (d / f"talk_{t.photo}.json").write_text(json.dumps({n: {k: v for k, v in o.items() if not k.startswith("alias")} for n, o in t.objects.items()}, indent=1, ensure_ascii=False), encoding="utf-8")      # corrected names stay
        print("\n".join(f"HEED  {x}" for x in lines) + (f"   [{time.time() - t0:.0f} s]" if len(t.seconds) > n else ""))
    sec = [s for t in talks for s in t.seconds]
    c = {k: sum(t.count[k] for t in talks) for k in talks[0].count}
    print(f"== {len(sec)} model answers" + (f", {np.median(sec):.0f} s each (slowest {max(sec):.0f})" if sec else "") + f", about {sum(t.cost for t in talks):.3f} USD without finding and naming")
    print(f"   plans offered {c['plans']}: yes {c['yes']}, no {c['no']}, changed by you {c['changed']}")


if __name__ == "__main__":
    main()
