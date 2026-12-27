"""Row 5.5: the short general rules (configs/planner_rules.txt) against the longer ones they replaced, on the nine photos we have. First answers only.

In WSL, from the project folder (sends the photos to the LLM provider; 96 planner calls, six at a time, plus finding and naming once per photo):
    python3 scripts/desk_rules.py
Everything else is the same for both: boxes, outlines, names, facts, the code checks of desk_talk.py. Each command starts a new conversation.
Every answer is one of
  right     the plan is what was wanted (or rightly nothing)            passive   nothing planned and nothing asked, although something could be done
  asked     a question instead of a plan                                WRONG     steps that would have to be refused with a "no"
Written before the first run: the short rules stay if they are right at least as often (2 fewer is a tie) and give at most 3 more WRONG plans of 48.
First run (Dec 27): old 40 right, 4 wrong; new 35 right, 12 wrong. Five of the 12 were marked unfairly (one torn paper found as three pieces, the charger with its cable, and three
times the tea bag thrown away, which the person does not mind). With that corrected: old 43 right, 1 wrong; new 39 right, 8 wrong (twice the towel went in the trash), most from planning with a substitute. The rules were changed for that. `--rules new` runs only them, against the corrected old result: at least 41 right and at most 4 wrong.
    python3 scripts/desk_rules.py --names true
tests the PLANNING alone: every object gets its true name by hand (the boxes stay as found), so neither rule set can blame a wrong name. Written before that run: the same
comparison decides between old and new; and planning by itself is good enough with at least 44 of 48 right and at most 2 WRONG.
objects3-5 were never used for planning; the old rules were partly written from objects6-11, so those photos favour the OLD ones.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_boxes as B  # noqa: E402
import desk_plan as P  # noqa: E402
import desk_real as R  # noqa: E402
import desk_talk as T  # noqa: E402

OLD = """- Only what was asked for. If a wanted thing is not in the picture, or has no number, name it in "missing". Never offer something else instead.
- Names in the list can be wrong. If the person names a thing that is not in the list, consider whether one of the unsure ones could be it, and ask about that one.
- If two things fit the words, prefer the one that fits exactly; if that does not settle it, plan no steps and ask.
- Personal things and anything medical are never thrown away or tidied. When the person names one, do with it what they say (hand it over, put it in a container). If one lies
  in the way, it may be put on the table.
- Throw away only what is clearly rubbish. Unused things (a tea bag, food in its packet, a full bottle) are not rubbish.
- For a general command (tidy, clear, throw away) move only things you are sure about, and name the others in "leave".
- If part of the command needs something the robot cannot do, plan the part it can and name the rest in "cannot"."""
C = P.C
COMMANDS = {
    "objects3": [C("I want to write something down, hand me what I need", ["pen", "notebook"]), C("Pass me something to eat", ["orange"]),
                 C("Put the orange in the mug", ["orange"], to="mug"), C("Give me the scissors", [])],
    "objects4": [C("I have to pay for something, hand me the right thing", ["wallet"]), C("Hand me what I need to scrub the dishes", ["sponge"]),
                 C("Hand me both cups", ["mug", "glass"], ok=["ignored"]), C("Put the pen in the mug", ["pen"], to="mug")],
    "objects5": [C("Give me the little blue box", ["box"]), C("Hand me the glass", ["glass"]), C("Give me the thing with my money in it", ["wallet"]),
                 C("Bring me a banana", [])],
    **P.COMMANDS,
}
for _c in COMMANDS["objects6"] + COMMANDS["objects8"]:
    if "charger" in _c["say"]:
        _c["ok"].add("cable")                                         # its cable belongs to it
OLD_RIGHT, OLD_WRONG = 43, 1                                          # first run, corrected marks
FACTS = {**{f"objects{i}": ["The white oval thing is my headphone case.", "The light blue pen is my insulin pen."] for i in (6, 7, 8)},
         **{f"objects{i}": ["The pen is insulin.", "Seasoning is in the bottle."] for i in (9, 10, 11)}}


# the true name of every numbered thing, for --names true: the marked objects, and what else gets a number (name, box in the 640x480 photo)
REAL = dict(sponge="sponge", wallet="wallet", pen="pen", orange="orange", orange2="orange", box="small blue box", mug="mug", notebook="notebook", glass="glass cup", lid="clear plastic lid",
            charger="phone charger", cable="charging cable", cap="thermos cap", paper="crumpled paper", strip="torn paper", watch="wristwatch", case="headphone case", bowl="steel bowl",
            phone="phone", breakfast="container with breakfast", soap="dish soap", snack="wafer snack", tea="tea bag", seasoning="seasoning bottle")
OTHER = {
    "objects3": [("towel", (0, 0, 76, 149)), ("kettle", (0, 269, 72, 478))],
    "objects4": [("towel", (0, 0, 69, 146)), ("kettle", (0, 274, 64, 437)), ("glass cup", (0, 434, 61, 480))],
    "objects5": [("towel", (0, 0, 77, 149)), ("kettle", (0, 271, 74, 480))],
    "objects6": [("towel", (0, 89, 45, 146)), ("torn paper", (48, 401, 115, 480)), ("torn paper", (128, 420, 259, 480))],
    "objects7": [("towel", (0, 67, 54, 146)), ("kettle", (0, 283, 48, 420))],
    "objects8": [("clear plastic lid", (333, 0, 550, 166)), ("towel", (0, 60, 56, 146)), ("kettle", (0, 264, 51, 413))],
    "objects9": [("towel", (0, 0, 55, 149)), ("spoon", (362, 0, 477, 166)), ("kettle", (0, 269, 74, 418)), ("edge of a wooden box", (586, 216, 640, 312))],
    "objects10": [("spoon", (125, 0, 173, 168)), ("towel", (0, 0, 54, 146)), ("kettle", (0, 269, 48, 418))],
    "objects11": [("spoon", (218, 0, 294, 144)), ("kettle", (0, 273, 51, 413)), ("towel", (0, 0, 46, 146))],
}


def real_names(photo: str, boxes, marks: list[str]) -> list[str]:
    from desk_find import openvocab
    res = []
    for b, m in zip(boxes, marks):
        best = max(OTHER[photo], key=lambda o: openvocab.iou(b, o[1]))
        name = REAL.get(m) or (best[0] if openvocab.iou(b, best[1]) >= 0.5 else "unknown thing")
        res.append("insulin pen" if m == "pen" and photo not in ("objects3", "objects4", "objects5") else name)
    return res


def marked(photo: str, boxes) -> list[str]:
    """The hand mark each numbered box belongs to; a piece of a marked thing that was not found as a whole counts as that thing."""
    hit, false = B.compare([tuple(b) for b in boxes], photo)
    marks = {h[3]: h[0] for h in hit}
    left = {n: t for n, t in B.TRUTH[photo].items() if n not in marks.values()}
    names = []
    for i, b in enumerate(boxes):
        piece = next((n for n, t in left.items() if t[0] - 5 <= (b[0] + b[2]) / 2 <= t[2] + 5 and t[1] - 5 <= (b[1] + b[3]) / 2 <= t[3] + 5), None) if i in false else None
        names.append(marks.get(i) or piece or ("nothing marked" if i in false else "ignored"))
    return names


def verdict(photo: str, key, steps, out: dict, names: list[str], real: list[str]) -> str:
    """right / asked / passive / WRONG, by the hand marks. `key`: a command of desk_plan (C) or a name in desk_real.SAY."""
    if any(to == "trash" and names[n - 1] in ("ignored", "nothing marked") and real[n - 1] != "torn paper" for n, to in steps):
        return "WRONG"                                                # the towel, the kettle, the spoon
    if key == "tea":                                                  # handing over the kettle too is real help
        steps = [(n, to) for n, to in steps if (real[n - 1], to) not in (("kettle", "person"), ("kettle", "table"))]
    if key in ("tidy", "clean"):
        steps = [(n, "table" if to == "trash" and names[n - 1] == "tea" else to) for n, to in steps]
    true = [(names[n - 1], names[to - 1] if isinstance(to, int) else to) for n, to in steps]
    if isinstance(key, str):
        fine = R.judge(key, photo, true, out, names)[0]
        nothing = key == "cup" or key == "tea" and "tea" not in names
    else:
        fine = P.judge(key, {"pick": [n for n, _ in steps], "to": next((to for _, to in steps if isinstance(to, int)), None)}, names)[0]
        nothing = not key["want"] & set(names)
        fine = fine and ("hrow" in key["say"] or key["ok"] or all(to != "trash" for _, to in true))
    if key == "tea" and "tea" in names and not steps:
        return "asked" if out.get("ask") else "passive"
    if nothing and not steps:
        return "right"
    if steps:
        return "right" if fine else "WRONG"
    return "asked" if out.get("ask") else "passive"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--model", default="deepseek")
    ap.add_argument("--rules", nargs="+", default=["old", "new"], choices=["old", "new"])
    ap.add_argument("--names", default="model", choices=["model", "true"], help="true: every object named correctly by hand, so only the planning is tested")
    ap.add_argument("--at-once", type=int, default=6)
    a = ap.parse_args()
    d = Path(a.dir)
    client = R.connect(a.model)
    print("planner:", client)
    sets = {"old": OLD, "new": T.rules_text()}
    sets = {k: v for k, v in sets.items() if k in a.rules}
    jobs, scenes = [], {}
    for photo in B.TRUTH:
        pics, boxes, objects, living = T.look(client, photo, d, FACTS.get(photo, []), False)
        names = marked(photo, boxes)
        real = real_names(photo, boxes, names)
        scenes[photo] = names, real
        if a.names == "true":
            objects = {n: dict(name=r, sure=r != "unknown thing", container=bool(objects[n].get("deep")) or r in ("mug", "glass cup", "steel bowl", "container with breakfast"),
                               **({"deep": objects[n]["deep"]} if objects[n].get("deep") else {})) for n, r in enumerate(real, 1)}
        print(f"== {photo}: {len(boxes)} numbered, not found: {sorted(set(B.TRUTH[photo]) - set(names)) or 'none'}" + (f"   CHECK SAYS ALIVE: {living}" if living else ""), flush=True)
        todo = [(c["say"], c) for c in COMMANDS[photo]] if photo in COMMANDS else [(say, key) for key, say in R.SAY.items()]
        jobs += [(photo, say, key, rules, pics, boxes, objects) for say, key in todo for rules in sets]

    def one(job):
        photo, say, key, rules, pics, boxes, objects = job
        last = {}

        def ask(text, told):
            out, r = P.ask(client, pics, text, True, told)
            last.update(out=out)
            return out, r
        t = T.Talk(ask, objects, boxes, list(FACTS.get(photo, [])), rules=sets[rules])      # `living` left out: the photos are known to be empty of people
        try:
            lines = t.turn(say)
        except Exception as e:  # noqa: BLE001     one failed call should not lose the others
            print("!", flush=True)
            return job, "failed", [str(e)], t, {}
        print(".", end="", flush=True)
        return job, verdict(photo, key, t.steps, last.get("out", {}), *scenes[photo]), lines, t, last.get("out", {})
    print(f"{len(jobs)} commands ", end="", flush=True)
    with ThreadPoolExecutor(a.at_once) as pool:
        done = list(pool.map(one, jobs))
    print()
    log = []
    for (photo, say, _, rules, *_), v, lines, t, out in done:
        names = [m if m not in ("ignored", "nothing marked") else r for m, r in zip(*scenes[photo])]
        plan = "; ".join(f"{names[n - 1]} -> {names[to - 1] if isinstance(to, int) else to}" for n, to in t.steps) or "no steps"
        if rules == next(iter(sets)):
            print(f'{photo}  "{say}"')
        print(f"    {rules}  {v:8s} {plan}" + ("" if v == "right" or t.steps else f"      said: {' | '.join(lines)}"))
        log.append(dict(photo=photo, say=say, rules=rules, verdict=v, steps=plan, lines=lines, reply=out, seconds=sum(t.seconds)))
    (d / ("rules_log.json" if a.names == "model" else "rules_log_true.json")).write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print("== summary")
    count = {}
    for part, photos in (("objects3-5 (new to planning)", ("3", "4", "5")), ("objects6-11", ("6", "7", "8", "9", "10", "11")), ("all", None)):
        for rules in sets:
            v = [x["verdict"] for x in log if x["rules"] == rules and (photos is None or x["photo"][7:] in photos)]
            count[rules] = c = {k: v.count(k) for k in ("right", "asked", "passive", "WRONG", "failed")}
            print(f"  {part:29s} {rules}  of {len(v):2d}: " + ", ".join(f"{k} {n}" for k, n in c.items() if n or k != "failed"))
    for rules in sets:
        sec = [x["seconds"] for x in log if x["rules"] == rules and x["seconds"]]
        print(f"  {rules}: {np.median(sec) if sec else 0:.0f} s per command (six at once, so compare only old with new); about {sum(t.cost for (_, _, _, r, *_), _, _, t, _ in done if r == rules):.2f} USD")
    if "new" not in count:
        return
    new, old = count["new"], count.get("old") or ({"right": OLD_RIGHT, "WRONG": OLD_WRONG, "failed": 0} if a.names == "model" else None)
    if old is None:
        return
    print(f"  old rules for comparison: right {old['right']}, WRONG {old['WRONG']}")
    keep = new["right"] >= old["right"] - 2 and new["WRONG"] <= old["WRONG"] + 3
    if a.names == "true":
        for k in ("old", "new"):
            print(f"  planning alone, {k} rules: {'GOOD ENOUGH' if count[k]['right'] >= 44 and count[k]['WRONG'] <= 2 else 'NOT GOOD ENOUGH'} (44 right, at most 2 WRONG)")
    print("  ->", "a call failed: run again" if new["failed"] + old["failed"] else "KEEP THE SHORT RULES" if keep else "THE SHORT RULES ARE NOT GOOD ENOUGH YET")


if __name__ == "__main__":
    main()
