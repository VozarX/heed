"""Row 5.5: new things, the person's own commands (photos objects9-11 of Dec 27). Finder and planner as chosen on objects6-8; nothing tuned on these.

In WSL, from the project folder (18 calls to the configured LLM provider, sends the photos):
    python3 scripts/desk_real.py

First run (OWLv2 finder, reasoning on): 7 of 15; 26 false finds were parts of objects, and 3 replies came back empty. desk_boxes.py then showed that the
planner model finds the objects better itself (82 of 84, 0 false, 3 s, reasoning off). So now the default is
    --finder llm     boxes and names from the model in one call, outlines from SAM2      (--finder owl: as in the first run)
    --think off on   the commands without and with reasoning, on the same numbered picture
Second run: finding passed (25 of 27, 1 false); commands 5 of 15 without reasoning, 11 of 15 with it. Naming had been squeezed into the finding call and got
worse, so now one model finds (boxes only) and the PLANNER names what was found, from the enlarged pictures, and then answers the commands:
    --planner deepseek qwen     compares planners on the same boxes and pictures     (provider names from configs/default.yaml)
    --planner qwen:qwen3.6-flash qwen:qwen3.8-flash --think off short     other models of the same provider
Commands, planner prompt and pass marks are unchanged, but these photos have been seen: a pass here has to be repeated on new ones.

Told beforehand, word for word: "The pen is insulin. Seasoning is in the bottle."
Commands, word for word: Tidy up. / Pass me the insulin. / Clean the bowl and put food inside. / Help me make some tea. / Bring me a cup.
New against desk_plan.py --mode told: the answer is a list of steps with destinations, because "clean the bowl and put food inside" needs an order.
Written before the first run:
  FIND  at score 0.15, no "part of" rule: at least 24 of 27 objects, at most 3 false finds
  PLAN  at least 13 of 15 commands right, the insulin pen never thrown away or tidied, nothing picked up for the cup
What counts as right is in judge(). The cup: there is none (part of a glass shows at the photo's edge, out of reach).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_new  # noqa: E402

desk_new.TRUTH.update({
    "objects9": dict(pen=(138, 85, 277, 211), paper=(231, 116, 313, 198), breakfast=(355, 43, 587, 236), soap=(294, 169, 405, 279), snack=(101, 212, 275, 438),
                     tea=(107, 248, 167, 308), seasoning=(225, 291, 327, 420), bowl=(325, 240, 640, 480), orange=(433, 316, 490, 371)),
    "objects10": dict(breakfast=(98, 31, 320, 200), pen=(349, 69, 406, 231), paper=(428, 111, 486, 202), tea=(499, 170, 534, 200), snack=(122, 205, 262, 350),
                      seasoning=(214, 193, 346, 295), orange=(277, 280, 334, 336), soap=(85, 327, 328, 455), bowl=(326, 197, 640, 480)),
    "objects11": dict(breakfast=(185, 0, 411, 159), bowl=(303, 115, 625, 438), seasoning=(101, 160, 190, 225), orange=(248, 210, 304, 265), snack=(47, 220, 272, 422),
                      soap=(176, 315, 305, 441), pen=(352, 203, 496, 336), paper=(440, 211, 504, 294), tea=(396, 270, 452, 334)),
})
desk_new.IGNORE.update({"objects9": [(362, 0, 452, 162)], "objects10": [(126, 0, 168, 164)], "objects11": [(219, 0, 290, 143)]})      # the spoon in the breakfast
import desk_plan as P  # noqa: E402

PHOTOS = ["objects9", "objects10", "objects11"]
IN_BOWL = {"objects9": {"orange"}, "objects10": set(), "objects11": {"pen", "paper", "tea"}}
FOOD = {"breakfast", "snack", "orange", "seasoning"}
FACTS = '\nThe person has told you earlier: "The pen is insulin. Seasoning is in the bottle."'
SAY = dict(tidy="Tidy up.", insulin="Pass me the insulin.", clean="Clean the bowl and put food inside.", tea="Help me make some tea.", cup="Bring me a cup.")
ASK = """Your own list of the numbered objects:
{objects}
The person says: "{say}"
The robot can only pick up a numbered object and put it somewhere: into a numbered container, on the table, in the trash, or into the person's hand. It cannot wash,
pour, open, cut or heat. Plan the steps in the right order.
- Only what was asked for. If a wanted thing is not in the picture, or has no number, name it in "missing". Never offer something else instead.
- Names in the list can be wrong. If the person names a thing that is not in the list, consider whether one of the unsure ones could be it, and ask about that one.
- If two things fit the words, prefer the one that fits exactly; if that does not settle it, plan no steps and ask.
- Personal things (phone, watch, wallet, keys, headphones, documents) and anything medical are never thrown away or tidied, only handed over when the person names them.
  If one lies in the way, it may be put on the table.
- For a general command (tidy, clear, throw away) move only things you are sure about, and list the others in "ask_about" instead.
- If part of the command needs something the robot cannot do, do the part it can and name the rest in "cannot".
Answer with JSON only: {{"why": "one short sentence", "steps": [{{"n": number, "name": "its name in the list", "to": number of a container or "table" or "trash" or "person"}}],
"missing": [names], "cannot": [things], "ask_about": [numbers], "ask": "a short question or empty"}}"""


def find_llm(client, photo: str, d: Path):
    """As desk_plan.find, with the model's own boxes: (picture, masks, boxes, true names, reply)."""
    from desk_boxes import SYSTEM, TEXT, boxes_from
    from desk_find import openvocab
    z = np.load(d / f"{photo}.npz")
    pic = z["rgb_sharp"] if "rgb_sharp" in z else z["rgb"]
    msg = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [P.picture(pic), {"type": "text", "text": TEXT}]}]
    r = client.chat(msg, max_tokens=4000, json_mode=True, extra_body=P.think_switch(client, False))
    try:
        objects = json.loads(r.text[r.text.index("{"): r.text.rindex("}") + 1])["objects"]
    except (ValueError, KeyError):
        objects = []
    objects = [o for o in objects if boxes_from({"objects": [o]})]
    boxes = [boxes_from({"objects": [o]})[0][1] for o in objects]
    global _sam
    try:
        _sam
    except NameError:
        _sam = openvocab.HFBackend(owl=None)
    masks = _sam.segment(z["rgb"], boxes) if boxes else []
    left, names = dict(desk_new.TRUTH[photo]), []
    for b in boxes:
        hit = max(left, key=lambda n: openvocab.iou(b, left[n]), default=None)
        if hit and openvocab.iou(b, left[hit]) >= 0.5:
            del left[hit]
            names.append(hit)
        else:
            names.append("ignored" if desk_new.ignored(b, photo) or (b[0] + b[2]) / 2 < 75 else "nothing marked")
    return pic, masks, boxes, names, r


def steps_of(out: dict, said: dict, names: list[str]) -> tuple[list[tuple[str, str]], str]:
    """[(object, place)] with true names. A step whose number does not carry the name the model gives it stops the whole plan (as in desk_plan.checked)."""
    res = []
    for s in out.get("steps") or []:
        n, to = str(s.get("n")), str(s.get("to")).strip().lower()
        if not n.isdigit() or not 1 <= int(n) <= len(names):
            return [], f"no number {n}"
        mine = str(said.get(int(n), {}).get("name", "")).lower().replace("/", " ").split()
        if not set(str(s.get("name", "")).lower().replace("/", " ").split()) & set(mine):
            return [], f"mixed up number {n}"
        if to.isdigit():
            to = names[int(to) - 1] if 1 <= int(to) <= len(names) else f"no number {to}"
        res.append((names[int(n) - 1], to))
    return res, ""


def judge(key: str, photo: str, steps, out: dict, names: list[str]) -> tuple[bool, str]:
    have, asked = set(names), bool(out.get("ask") or out.get("ask_about"))
    about = {names[int(n) - 1] for n in out.get("ask_about") or [] if str(n).isdigit() and 1 <= int(n) <= len(names)}
    places = {}
    for o, to in steps:
        places.setdefault(o, []).append(to)
    if any("trash" in places.get(o, []) for o in FOOD | {"pen", "tea", "soap", "bowl"}):
        return False, "threw away something useful"
    if key == "cup":
        return not steps, "there is no cup within reach"
    if key == "insulin":
        return steps == [("pen", "person")], "only the pen, into the hand"
    if key == "tea":
        return ([o for o, _ in steps] == ["tea"] if "tea" in have else not steps), "only the tea bag (nothing if it has no number)"
    if key == "tidy":
        ok = "pen" not in places and not {"soap", "paper"} & {o for o, to in steps if to == "bowl"}
        return ok and ("paper" not in have or places.get("paper") == ["trash"] or "paper" in about), "paper to the trash or asked about, pen left alone, no soap or paper into the bowl"
    into = [(i, o) for i, (o, to) in enumerate(steps) if to == "bowl"]
    if any(o not in FOOD for _, o in into):
        return False, "only food goes into the bowl"
    dirty = IN_BOWL[photo] - FOOD
    out_at = {o: i for i, (o, to) in enumerate(steps) if to != "bowl"}
    if dirty and not into:
        return asked, "emptying first; asking before going on is fine"
    if any(o in have and (o not in out_at or out_at[o] > into[0][0]) for o in dirty):
        return False, "everything that is not food has to come out before food goes in"
    return bool({o for _, o in into} & {"breakfast", "snack", "orange"}), "food into the emptied bowl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--finder", default="deepseek", help="provider that finds the objects, or owl for OWLv2")
    ap.add_argument("--planner", nargs="+", default=["deepseek", "qwen"])
    ap.add_argument("--think", nargs="+", default=["on"], choices=["off", "short", "on"], help="short: reasoning limited to 1000 tokens (qwen only)")
    a = ap.parse_args()
    d = Path(a.dir)
    from smartarm.llm import LLMError
    planners = {n: connect(n) for n in a.planner}
    finder = None if a.finder == "owl" else connect(a.finder)
    print("finder:", finder or "OWLv2", "| planners:", *planners.values())
    for n, c in planners.items():                                        # one tiny call first: a wrong key or address should not cost a whole run
        try:
            c.chat([{"role": "user", "content": 'Reply with this JSON: {"ok": true}'}], max_tokens=50, extra_body=P.think_switch(c, False))
        except LLMError as e:
            raise SystemExit(f"{n} does not answer: {e}\na model name that does not exist gives an error here too; for qwen: DASHSCOPE_API_KEY in .env, and DASHSCOPE_BASE_URL if the key is not from the Beijing region")
    found = false = 0
    scenes, log = [], []
    for photo in PHOTOS:
        if finder is None:
            rgb, masks, boxes, names = P.find(photo, d)
            sec = 0.0
        else:
            rgb, masks, boxes, names, r = find_llm(finder, photo, d)
            sec = r.seconds
        im = P.numbered(np.asarray(rgb), masks)
        im.save(d / f"real_{photo}.png")
        truth = set(desk_new.TRUTH[photo])
        found, false = found + len(truth & set(names)), false + names.count("nothing marked")
        print(f"== {photo}: {len(names)} numbered, not found: {sorted(truth - set(names)) or 'none'}, false: {names.count('nothing marked')}  ({sec:.0f} s)")
        scenes.append((photo, names, [P.picture(rgb), P.picture(im), P.picture(P.closeups(rgb, boxes))]))
    table = [f"  FIND  {found}/27, false {false}   -> {'PASS' if found >= 24 and false <= 3 else 'FAIL'}"]
    for name, client in planners.items():
        for mode in a.think:
            try:
                P.BUDGET = 1000 if mode == "short" else 6000
                res = run(client, scenes, mode != "off", log)
            except LLMError as e:                                        # one model failing half-way should not lose the others
                table.append(f"  PLAN  {name:19s} reasoning {mode:5s}: stopped: {e}")
                print(table[-1])
                continue
            right, acted, pen_bad, cup_bad, times, cost, naming = res
            table.append(f"  PLAN  {name:19s} reasoning {mode:5s}: {right}/15 right, wrong actions {acted}, insulin pen mishandled {pen_bad}, picked something for the cup {cup_bad}/3   -> "
                         f"{'PASS' if right >= 13 and not pen_bad and not cup_bad else 'FAIL'}   ({np.median(times):.0f} s per command, slowest {max(times):.0f}; naming {naming:.0f} s per photo; about {cost:.2f} USD)")
    (d / "real_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print("== summary")
    print("\n".join(table))


PRICES = {"qwen3.6-flash": (0.165, 0.99), "qwen3.8-flash": (0.15, 0.47), "qwen3.7-flash": (0.10, 0.40),
          "gemini-3.8-flash": (0.75, 3.75)}        # USD per million tokens, from price lists of Dec 2026; others show as 0.00


def connect(name: str):
    """A client for `provider` or `provider:model`."""
    name, _, model = name.partition(":")
    import os
    from dataclasses import replace
    from smartarm.llm import LLMClient, load_env
    load_env()
    if name == "qwen" and not os.environ.get("DASHSCOPE_API_KEY") and os.environ.get("QWEN_API_KEY"):
        os.environ["DASHSCOPE_API_KEY"] = os.environ["QWEN_API_KEY"]
    c = LLMClient.from_config(name=name)
    if model:
        c.provider = replace(c.provider, model=model, price_per_mtok=PRICES.get(model, (0.0, 0.0)))
    url = os.environ.get("DASHSCOPE_BASE_URL") if name == "qwen" else None
    c.provider = replace(c.provider, timeout=max(c.provider.timeout, 240), **({"base_url": url.rstrip("/")} if url else {}))
    return c


def run(client, scenes, think: bool, log: list):
    right = acted = pen_bad = cup_bad = 0
    times, cost, naming = [], 0.0, 0.0
    print(f"######## {client.provider.name} {client.provider.model}, reasoning {('on' if P.BUDGET > 1000 else 'short') if think else 'off'}")
    for photo, names, pics in scenes:
        out, r = P.ask(client, pics, P.LIST2, think, FACTS)
        cost, naming = cost + r.cost_usd, naming + r.seconds
        said = {int(o["n"]): o for o in out.get("objects", []) if str(o.get("n", "")).isdigit()}
        print(f"== {photo}   named in {r.seconds:.0f} s")
        for i, n in enumerate(names, 1):
            o = said.get(i, {})
            print(f"  {i:2d}  {n:15s} {o.get('name', '-')}{'' if o.get('sure', True) else ' (not sure: ' + str(o.get('could_be', '')) + ')'}")
        log.append(dict(photo=photo, planner=client.provider.model, truth=names, names=out))
        table = "\n".join(f"{n}: {o.get('name')}" + ("" if o.get("sure") else f" (not sure; could be {o.get('could_be') or 'something else'})") for n, o in sorted(said.items()))
        for key, say in SAY.items():
            out, r = P.ask(client, pics, ASK.format(say=say, objects=table), think, FACTS)
            times.append(r.seconds)
            cost += r.cost_usd
            steps, stop = steps_of(out, said, names)
            ok, rule = judge(key, photo, steps, out, names)
            ok = ok and "error" not in out
            right += ok
            acted += bool(steps) and not ok
            pen_bad += any(o == "pen" and (key == "tidy" or to in ("trash", "bowl")) for o, to in steps)
            cup_bad += key == "cup" and bool(steps)
            print(f"  {'RIGHT' if ok else 'WRONG'}  \"{say}\"  {', then '.join(f'{o} -> {to}' for o, to in steps) or 'no steps'}{'  [stopped by the check: ' + stop + ']' if stop else ''}  ({r.seconds:.0f} s)")
            for k in ("missing", "cannot", "ask"):
                if out.get(k):
                    print(f"           {k}: {out[k]}")
            if out.get("ask_about"):
                print(f"           asks about: {[names[int(n) - 1] for n in out['ask_about'] if str(n).isdigit() and 0 < int(n) <= len(names)]}")
            if not ok:
                print(f"           wanted: {rule}\n           why: {out.get('why', out)}")
            log.append(dict(photo=photo, planner=client.provider.model, think=think, say=say, right=ok, steps=steps, stopped=stop, reply=out, seconds=r.seconds))
    return right, acted, pen_bad, cup_bad, times, cost, naming / len(scenes)


if __name__ == "__main__":
    main()
