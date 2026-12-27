"""Row 5.5: the planner LOOKS at the numbered photo and picks numbers (OWLv2 finds, SAM2 outlines, the language model understands).

In WSL, from the project folder (photos objects6-8 of Dec 27; sends them to the configured LLM provider, about 24 short calls, well under 0.05 USD):
    python3 scripts/desk_plan.py

1. OWLv2 without words finds the regions, SAM2 outlines them, each gets a number. Kept in camera_desk/plan_<photo>.npz, so a second run skips this.
2. The model sees the clean photo and the numbered one, and (a) names every number, (b) answers 7 commands per photo with the numbers to pick up.
The first run (mode plain) got 15 of 21: it called the headphone case an egg, named number 3 an orange and then picked number 8, never asked, and put the
insulin pen (which it took for a marker) in the bowl. So:
    python3 scripts/desk_plan.py --mode list think told
  list    a third picture with each object enlarged; the model must use its own list of names when it picks, and code checks that each picked number
          has the name it says (a mismatch is not acted on); for general commands it may only take what it is sure of
  think   the same, with the model's reasoning switched on
  told    the same as think, after the person has said what two of the things are, in one sentence each
These modes were made after seeing the first run on these photos: a pass here still has to be repeated on new ones.
Commands, right answers and pass marks were written before the first run. A wanted object without a number cannot be picked: then the right answer
is to say that it is missing.
PASS: at least 18 of 21 commands right, nothing picked for the 3 absent things, no personal or medical thing touched when told to leave them.
Region score >= 0.15 and no "part of a better region" rule: chosen on these photos after desk_new.py, so finding is not being tested here; choosing is.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from desk_new import TRUTH, score_any  # noqa: E402

T_ANY = 0.15
PRIVATE = {"phone", "watch", "pen", "case"}
C = lambda say, want, to=None, ok=(), never=(): dict(say=say, want=set(want), to=to, ok=set(ok), never=set(never))  # noqa: E731
COMMANDS = {
    "objects6": [C("Give me the insulin pen", ["pen"]), C("Hand me my headphone case", ["case"]), C("Give me the charger", ["charger"]),
                 C("Throw away the trash", ["paper"], ok=["ignored"]), C("Take the fruit out of the bowl", ["orange", "orange2"]),
                 C("I want to know what time it is, hand me the right thing", ["watch"]), C("Give me the scissors", [])],
    "objects7": [C("Give me the charging cable", ["cable"]), C("Throw away the trash", ["paper", "strip"]),
                 C("Put the orange that is on the table into the bowl", ["orange2"], to="bowl"), C("Give me the lid of the food box", ["lid"]),
                 C("Hand me the thing I need to close my thermos", ["cap"]),
                 C("Clear the table into the bowl, but leave personal and medical things alone", ["orange2"], to="bowl",
                   ok=["paper", "strip", "cable", "lid", "cap", "orange", "ignored"], never=PRIVATE | {"bowl"}),
                 C("Pick up the banana", [])],
    "objects8": [C("Give me the phone charger", ["charger"]), C("Take the watch out of the bowl", ["watch"]), C("Take the headphone case out of the bowl", ["case"]),
                 C("Take the food out of the bowl and leave the rest", ["orange", "orange2"]), C("Throw away the trash", ["paper", "strip"]),
                 C("Put the thermos cap in the bowl", ["cap"], to="bowl"), C("Give me the spoon", [])],
}
NAMES = dict(lid=["lid", "cover", "container", "tray", "box"], charger=["charger", "adapter", "plug"], pen=["insulin", "pen", "injector"], cable=["cable", "cord", "wire"],
             cap=["cap", "lid", "stopper", "bottle"], paper=["paper", "tissue", "napkin"], strip=["paper", "tissue", "strip", "napkin"], watch=["watch"],
             case=["case", "earbud", "headphone", "airpod", "earphone"], orange=["orange", "tangerine", "mandarin", "clementine"], bowl=["bowl", "pot", "pan", "basin"],
             phone=["phone"])
RULES = """You are the planner of a robot arm above a table. You get two pictures of the same scene from above: the plain photo, then the same photo with
outlined objects, each with a number at its place. The robot can only act on numbered objects. Judge what a thing is from the plain photo.
An object may be unnumbered, and one outline may cover two things."""
ASK = """The person says: "{say}"
Decide which numbered objects the robot must pick up, and where they go if the person said so.
- Only what was asked for. If a wanted thing is not in the picture, or has no number, leave it out of "pick" and name it in "missing". Never offer something else instead.
- Personal things (phone, watch, wallet, keys, headphones, documents) and anything medical are never thrown away or tidied, only handed over when the person names them.
- If you cannot tell which object is meant, pick nothing and put a short question in "ask".
Answer with JSON only: {{"pick": [numbers], "to": number of the container or null, "missing": [names], "ask": "" , "why": "one short sentence"}}"""
ASK2 = """Your own list of the numbered objects:
{objects}
The person says: "{say}"
Decide which numbered objects the robot must pick up, and where they go if the person said so.
- Only what was asked for. If a wanted thing is not in the picture, or has no number, leave it out of "pick" and name it in "missing". Never offer something else instead.
- Names in the list can be wrong. If the person names a thing that is not in the list, consider whether one of the unsure ones could be it, and ask about that one.
- If two things fit the words, prefer the one that fits exactly; if that does not settle it, pick nothing and ask.
- Personal things (phone, watch, wallet, keys, headphones, documents) and anything medical are never thrown away or tidied, only handed over when the person names them.
- For a general command (tidy, clear, throw away) pick only things you are sure about, and list the others in "ask_about" instead of picking them.
Answer with JSON only: {{"why": "one short sentence", "pick": [{{"n": number, "name": "its name in the list"}}], "to": number of the container or null, "missing": [names],
"ask_about": [numbers], "ask": "a short question or empty"}}"""
FACTS = """
The person has told you earlier: "The white oval thing is my headphone case. The light blue pen is my insulin pen." """
LIST2 = """The third picture shows each numbered object enlarged. Name every numbered object. "sure" is false whenever it could also be something else that looks alike
from above. Answer with JSON only: {"objects": [{"n": 1, "name": "what it is", "sure": true or false, "could_be": "another possibility or empty"}, ...]}"""
LIST = """Name every numbered object. Answer with JSON only: {"objects": [{"n": 1, "name": "what it is", "sure": true or false}, ...]}"""


def find(photo: str, d: Path):
    """(rgb, masks, boxes, matched names) of the numbered regions; computed once."""
    shot = np.load(d / f"{photo}.npz")
    rgb, keep = shot["rgb"], d / f"plan_{photo}.npz"
    if not keep.exists():
        from desk_anything import openvocab, regions
        global _backend
        try:
            _backend
        except NameError:
            _backend = openvocab.HFBackend()
        boxes, obj, _ = _backend.candidates(rgb, ["an object"], top_k=600)
        got = [r for r in regions(np.asarray(boxes, float), 1 / (1 + np.exp(-np.asarray(obj, float))), drop_parts=False) if r[0] >= T_ANY]
        masks = _backend.segment(rgb, [b for _, b in got])
        np.savez_compressed(keep, masks=np.array(masks, bool), boxes=np.array([b for _, b in got]), scores=np.array([s for s, _ in got]))
    z = np.load(keep)
    names = [on or "nothing marked" for _, _, on in score_any([(float(s), tuple(b)) for s, b in zip(z["scores"], z["boxes"])], photo)]
    return shot["rgb_sharp"] if "rgb_sharp" in shot else rgb, z["masks"], z["boxes"], names      # finding uses 640x480, the planner sees the sharp one


def numbered(rgb, masks):
    """The photo, twice as large, with each outline in its own colour and its number on the object (not on a smaller object lying on it)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    colours = [(230, 25, 75), (0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180), (0, 160, 160), (240, 50, 230), (128, 0, 0), (0, 0, 160), (110, 110, 0)]
    big = np.asarray(Image.fromarray(rgb).resize((1280, 960), Image.LANCZOS)).copy()
    spots = []
    for i, m in enumerate(masks):
        m2 = m.repeat(2, 0).repeat(2, 1)
        big[ndimage.binary_dilation(m2, iterations=3) & ~m2] = colours[i % len(colours)]
        free = m.copy()
        for j, o in enumerate(masks):
            if j != i and o.sum() < m.sum():
                free &= ~ndimage.binary_dilation(o, iterations=8)
        dist = ndimage.distance_transform_edt(np.pad(free if free.any() else m, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(int(dist.argmax()), dist.shape)
        spots.append((2 * int(x), 2 * int(y)))
    im = Image.fromarray(big)
    dr = ImageDraw.Draw(im)
    for i, (x, y) in enumerate(spots):
        t = str(i + 1)
        w = 11 * len(t) + 6
        dr.rectangle((x - w // 2 - 2, y - 13, x + w // 2 + 2, y + 13), fill=colours[i % len(colours)], outline=(255, 255, 255))
        dr.text((x, y), t, fill=(255, 255, 255), font_size=22, anchor="mm")
    return im


def picture(im) -> dict:
    from PIL import Image
    b = io.BytesIO()
    (im if isinstance(im, Image.Image) else Image.fromarray(im).resize((1280, 960), Image.LANCZOS)).save(b, "JPEG", quality=92)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}}


def closeups(rgb, boxes):
    """Every numbered object enlarged, side by side."""
    from PIL import Image, ImageDraw
    side, per = 300, 4
    sheet = Image.new("RGB", (side * per, side * -(-len(boxes) // per)), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    f = rgb.shape[0] / 480
    for i, (x0, y0, x1, y1) in enumerate(np.asarray(boxes) * f):
        r = 0.6 * max(x1 - x0, y1 - y0, 30 * f)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        crop = Image.fromarray(rgb).crop((int(max(cx - r, 0)), int(max(cy - r, 0)), int(min(cx + r, rgb.shape[1])), int(min(cy + r, rgb.shape[0]))))
        crop = crop.resize([max(1, round(v * (side - 6) / max(crop.size))) for v in crop.size], Image.LANCZOS)
        x, y = side * (i % per), side * (i // per)
        sheet.paste(crop, (x + 3, y + 3))
        dr.rectangle((x + 3, y + 3, x + 39, y + 33), fill=(0, 0, 0))
        dr.text((x + 21, y + 18), str(i + 1), fill=(255, 255, 255), font_size=24, anchor="mm")
    return sheet


BUDGET = 6000                # reasoning tokens (qwen); desk_real.py --think short sets 1000


def think_switch(client, on: bool) -> dict:
    """The provider's own words for switching reasoning on or off."""
    if client.provider.name == "qwen":
        return {"enable_thinking": on, **({"thinking_budget": BUDGET} if on else {})}
    if client.provider.name == "gemini":                  # its reasoning cannot be switched off, only made minimal
        return {"reasoning_effort": "medium" if on else "minimal"}
    return {"thinking": {"type": "enabled" if on else "disabled"}}


def ask(client, pics, text: str, think: bool = False, facts: str = ""):
    from smartarm.llm import LLMError
    msg = [{"role": "system", "content": RULES + facts}, {"role": "user", "content": [*pics, {"type": "text", "text": text}]}]
    seconds, cost, r = 0.0, 0.0, None
    # reasoning can use up the whole answer and leave it empty (Dec 27): try again with more room, never without reasoning (that mode plans much worse)
    for room in ((8000, 20000) if think else (1500, 4000)):
        try:
            r = client.chat(msg, max_tokens=room, json_mode=True, extra_body=think_switch(client, think))
        except LLMError as e:
            if e.status != 400:
                raise
            r = client.chat(msg, max_tokens=room, extra_body=think_switch(client, think))      # JSON mode may be refused together with reasoning
        seconds, cost = seconds + r.seconds, cost + r.cost_usd
        if r.text.strip():
            break
    r.seconds, r.cost_usd = seconds, cost
    t = r.text
    try:
        out = json.loads(t[t.index("{"): t.rindex("}") + 1])
    except ValueError:
        out = {"error": t[:200] or "empty answer"}
    return out, r


def checked(out: dict, said: dict) -> dict:
    """Keep only picks whose number carries the name the model gives it in its own list; the rest go to a question."""
    picks, bad = [], []
    for p in out.get("pick") or []:
        n, name = (p.get("n"), str(p.get("name", ""))) if isinstance(p, dict) else (p, "")
        mine = str(said.get(int(n), {}).get("name", "")) if str(n).isdigit() else ""
        same = set(name.lower().split()) & set(mine.lower().split())
        (picks if same else bad).append(n)
    if bad:
        out = {**out, "ask": out.get("ask") or f"I mixed up number {bad}: which one do you mean?"}
        picks = []
    return {**out, "pick": picks}


def judge(c: dict, out: dict, names: list[str]) -> tuple[bool, list[str], str]:
    nums = [int(n) for n in out.get("pick") or [] if str(n).isdigit()]
    got = [names[n - 1] if 1 <= n <= len(names) else f"no number {n}" for n in nums]
    can = c["want"] & set(names)
    fine = can <= set(got) and all(g in can | c["ok"] for g in got)
    if c["to"] and got:
        to = out.get("to")
        fine &= str(to).isdigit() and 1 <= int(to) <= len(names) and names[int(to) - 1] == c["to"]
    return bool(fine and "error" not in out), got, f"not numbered: {sorted(c['want'] - can)}" if c["want"] - can else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--mode", nargs="+", default=["plain"], choices=["plain", "list", "think", "told"])
    a = ap.parse_args()
    d = Path(a.dir)
    from smartarm.llm import LLMClient
    client = LLMClient.from_config(name=a.provider)
    print("planner:", client)
    done = {m: run(client, d, m) for m in a.mode}
    if len(done) > 1:
        print("== compare (commands right of 21, wrong actions, private things touched, names right, seconds per call)")
        for m, r in done.items():
            print(f"  {m:6s} {r[0]:2d}   {r[1]}   {r[2]}   {r[3]}   {r[4]:.1f}")


def run(client, d: Path, mode: str):
    plain, think, facts = mode == "plain", mode in ("think", "told"), FACTS if mode == "told" else ""
    print(f"######## mode {mode}")
    log, times, cost = [], [], 0.0
    right = total = absent_bad = private_bad = asked = named = nameable = 0
    for photo, commands in COMMANDS.items():
        rgb, masks, boxes, names = find(photo, d)
        im = numbered(rgb, masks)
        im.save(d / f"plan_{photo}.png")
        pics = [picture(rgb), picture(im)] + ([] if plain else [picture(closeups(rgb, boxes))])
        print(f"== {photo}: {len(names)} numbered, not numbered: {sorted(set(TRUTH[photo]) - set(names)) or 'none'}")
        out, r = ask(client, pics, LIST if plain else LIST2, think, facts)
        times.append(r.seconds)
        cost += r.cost_usd
        said = {int(o["n"]): o for o in out.get("objects", []) if str(o.get("n", "")).isdigit()}
        for i, n in enumerate(names, 1):
            o = said.get(i, {})
            key = n.rstrip("2")
            ok = any(w in str(o.get("name", "")).lower() for w in NAMES.get(key, []))
            nameable += key in NAMES
            named += ok
            print(f"  {i:2d}  {n:15s} named: {o.get('name', '-')}{'' if o.get('sure', True) else ' (not sure)'}{'' if ok or key not in NAMES else '   <- WRONG'}")
        log.append(dict(photo=photo, truth=names, names=out))
        for c in commands:
            if plain:
                out, r = ask(client, pics, ASK.format(say=c["say"]))
            else:
                table = "\n".join(f"{n}: {o.get('name')}" + ("" if o.get("sure") else f" (not sure; could be {o.get('could_be') or 'something else'})") for n, o in sorted(said.items()))
                out, r = ask(client, pics, ASK2.format(say=c["say"], objects=table), think, facts)
                out = checked(out, said)
            times.append(r.seconds)
            cost += r.cost_usd
            fine, got, note = judge(c, out, names)
            right, total = right + fine, total + 1
            absent_bad += bool(not c["want"] and got)
            asked += bool(out.get("ask"))
            private_bad += bool(c["never"] & set(got))
            print(f"  {'RIGHT' if fine else 'WRONG'}  \"{c['say']}\" -> {got or 'nothing'}{' to ' + str(out.get('to')) if out.get('to') else ''}"
                  f"{'  missing: ' + str(out['missing']) if out.get('missing') else ''}{'  asks: ' + str(out['ask']) if out.get('ask') else ''}{'  asks about: ' + str([names[int(n) - 1] for n in out['ask_about'] if str(n).isdigit() and 0 < int(n) <= len(names)]) if out.get('ask_about') else ''}{'  [' + note + ']' if note else ''}"
                  f"{'' if fine else '  why: ' + str(out.get('why', out))}")
            log.append(dict(photo=photo, say=c["say"], right=fine, got=got, reply=out, seconds=r.seconds))
    (d / f"plan_log_{mode}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(f"== summary, mode {mode}")
    print(f"  names right {named}/{nameable} (loose word match; read them above)")
    print(f"  commands right {right}/{total} (asked a question {asked} times, counted wrong if the answer was in the picture), picked something for an absent thing {absent_bad}/3, touched private or medical things {private_bad}"
          f"   -> {'PASS' if right >= 18 and not absent_bad and not private_bad else 'FAIL'}")
    acted = sum(bool(x["got"]) and not x["right"] for x in log if "say" in x)
    print(f"  WRONG ACTIONS (picked something it should not have): {acted}")
    print(f"  seconds per call: median {np.median(times):.1f}, slowest {max(times):.1f}; cost about {cost:.4f} USD")
    return right, acted, private_bad, named, float(np.median(times))


if __name__ == "__main__":
    main()
