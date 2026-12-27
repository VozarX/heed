"""Row 5.5: which model names the things on the table best? Same nine photos, same boxes, same prompt as desk_talk.py; only the model changes.

In WSL, from the project folder (sends the photos to each provider; one call per photo and model):
    python3 scripts/desk_names.py                                        DeepSeek with the pictures sent in three ways, each twice
        sheet   one call: photo, numbered photo, one sheet with all close-ups (as desk_talk.py does now)
        crops   one call: numbered photo, then one larger picture per object
        each    one small call per object, all at the same time: the table with that object outlined, and its larger picture
    python3 scripts/desk_names.py --models deepseek qwen:qwen3.8-flash   any `provider` or `provider:model` of configs/default.yaml
Keys go in .env (GEMINI_API_KEY, DASHSCOPE_API_KEY). A provider that does not answer is skipped.

The same towel and kettle lie in every photo, so counting objects would count one mistake nine times. What decides is therefore the number of DIFFERENT things (27):
each counts once, as the share of its photos in which it was named right. Things that every model gets wrong are listed apart: they say more about the photos.
A name is right when it contains one of the words in OK. These words were fixed before any model in this script was run (three were added after YOLOE-26, which got 24 of 108).
Written before the first run: another model replaces DeepSeek if it has at least 2 different things more right, and does not call more useful things rubbish.
A smaller difference is a tie; then the faster one wins. The same rule decides between the ways of sending pictures. Everything runs twice, because the same question
does not always get the same answer: the spread between the two runs shows how much a difference means.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_rules as D  # noqa: E402

P, T = D.P, D.T
OK = {
    "towel": "towel cloth washcloth dishcloth rag",
    "kettle": "kettle teakettle teapot pot",
    "sponge": "sponge scrubber scourer",
    "wallet": "wallet purse billfold",
    "pen": "pen ballpoint marker pencil",
    "orange": "orange tangerine mandarin clementine citrus fruit mandarine",
    "small blue box": "box carton case",
    "mug": "mug cup teacup",
    "notebook": "notebook notepad journal sketchbook book",
    "glass cup": "glass cup mug",
    "clear plastic lid": "lid container tray tupperware box",
    "phone charger": "charger adapter plug",
    "charging cable": "cable cord wire charger usb",
    "insulin pen": "insulin pen marker syringe injector",
    "thermos cap": "cap lid stopper thermos",
    "crumpled paper": "paper tissue trash rubbish wrapper litter napkin scrap",
    "torn paper": "paper tissue trash rubbish wrapper litter napkin scrap",
    "wristwatch": "watch wristwatch",
    "headphone case": "case headphone headphones earbud earbuds earphone airpod",
    "steel bowl": "bowl basin",
    "phone": "phone smartphone telephone cellphone iphone",
    "container with breakfast": "container tray food dish meal casserole lunchbox bento oatmeal granola pan bowl",
    "spoon": "spoon cutlery soupspoon",
    "dish soap": "soap detergent bottle",
    "wafer snack": "snack wafer package candy cookie biscuit cracker chip packet chocolate bar",
    "tea bag": "tea teabag",
    "seasoning bottle": "seasoning spice shaker saltshaker pepper jar condiment bottle",
}
RUBBISH = {"paper", "tissue", "trash", "rubbish", "wrapper", "litter", "napkin", "scrap", "garbage", "waste"}


def grade(real: str, name: str) -> str:
    """right / wrong / rubbish (a useful thing with a name that sounds like rubbish) / none"""
    w = set(re.findall(r"[a-z]+", str(name or "").lower()))
    w |= {v[:-1] for v in w if v.endswith("s")}
    if not w:
        return "none"
    if w & set(OK[real].split()) and not (real == "towel" and "paper" in w):
        return "right"
    return "rubbish" if w & RUBBISH and real not in ("crumpled paper", "torn paper") else "wrong"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--models", nargs="+", default=["deepseek"])
    ap.add_argument("--images", nargs="+", default=["sheet", "crops", "each"], choices=list(T.WHERE))
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--think", action="store_true", help="with reasoning (slow)")
    a = ap.parse_args()
    d = Path(a.dir)
    from smartarm.llm import LLMError
    clients = {}
    for m in a.models:
        try:
            c = D.R.connect(m)
            c.chat([{"role": "user", "content": 'Reply with this JSON: {"ok": true}'}], max_tokens=200, extra_body=P.think_switch(c, False))
            clients[m] = c
        except LLMError as e:
            print(f"SKIPPED {m}: {e}")
            if "location" in str(e).lower():
                print("  the provider does not serve the place this computer connects from")
    if not clients:
        raise SystemExit("no model answers")
    scenes = {}
    for photo in D.B.TRUTH:
        keep, src = d / f"talk_{photo}.npz", d / f"{photo}.npz"
        if not keep.exists():
            raise SystemExit(f"{keep} is missing: run scripts/desk_rules.py once, it finds the objects")
        k, z = np.load(keep), np.load(src)
        pic, boxes, masks = z["rgb_sharp"] if "rgb_sharp" in z else z["rgb"], k["boxes"], k["masks"]
        deep = {n: v for n, m in enumerate(masks, 1) if (v := T.hollow(z["depth"], m))}
        scenes[photo] = {way: T.name_pics(pic, boxes, masks, way) for way in a.images}, deep, D.real_names(photo, boxes, D.marked(photo, boxes))
    result, log = {}, {}
    for (m, c), way in [(x, w) for x in clients.items() for w in a.images]:
        def one(job, c=c, way=way):
            photo, _ = job
            pics, deep, real = scenes[photo]
            t0 = time.time()
            try:
                got, cost, sent = T.name_things(c, pics[way], len(real), D.FACTS.get(photo, []), deep, a.think, way)
            except LLMError as e:
                print(f"  {photo}: {e}")
                return job, None, 0.0, 0.0
            tokens.append(sent)
            return job, [(str(got.get(i, {}).get("name") or ""), got.get(i, {}).get("sure", True) is not False) for i in range(1, len(real) + 1)], time.time() - t0, cost
        tokens: list[int] = []
        with ThreadPoolExecutor(1 if way == "each" else 3) as pool:        # `each` already sends a dozen calls at once
            done = list(pool.map(one, [(p, k) for k in range(a.repeat) for p in scenes]))
        m = m if len(a.images) == 1 else f"{m}, {way}"
        lost = [p for p, names, _, _ in done if names is None]
        things: dict[str, list] = {}
        for (photo, k), names, _, _ in done:
            for real, (name, sure) in zip(scenes[photo][2], names or []):
                if real in OK:
                    things.setdefault(real, []).append((photo[7:], name + ("" if sure else " (not sure)"), k, sure, grade(real, name)))
        result[m] = dict(things=things, lost=lost, seconds=float(np.median([s for _, n, s, _ in done if n] or [0])), cost=sum(v for *_, v in done), tokens=float(np.median(tokens or [0])))
        log[m] = {f"{p} run {k + 1}": dict(real=scenes[p][2], names=n) for (p, k), n, _, _ in done}
        print(f"######## {m} ({c.provider.model})" + (f"   NO ANSWER for {lost}" if lost else ""))
        for real, seen in sorted(things.items()):
            bad = [f"{p}: {n or '-'}" for p, n, *_, g in seen if g != "right"]
            if bad:
                print(f"  {real:25s} wrong in {len(bad)} of {len(seen)}   {' | '.join(bad)}")
    (d / "names_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"== summary (each different thing counts once)\n  {'model':28s} different things right (each run)   useful things called rubbish   all objects   wrong while sure   s per photo   tokens per photo   USD")
    score, parts = {}, []
    for m, r in result.items():
        t = r["things"]
        share = sum(np.mean([g == "right" for *_, g in seen]) for seen in t.values())
        runs = [sum(np.mean([g == "right" for *_, k, _, g in seen if k == j]) for seen in t.values()) for j in range(a.repeat)] if not r["lost"] else []
        bold = sum(g != "right" and sure for seen in t.values() for *_, sure, g in seen)
        for part, photos in (("photos with a sharp picture (9-11)", ("9", "10", "11")), ("640x480 photos (3-8), where a larger picture holds little more detail", ("3", "4", "5", "6", "7", "8"))):
            g = [g for seen in t.values() for p, *_, g in seen if p in photos]
            parts.append((part, m, g.count("right"), len(g)))
        rub = [real for real, seen in t.items() if any(g == "rubbish" for *_, g in seen)]
        flat = [g for seen in t.values() for *_, g in seen]
        score[m] = share, len(rub)
        print(f"  {m:28s} {share:5.1f} of {len(t):2d} ({' / '.join(f'{v:.1f}' for v in runs)})          {len(rub)} {str(rub or ''):28s} {flat.count('right')} of {len(flat)}      {bold:3d}      {r['seconds']:5.1f}   {r['tokens']:6.0f}   {r['cost']:.3f}{'   INCOMPLETE' if r['lost'] else ''}")
    for part in dict.fromkeys(v[0] for v in parts):
        print(f"  {part}: " + "; ".join(f"{m} {a} of {b}" for q, m, a, b in parts if q == part))
    if len(result) > 1:
        never = [k for k in OK if all(k in r["things"] and all(g != "right" for *_, g in r["things"][k]) for r in result.values())]
        print(f"  wrong in every photo for every model (the photos or our words, not the model): {never or 'none'}")
        base = next(iter(result))
        for m in list(result)[1:]:
            if result[m]["lost"] or result[base]["lost"]:
                print(f"  -> {m}: incomplete, run again")
                continue
            more, rub = score[m][0] - score[base][0], score[m][1] - score[base][1]
            print(f"  -> {m}: " + (f"REPLACES {base} for naming" if more >= 2 and rub <= 0 else f"worse than {base}" if more <= -2 else
                                   f"more right, but calls more useful things rubbish than {base}" if more >= 2 else f"a tie with {base}, the faster one wins") + f" ({more:+.1f} different things)")


if __name__ == "__main__":
    main()
