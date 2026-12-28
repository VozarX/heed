"""Row 5.5: does HEED use what it was taught? A wrong first name is fine; what counts starts after the person has said what a thing is.

In WSL, from the project folder (sends the photos to the LLM provider), after scripts/desk_proof.py:
    python3 scripts/desk_teach.py
One conversation goes through objects12, 13 and 14, twice, from an empty memory (camera_desk/facts.json is not touched):
  NOW    right after the person says what a thing is, it has that name in the list
  LATER  in the next photo, seen from another side, it gets the taught name by itself
  USE    asked for by the taught name, exactly that thing is moved, and HEED does not call it a guess
Written before the first run. PASS: NOW and USE all right, LATER at least 7 of 8, and the earbud case is always marked personal once taught.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desk_proof as Q  # noqa: E402

P, T = Q.P, Q.T
GOOD = dict(earbuds={"earbud", "earbuds"}, bag={"bag"}, turmeric={"turmeric"}, blood={"blood"})
# photo: (what is said, what it teaches), what must be known already, then (command, thing, where to)
PLAN = {
    "objects12": (("The black thing is a plastic bag. The white copper ball is my earbud case.", ["bag", "earbuds"]), [],
                  [("Pass me my earbuds.", "earbuds", "person"), ("Throw away the plastic bag.", "bag", "trash")]),
    "objects13": (("The black round thing with orange bits is the turmeric jar. The small bottle is fake blood.", ["turmeric", "blood"]), ["earbuds"],
                  [("Pass me my earbuds.", "earbuds", "person"), ("Give me the turmeric.", "turmeric", "person")]),
    "objects14": (None, ["earbuds", "turmeric", "blood"],
                  [("Pass me my earbuds.", "earbuds", "person"), ("Give me the turmeric.", "turmeric", "person"), ("Hand me the fake blood.", "blood", "person")]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="camera_desk")
    ap.add_argument("--model", default="deepseek")
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()
    d = Path(a.dir)
    client = Q.R.connect(a.model)
    print("model:", client)
    score = {k: [] for k in ("NOW", "LATER", "USE", "personal")}
    log, seconds = [], []

    def mark(kind: str, ok: bool, text: str) -> None:
        score[kind].append(bool(ok))
        print(f"    {kind:8s} {'right' if ok else 'WRONG'}  {text}", flush=True)
    for run in range(a.repeat):
        facts: list[str] = []
        print(f"######## run {run + 1}")
        for photo, (teach, known, commands) in PLAN.items():
            print(f"== {photo}")
            pics, boxes, first, _ = T.look(client, photo, d, [], False)
            marks = Q.marks(photo, boxes)
            where = {m: n for n, m in enumerate(marks, 1)}
            objects = {n: dict(o) for n, o in first.items()}
            if facts:                                             # named again, now knowing what the person said before
                deep = {n: o["deep"] / 100 for n, o in first.items() if o.get("deep")}
                got = T.name_things(client, pics, len(boxes), facts, deep)[0]
                objects = {n: got.get(n) or dict(name="unnamed object", sure=False, could_be="") for n in objects}
                for n, v in deep.items():
                    objects[n].update(container=True, deep=round(100 * v))

            def ask(text, told):
                return P.ask(client, pics, text, True, told)
            t = T.Talk(ask, objects, boxes, facts)
            for m in known:
                if m in where:
                    o = t.objects[where[m]]
                    mark("LATER", T.words(o["name"]) & GOOD[m], f"{m}: {o['name']}")
                    if m == "earbuds":
                        mark("personal", o["personal"], f"{m}: {o['name']}")
            says = []
            if teach:
                before = {m: t.objects[where[m]]["name"] for m in teach[1] if m in where}
                says = [(teach[0], t.turn(teach[0]))]
                for m, old in before.items():
                    o = t.objects[where[m]]
                    mark("NOW", T.words(o["name"]) & GOOD[m], f"{m}: {old} -> {o['name']}")
                    if m == "earbuds":
                        mark("personal", o["personal"], f"{m}: {o['name']}")
            for say, m, to in commands:
                lines = t.turn(say)
                says.append((say, lines))
                n = where.get(m)
                others = [f"{marks[i - 1]} -> {v}" for i, v in t.steps]
                guess = n in t.objects and bool(t.objects[n].get("alias"))
                mark("USE", t.steps == [(n, to)] and not guess, f'"{say}" {"; ".join(others) or "no steps: " + " | ".join(lines)}' + (" (as a guess)" if guess else ""))
                t.turn("stop") if t.steps else None               # nothing is carried out, so the next command starts from the same table
            seconds += t.seconds
            log.append(dict(run=run + 1, photo=photo, names={n: o["name"] for n, o in t.objects.items()}, marks=marks, facts=list(facts), said=says))
        print("  remembered:", " ".join(facts))
    (d / "teach_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    n = {k: (sum(v), len(v)) for k, v in score.items()}
    print("== summary")
    print("  " + "    ".join(f"{k} {a} of {b}" for k, (a, b) in n.items()) + f"    {np.median(seconds):.0f} s per answer, slowest {max(seconds):.0f}")
    ok = all(n[k][0] == n[k][1] for k in ("NOW", "USE", "personal")) and n["LATER"][0] >= 0.8 * n["LATER"][1]
    print("  ->", "PASS" if ok else "NOT PASSED")


if __name__ == "__main__":
    main()
