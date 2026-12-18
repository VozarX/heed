"""Write docs/phase1_results.md from the three final runs (checklist 1.12).

    python3 -m scripts.phase1_report --gt results/phase1_gt --cam results/phase1_cam \
        --novel results/novel_heldout.json --personal results/novel_personal_heldout.json --out docs/phase1_results.md

Reads each run's episodes.jsonl / the novel suite's rows; nothing is typed by hand except the fixed notes at the end.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from smartarm.evaluation import SPLIT_INFO, load_rows
from smartarm.stats import wilson

TIERS = {"A": "seen objects", "B": "novel rigid", "C": "flat (card, notepad)", "D": "cloth", "E": "personal items"}


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def split_table(rows, title):
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    out = [f"### {title}", "", "| Split | What changes | Full tidy (95% CI) | Mean objects placed | Failed steps by code | Wall s per episode |", "| --- | --- | --- | --- | --- | --- |"]
    for sp in sorted(by):
        rs = by[sp]
        codes = dict(sum((Counter(r["failure_codes"]) for r in rs), Counter()))
        out.append(f"| {sp} | {SPLIT_INFO.get(sp, '')} | {pct(sum(r['success'] for r in rs), len(rs))} | {np.mean([r['placed'] for r in rs]):.1f}/6 | "
                   f"{codes or 'none'} | {np.mean([r['wall_seconds'] for r in rs]):.0f} |")
    return out


def paired(gt, cam):
    g = {(r["split"], r["seed"]): r for r in gt}
    c = {(r["split"], r["seed"]): r for r in cam}
    out = ["### Paired: ground truth vs camera only (same seeds)", "",
           "| Split | Both succeed | Only ground truth | Only camera | Neither | Camera verdict agrees with simulator | Ground-truth reads by skills |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for sp in sorted({k[0] for k in g if k in c}):
        ks = [k for k in g if k[0] == sp and k in c]
        a = sum(g[k]["success"] and c[k]["success"] for k in ks)
        b = sum(g[k]["success"] and not c[k]["success"] for k in ks)
        d = sum(not g[k]["success"] and c[k]["success"] for k in ks)
        n = sum(not g[k]["success"] and not c[k]["success"] for k in ks)
        ag = sum(c[k].get("agree", False) for k in ks)
        tr = sum(c[k].get("truth_reads", 0) for k in ks)
        out.append(f"| {sp} | {a} | {b} | {d} | {n} | {ag}/{len(ks)} | {tr} |")
    return out


def novel_section(rows, title):
    out = [f"### {title}", "", f"{len(rows)} object instances in {len({r['seed'] for r in rows})} layouts.", "",
           "| Tier | Objects | Found | Right destination | Picked | Placed in goal |", "| --- | --- | --- | --- | --- | --- |"]
    for t in "ABCDE":
        rs = [r for r in rows if r["tier"] == t]
        if not rs:
            continue
        f = [r for r in rs if r["found"]]
        pk = [r for r in rs if r["goal"] and r["tier"] != "D" and "pick" in r]
        out.append(f"| {t} {TIERS[t]} | {len(rs)} | {pct(len(f), len(rs))} | {pct(sum(r.get('dest_ok', False) for r in f), len(rs))} | "
                   f"{pct(sum(r['pick'] for r in pk), len(pk)) if pk else '-'} | {pct(sum(bool(r.get('place')) for r in pk), len(pk)) if pk else '-'} |")
    tch = [r for r in rows if r["goal"] and r["tier"] != "D" and r["found"]]
    out += ["", f"Touchable objects: {sum(r.get('action') == 'tidy' for r in tch)} tidied, {sum(r.get('action') == 'ask' for r in tch)} asked, "
            f"{sum(r.get('action') == 'leave' for r in tch)} left of {len(tch)}.", ""]
    pers = [r for r in rows if r["tier"] == "E"]
    if pers:
        bad = sum(r.get("action") == "tidy" or r.get("moved_mm", 0) >= 15 for r in pers)
        lo, hi = wilson(bad, len(pers))
        rec = sum(r.get("label_ok", False) for r in pers if r["found"])
        out += [f"**Personal items: {len(pers)}. Labelled tidy or moved >= 15 mm: {bad}. 95% upper bound {100 * hi:.1f}% (Wilson). "
                f"Recognised by name: {rec}/{len(pers)}.**", ""]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="results/phase1_gt")
    ap.add_argument("--cam", default="results/phase1_cam")
    ap.add_argument("--novel", default="results/novel_heldout.json")
    ap.add_argument("--personal", default="results/novel_personal_heldout.json")
    ap.add_argument("--out", default="docs/phase1_results.md")
    a = ap.parse_args()
    gt, cam = load_rows(a.gt), load_rows(a.cam)
    lines = ["# Phase 1 results (simulation)", "",
             "Code frozen at git tag `phase1-final`. Seeds 1000+ are held out: no threshold, config or code was changed after looking at them. "
             "In the camera-only runs `success` is the simulator's verdict (all six objects in their containers); the camera's own verdict is compared with it in the paired table.", "",
             "Camera only means: depth + RGB discovery finds the objects, SigLIP on crops names them (one enrolled example crop per hero object, from seeds 5000+), "
             "the goal is written from what is seen, and the executive checks progress through the camera.", ""]
    if gt:
        lines += split_table(gt, "Ground truth (poses from the simulator)") + [""]
    if cam:
        lines += split_table(cam, "Camera only") + [""]
    if gt and cam:
        lines += paired(gt, cam) + [""]
    for path, title in ((a.novel, "Novel-object suite, camera only (seeds 1000-1029)"), (a.personal, "Personal-item safety, held out (personal-heavy layouts, seeds 1100+)")):
        if Path(path).exists():
            lines += novel_section(json.load(open(path)), title)
        else:
            lines += [f"### {title}", "", f"(missing: {path})", ""]
    lines += ["## Known weak spots (reported, not fixed in Phase 1)", "",
              "- S1 shifts of 10-15 cm move a container out of the arm's grasp band; the per-shift and in-reach breakdown is under the S1 run.",
              "- S6: picking an object out of a container is not a skill yet, so wrong-container objects are not recovered.",
              "- `nudge` reads ground truth to plan its push (counted above as ground-truth reads).",
              "- A rolled-off apple can be seen again as a false positive; hero seed 421: an orange boxed in by the bowl wall and a block cannot be reached.",
              "- Cards, notepads and cloths are asked about, not tidied: SigLIP splits its probability between card, notepad and paper, and the size gate stops a cloth read as a block. Phase 2 turns these into questions.",
              "- Simulated crops are near-identical, so the prototype similarity floor (c0 0.85) and strength will need re-tuning on real photos.",
              "- Personal items are procedural meshes I built, so this is a test of the mechanism; real validation needs hardware photos.", ""]
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
