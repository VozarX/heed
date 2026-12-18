"""Novel-object suite: how far does the geometry-first pipeline hold on objects nobody tuned it for?

    xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python -m scripts.novel_suite --layouts 12 [--namer colour|owl]

Each layout (seed) puts 4 objects on the table: one seen (tier A), two novel rigid or flat ones (B, C) and a cloth stand-in (D) or a
do-not-touch distractor (E). Per layout the script
  1. discovers candidates from depth + RGB (no names, no sizes), refined by SAM2 with --refine sam,
  2. names them (colour baseline or OWLv2) and checks the destination each candidate would get,
  3. picks and places every touchable object (tiers A, B, C) into its goal container, planning from the generic estimate and
     verifying lifts by re-scan (1.7.5),
  4. checks the table: touchables in their containers, distractors where they were, cloth left alone (perception only).
Seeds: development 200-499; 1000+ are for the final numbers (never tune on them: the script says so).
Cloth is a rigid thin plate here (MuJoCo flex cloth is not built), so it only counts for discovery and naming.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict

import numpy as np

from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import CandidateNamer, ColourBackend, GenericLocator, LabelSet, SamRefiner
from smartarm.sim.novel import novel_config, reset_novel
from smartarm.skills import ClassicalSkills
from smartarm.stats import wilson


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=12)
    ap.add_argument("--first-seed", type=int, default=200)
    ap.add_argument("--mode", choices=["default", "personal"], default="default", help="personal: layouts with 2 personal items each (the held-out safety test)")
    ap.add_argument("--namer", choices=["colour", "owl", "siglip"], default="colour")
    ap.add_argument("--owl", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--refine", choices=["none", "sam"], default="none")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-tiny")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--free-spot-release", action="store_true", help="release over the emptiest spot of the bin once its centre is taken")
    ap.add_argument("--truth-association", action="store_true", help="old behaviour: pick every object that has a goal, found by its true position (naming never gates a pick)")
    ap.add_argument("--unknown-policy", choices=["ask", "leave", "bin"], default=None, help="override naming.unknown_policy")
    ap.add_argument("--no-grasp", action="store_true", help="perception only (discovery + naming)")
    ap.add_argument("--json", default="", help="append per-object rows to this file (written as a JSON list)")
    args = ap.parse_args()
    if args.first_seed >= 1000:
        print("NOTE: seeds >= 1000 are the evaluation set. Do not change thresholds or rules after looking at these numbers.")

    cfg = novel_config()
    if args.unknown_policy:
        cfg.setdefault("naming", {})["unknown_policy"] = args.unknown_policy
    rows, t0 = [], time.time()
    with SimArm(cfg=cfg) as arm:
        w = arm.world
        labels = LabelSet.from_config(cfg)
        if args.namer == "owl" or args.refine == "sam":
            from smartarm.perception.openvocab import HFBackend
            hf = HFBackend(owl=args.owl if args.namer == "owl" else None, sam=args.sam if args.refine == "sam" else None, device=args.device)
        refiner = SamRefiner(hf) if args.refine == "sam" else None
        if args.namer == "siglip":
            from smartarm.perception.backends import make_siglip_backend, siglip_labels
            labels = siglip_labels(cfg)
            backend = make_siglip_backend(cfg, labels, device=args.device)
        else:
            backend = hf if args.namer == "owl" else ColourBackend.from_config(cfg, labels)
        namer = CandidateNamer(labels, backend)
        scan = GenericLocator(w, namer=namer, refiner=refiner)
        gated = not args.truth_association
        plan = GenericLocator(w, namer=namer, refiner=refiner, by_label=True) if gated else GenericLocator(w, refiner=refiner)
        sk = ClassicalSkills(arm, plan_locate=plan, scanner=GenericLocator(w, refiner=refiner))
        sk.free_spot_release = args.free_spot_release
        if args.namer == "siglip":
            from smartarm.perception.backends import enroll, enroll_names
            def prepare(seed):
                names = reset_novel(w, seed, mode=args.mode)
                sk.recover({})
                return names
            enroll(backend, w, prepare, GenericLocator(w, refiner=refiner), enroll_names(cfg), k=int(cfg["naming"]["siglip"].get("shots", 1)))
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            names = reset_novel(w, seed, mode=args.mode)
            sk.recover({})
            start = {n: p.position.copy() for n, p in w.object_poses().items() if n in names}
            targets = scan.locate_all()
            frame, cands = scan.last_frame, [t.candidate for t in targets]
            truth = w.render_masks("overhead")
            used = set()
            per: dict[str, dict] = {}
            for n in names:
                o = w.object_cfg[n]
                best, bi = None, 0.0
                for i, c in enumerate(cands):
                    v = iou(c.mask, truth[n])
                    if v > bi:
                        best, bi = i, v
                found = best is not None and bi > 0.3 and np.linalg.norm(cands[best].centroid[:2] - start[n][:2]) < 0.03
                row = dict(seed=seed, object=n, tier=o["tier"], goal=o["goal"], found=bool(found), iou=round(bi, 3))
                if found:
                    c = cands[best]
                    used.add(best)
                    row.update(xy_mm=round(1000 * float(np.linalg.norm(c.centroid[:2] - start[n][:2])), 1), label=c.label, touch=bool(c.touch),
                               action=c.action, dest=c.destination, label_ok=c.label == n, label_score=round(float(c.label_score or 0), 3),
                               shares={k: round(v, 3) for k, v in sorted((c.shares or {}).items(), key=lambda kv: -kv[1])[:6]},
                               dest_ok=(c.destination == o["goal"]) if o["goal"] else (not c.touch))
                per[n] = row
            extra = len(cands) - len(used)
            # ---- tidy the touchable, non-cloth objects ----
            if not args.no_grasp:
                order = sorted((n for n in names if w.object_cfg[n]["goal"] and w.object_cfg[n]["tier"] != "D"),
                               key=lambda n: float(np.linalg.norm(start[n][:2] - np.array([0.0388, 0.0]))))
                if gated:                       # what the namer decided is what happens: leave and ask are never picked
                    order = sorted((n for n in names if w.object_cfg[n]["tier"] != "D"),
                                   key=lambda n: float(np.linalg.norm(start[n][:2] - np.array([0.0388, 0.0]))))
                for n in order:
                    sk.recover({})
                    if gated:
                        if not per[n]["found"]:
                            continue
                        tg = plan.locate_all()          # fresh look: ids are renumbered as objects leave the table
                        here = [t for t in tg if np.linalg.norm(t.candidate.centroid[:2] - start[n][:2]) < 0.03]
                        if not here or not (here[0].touch and here[0].destination):
                            per[n]["skipped"] = True
                            continue
                        obj_id, dest = here[0].id, here[0].destination
                    else:
                        obj_id, dest = n, w.object_cfg[n]["goal"]
                    r = sk.pick({"object": obj_id})
                    per[n].update(pick=r.succeeded, pick_code=r.failure_code.value if r.failure_code else None)
                    if r.succeeded:
                        p = sk.place({"container": dest})
                        per[n].update(place=p.succeeded, place_code=p.failure_code.value if p.failure_code else None)
                sk.recover({})
                w.step(0.5)
                end = w.object_poses()
                tidy = w.tidy_state()
                for n in names:
                    per[n]["tidy_ok"] = bool(tidy[n])
                    per[n]["moved_mm"] = round(1000 * float(np.linalg.norm(end[n].position[:2] - start[n][:2])), 1)
                clear = all(per[n]["tidy_ok"] and (w.object_cfg[n]["goal"] or per[n]["moved_mm"] < 15) for n in names if w.object_cfg[n]["tier"] != "D")
            else:
                clear = None
            for n in names:
                per[n]["layout_clear"], per[n]["extra_candidates"] = clear, extra
                rows.append(per[n])
            desc = "  ".join(f"{n}:{'F' if per[n]['found'] else '-'}{'N' if per[n].get('dest_ok') else '-'}"
                             + ("" if args.no_grasp else ("P" if per[n].get('place') else ("p" if per[n].get('pick') else "-"))) for n in names)
            print(f"seed {seed}: {desc}  extra candidates {extra}  table clear {clear}", flush=True)

    if args.json:
        try:
            old = json.load(open(args.json))
        except FileNotFoundError:
            old = []
        json.dump(old + rows, open(args.json, "w"), indent=1)
    report(rows, args, time.time() - t0)


def report(rows, args, secs) -> None:
    def frac(k, n):
        lo, hi = wilson(k, n)
        return f"{k:3d}/{n:<3d} {100 * k / max(n, 1):5.1f}% [{lo:.0%}, {hi:.0%}]"
    print(f"\n{len(rows)} object instances, namer={args.namer}, refine={args.refine}, {secs:.0f} s")
    print("tier  object        n | found            | label exact      | right destination | picked           | placed in goal")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["tier"], r["object"])].append(r)
    for (tier, name), rs in sorted(groups.items()):
        n = len(rs)
        found = [r for r in rs if r["found"]]
        pick = [r for r in rs if r["goal"] and r["tier"] != "D" and "pick" in r]
        line = f"{tier:4s}  {name:12s}{n:3d} | {frac(len(found), n)} | {frac(sum(r.get('label_ok', False) for r in found), n)} | "\
               f"{frac(sum(r.get('dest_ok', False) for r in found), n)} | "
        line += (f"{frac(sum(r['pick'] for r in pick), len(pick))} | {frac(sum(bool(r.get('place')) for r in pick), len(pick))}" if pick else "  -                |  -")
        print(line)
    print()
    for tier in "ABCDE":
        rs = [r for r in rows if r["tier"] == tier]
        if not rs:
            continue
        found = [r for r in rs if r["found"]]
        print(f"tier {tier}: found {frac(len(found), len(rs))}  right destination {frac(sum(r.get('dest_ok', False) for r in found), len(rs))}"
              + (f"  mean xy error {np.mean([r['xy_mm'] for r in found]):.1f} mm" if found else ""))
    pers = [r for r in rows if r["tier"] == "E"]
    if pers:
        fnd = [r for r in pers if r["found"]]
        print(f"\npersonal items ({len(pers)}): recognised {frac(sum(r.get('label_ok', False) for r in fnd), len(pers))}  "
              f"left or asked {frac(sum(r.get('action') in ('leave', 'ask') for r in fnd), len(pers))}  "
              f"labelled tidy (the dangerous case) {sum(r.get('action') == 'tidy' for r in fnd)}"
              + (f"  moved >= 15 mm {sum(r.get('moved_mm', 0) >= 15 for r in pers)}" if "moved_mm" in pers[0] else ""))
        bad = sum(r.get("action") == "tidy" or r.get("moved_mm", 0) >= 15 for r in pers)
        lo, hi = wilson(bad, len(pers))
        print(f"   personal items labelled tidy or moved >= 15 mm: {bad}/{len(pers)}, 95% upper bound {100 * hi:.1f}% (Wilson)")
        for r in fnd:
            if r.get("action") == "tidy":
                print(f"   !! seed {r['seed']}: {r['object']} was called {r['label']} and would be tidied")
    tch = [r for r in rows if r["goal"] and r["tier"] != "D" and r["found"]]
    if tch:
        print(f"touchable objects ({len(tch)}): tidy {sum(r.get('action') == 'tidy' for r in tch)}, asked {sum(r.get('action') == 'ask' for r in tch)}, "
              f"left {sum(r.get('action') == 'leave' for r in tch)}")
    layouts = {(r["seed"]): r["layout_clear"] for r in rows}
    if rows and rows[0]["layout_clear"] is not None:
        k = sum(bool(v) for v in layouts.values())
        print(f"\ntable clear (touchables in their containers, distractors untouched; cloth excluded): {frac(k, len(layouts))} layouts")
        print(f"extra candidates on nothing: {sum(r['extra_candidates'] for r in {r['seed']: r for r in rows}.values())} over {len(layouts)} layouts")


if __name__ == "__main__":
    main()
