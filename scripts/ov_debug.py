"""Why is an object not found, or given the wrong name? Prints every candidate box that survives the filters, how it splits among
the names (shares), and which name the assignment gave it.

    python3 -m scripts.ov_debug --seed 100 --count 10 --only-missing     # scan layouts, show details only where a name is missing
    python3 -m scripts.ov_debug --seed 100 --prompt blue_block="a blue cube"
"""
from __future__ import annotations

import argparse

from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import OpenVocabDetector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--only-missing", action="store_true")
    ap.add_argument("--prompt", action="append", default=[], help="name=text, repeatable")
    ap.add_argument("--min-share", type=float, default=0.3)
    args = ap.parse_args()
    prompts = dict(p.split("=", 1) for p in args.prompt)

    with SimArm() as arm:
        w = arm.world
        det = OpenVocabDetector(list(w.object_cfg), prompts=prompts, min_share=args.min_share)
        short = {n: "".join(x[0] for x in n.split("_")) + n.split("_")[0][1:3] for n in det.vocabulary}
        for seed in range(args.seed, args.seed + args.count):
            w.reset(seed)
            frame = w.render("overhead")
            truth = w.render_masks("overhead")
            taken = det.assign(frame.rgb)
            missing = [n for n in det.vocabulary if n not in taken]
            if args.only_missing and not missing:
                print(f"seed {seed}: all found")
                continue
            # which real object does each candidate box sit on (by mask overlap), for reading the table
            def on(box):
                x0, y0, x1, y1 = (int(round(v)) for v in box)
                best = max(truth, key=lambda n: truth[n][max(y0, 0):y1, max(x0, 0):x1].sum())
                return best if truth[best][max(y0, 0):y1, max(x0, 0):x1].sum() > 20 else "-"
            print(f"\n=== seed {seed}   missing: {missing or 'none'}   (box area <= {det.max_box_area_frac:.1%} of image, min share {det.min_share})")
            print(f"{'box':26s} {'sits on':13s} {'objectness':>10s}  best two names (share)                  assigned")
            for r in sorted(det.last_table, key=lambda r: -r["objectness"]):
                top = sorted(r["shares"].items(), key=lambda kv: -kv[1])[:2]
                tops = ", ".join(f"{n} {s:.2f}" for n, s in top)
                print(f"{str(r['box']):26s} {on(r['box']):13s} {r['objectness']:10.2f}  {tops:38s} {r['name'] or ''}")


if __name__ == "__main__":
    main()
