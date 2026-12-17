"""1.7: how accurate are the poses the perception pipeline gives the skills, compared with ground truth?

    python -m scripts.perception_eval --layouts 30                       # perfect masks, perfect depth
    python -m scripts.perception_eval --layouts 30 --depth-noise-mm 2 --grow 2   # 2 mm depth noise, masks 2 px too wide

Per object kind: position error (xy, z), size error, and heading error for boxes and capsules. Target for 1.7: xy within 15 mm.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np
from scipy import ndimage

from smartarm.hardware.sim_arm import SimArm
from smartarm.perception import PerceptionLocator, SimSegmentationDetector
from smartarm.perception.geometry import angle_diff
from smartarm.skills import GroundTruthLocator


class GrownMasks:
    """Wraps a detector and makes its masks `px` pixels too wide, like a loose segmenter."""

    def __init__(self, inner, px: int):
        self.inner, self.px = inner, px

    def detect(self, frame, names):
        out = self.inner.detect(frame, names)
        return {n: (None if m is None else ndimage.binary_dilation(m, iterations=self.px)) for n, m in out.items()}


def _save_overlay(folder: str, seed: int, rgb: np.ndarray, masks: dict, boxes: dict) -> None:
    from pathlib import Path

    from PIL import Image, ImageDraw

    Path(folder).mkdir(parents=True, exist_ok=True)
    # Masks are shown as coloured OUTLINES, never as a tinted fill: the image underneath keeps its true colours. (A tinted fill once
    # made the orange look green and the banana blue in these debug pictures; the renders themselves were right.)
    img = rgb.copy()
    palette = [(255, 0, 255), (0, 255, 255), (255, 255, 255), (0, 0, 0), (255, 128, 0), (0, 160, 0)]
    for i, (n, m) in enumerate(masks.items()):
        if m is not None:
            edge = m & ~ndimage.binary_erosion(m, iterations=2)
            img[edge] = palette[i % len(palette)]
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for n, b in boxes.items():
        d.rectangle(b, outline=(255, 255, 255))
        d.text((b[0] + 2, b[1] + 2), n, fill=(255, 255, 255))
    im.save(Path(folder) / f"layout_{seed}.png")


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def run_geometry(args) -> None:
    """1.7.1: does geometry alone find every object? Discovery recall, false positives, mask IoU and position error per object."""
    from smartarm.perception import SamRefiner, SimPromptSegmenter, TableDiscovery

    names_seen, found, err_xy, ious, extra, splits, fps = defaultdict(int), defaultdict(int), defaultdict(list), defaultdict(list), 0, 0, []
    rng = np.random.default_rng(0)
    with SimArm() as arm:
        w = arm.world
        gt = GroundTruthLocator(w)
        refiner = None
        if args.refine == "oracle":
            refiner = SamRefiner(SimPromptSegmenter(w))
        elif args.refine == "sam":
            from smartarm.perception.openvocab import HFBackend
            refiner = SamRefiner(HFBackend(owl=None, sam=args.sam, device=args.device))
        n_amb, amb_names = 0, []
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            w.reset(seed)
            disc = TableDiscovery.from_world(w, refiner=refiner)
            frame = w.render("overhead", depth=True)
            if args.depth_noise_mm:
                frame = type(frame)(frame.rgb, frame.depth + rng.normal(0, args.depth_noise_mm / 1000, frame.depth.shape).astype(np.float32),
                                    frame.intrinsics, frame.timestamp)
            cands = disc(frame)
            n_amb += sum(c.ambiguous for c in cands)
            truth = w.render_masks("overhead")
            claimed = set()
            for n, tm in truth.items():
                names_seen[n] += 1
                scores = [_mask_iou(c.mask, tm) for c in cands]
                near = [i for i, v in enumerate(scores) if v > 0.1]
                splits += max(0, len(near) - 1)
                if not scores or max(scores) < 0.3:
                    continue
                i = int(np.argmax(scores))
                claimed.update(near)
                found[n] += 1
                if cands[i].ambiguous:
                    amb_names.append((seed, n))
                ious[n].append(scores[i])
                err_xy[n].append(1000 * float(np.linalg.norm(cands[i].centroid[:2] - gt(n).position[:2])))
            for i, c in enumerate(cands):
                if i not in claimed:
                    extra += 1
                    fx = disc.fixtures
                    fps.append((seed, int(c.mask.sum()), tuple(round(1000 * float(v)) for v in c.centroid[:2]), sorted(c.sources)))
    n_obj, n_found = sum(names_seen.values()), sum(found.values())
    print(f"{args.layouts} layouts, depth noise {args.depth_noise_mm} mm, detector: geometry (no names, no object sizes)")
    print(f"{'object':14s} {'recall':>8s} | {'xy mean':>8s} {'xy max':>8s} (mm) | {'mask IoU mean':>13s} {'min':>6s}")
    for n in names_seen:
        e = err_xy[n] or [float('nan')]
        iu = ious[n] or [float('nan')]
        print(f"{n:14s} {found[n]:>3d}/{names_seen[n]:<3d}  | {np.mean(e):8.2f} {np.max(e):8.2f}      | {np.mean(iu):13.3f} {np.min(iu):6.3f}")
    worst = max((max(v) for v in err_xy.values() if v), default=float("nan"))
    print(f"discovery recall {n_found}/{n_obj} = {100 * n_found / max(n_obj, 1):.1f}%   candidates on nothing (false positives): {extra}"
          f"   objects split in two: {splits}")
    if refiner is not None:
        worst_iou = min((min(v) for v in ious.values() if v), default=float("nan"))
        print(f"refine={args.refine}: candidates flagged ambiguous {n_amb} (seed, object): {amb_names[:12]}   worst mask IoU {worst_iou:.3f}"
              f"  ->  {'1.7.2 IoU >= 0.8 met' if worst_iou >= 0.8 else '1.7.2 IoU NOT met'}")
    if fps:
        print("false positives (seed, pixels, centroid xy mm, sources):", fps[:12])
    ok = n_found == n_obj and extra == 0 and worst < 15
    print(f"worst centroid xy error {worst:.1f} mm  ->  {'1.7.1 PASS: recall 100%, no false positives, xy < 15 mm' if ok else '1.7.1 NOT met'}")


def run_naming(args) -> None:
    """1.7.4: discovery finds the objects, the namer labels them. Labelling accuracy per known object, destination accuracy, confusions."""
    import time
    from smartarm.config import load_config
    from smartarm.perception import CandidateNamer, ColourBackend, LabelSet, SamRefiner, SimPromptSegmenter, TableDiscovery

    cfg = load_config()
    ls = LabelSet.from_config(cfg)
    goal = {o["name"]: o["goal"] for o in cfg["sim"]["objects"]}
    if args.namer == "colour":
        backend = ColourBackend.from_config(cfg, ls)
    else:
        from smartarm.perception.openvocab import HFBackend
        backend = HFBackend(owl=args.owl, sam=args.sam if args.refine == "sam" else None, device=args.device)
    namer = CandidateNamer(ls, backend)
    n_cat, tot, exact, sensible, dest, wrong = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(list)
    untouched = 0
    t0 = time.time()
    with SimArm() as arm:
        w = arm.world
        refiner = None
        if args.refine == "oracle":
            refiner = SamRefiner(SimPromptSegmenter(w))
        elif args.refine == "sam":
            refiner = SamRefiner(backend)
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            w.reset(seed)
            disc = TableDiscovery.from_world(w, refiner=refiner)
            frame = w.render("overhead", depth=True)
            cands = namer(frame, disc(frame))
            for n, tm in w.render_masks("overhead").items():
                tot[n] += 1
                scores = [_mask_iou(c.mask, tm) for c in cands]
                if not scores or max(scores) < 0.3:
                    continue
                c = cands[int(np.argmax(scores))]
                exact[n] += c.label == n
                sensible[n] += c.label in (n, ls.object_category.get(n))
                dest[n] += c.touch and c.destination == goal[n]
                untouched += not c.touch
                if c.label != n:
                    wrong[n].append((seed, c.label, round(c.label_score, 2)))
    print(f"{args.layouts} layouts, namer: {args.namer}, refine: {args.refine}, labels: {ls.labels}, min_share {namer.min_share}  ({time.time()-t0:.0f} s)")
    print(f"{'object':14s} {'exact name':>11s} {'name or category':>17s} {'right destination':>18s}   wrong labels (seed, label, share)")
    for n in tot:
        print(f"{n:14s} {exact[n]:>6d}/{tot[n]:<4d} {sensible[n]:>11d}/{tot[n]:<4d} {dest[n]:>12d}/{tot[n]:<4d}   {wrong[n][:5]}")
    N = sum(tot.values())
    e, sn, d = sum(exact.values()), sum(sensible.values()), sum(dest.values())
    print(f"labelling accuracy (exact name) {e}/{N} = {100*e/N:.1f}%   name or category {100*sn/N:.1f}%   destination {d}/{N} = {100*d/N:.1f}%   "
          f"marked do-not-touch: {untouched}")
    print(f"->  {'1.7.4 labelling >= 90% met' if e / N >= 0.9 else '1.7.4 labelling NOT met'} (destination is what the tidy task needs: {100*d/N:.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--depth-noise-mm", type=float, default=0.0)
    ap.add_argument("--grow", type=int, default=0, help="make every mask this many pixels too wide")
    ap.add_argument("--detector", choices=["sim", "openvocab", "geometry", "names"], default="sim",
                    help="sim: the simulator's own masks; openvocab: OWLv2 + SAM2 (name first); geometry: table-plane + height-map discovery (1.7.1)")
    ap.add_argument("--refine", choices=["none", "oracle", "sam"], default="none",
                    help="geometry detector only (1.7.2): sharpen candidate masks with SAM2 (sam), the sim's own masks under the prompt "
                         "pixel (oracle, no model) or not at all")
    ap.add_argument("--namer", choices=["owl", "colour"], default="owl",
                    help="names detector only (1.7.4): OWLv2 on candidate crops (owl) or the no-model colour baseline (colour)")
    ap.add_argument("--owl", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-tiny")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--debug-dir", default="", help="save an image per layout with the detected masks and boxes")
    args = ap.parse_args()
    if args.detector == "geometry":
        return run_geometry(args)
    if args.detector == "names":
        return run_naming(args)

    err = defaultdict(lambda: defaultdict(list))
    missing, missing_names, wrong = 0, defaultdict(int), []
    with SimArm() as arm:
        w = arm.world
        gt = GroundTruthLocator(w)
        if args.detector == "openvocab":
            from smartarm.perception import OpenVocabDetector
            det = OpenVocabDetector(list(w.object_cfg), owl=args.owl, sam=args.sam, device=args.device)
        else:
            det = SimSegmentationDetector(w)
        pl = PerceptionLocator(w, GrownMasks(det, args.grow) if args.grow else det, depth_noise=args.depth_noise_mm / 1000)
        for seed in range(args.first_seed, args.first_seed + args.layouts):
            w.reset(seed)
            masks = {}
            for n in w.object_cfg:
                g, p = gt(n), pl(n)
                masks[n] = pl.last_mask
                if p is None:
                    missing += 1
                    missing_names[n] += 1
                    continue
                if np.linalg.norm(p.position[:2] - g.position[:2]) > 0.015:
                    wrong.append((seed, n, round(1000 * float(np.linalg.norm(p.position[:2] - g.position[:2])))))
                e = err[g.kind]
                e["xy"].append(1000 * np.linalg.norm(p.position[:2] - g.position[:2]))
                e["z"].append(1000 * abs(p.position[2] - g.position[2]))
                e["size"].append(1000 * abs(p.half_width - g.half_width))
                if g.kind != "sphere":
                    period = math.pi if g.kind == "capsule" else math.pi / 2
                    e["yaw"].append(math.degrees(abs(angle_diff(p.yaw, g.yaw, period))))
            if args.debug_dir:
                _save_overlay(args.debug_dir, seed, w.render("overhead").rgb, masks, getattr(det, "last_boxes", {}))
    print(f"{args.layouts} layouts, depth noise {args.depth_noise_mm} mm, masks grown {args.grow} px, not found: {missing}")
    print(f"{'kind':8s} {'n':>4s} | {'xy mean':>8s} {'xy p95':>7s} {'xy max':>7s} (mm) | {'z max':>6s} | {'size max':>8s} | {'yaw p95':>8s}")
    worst = 0.0
    for kind, e in err.items():
        if not e["xy"]:
            continue
        xy = np.array(e["xy"])
        worst = max(worst, xy.max())
        yaw = f"{np.percentile(e['yaw'], 95):7.1f}°" if e["yaw"] else "      -"
        print(f"{kind:8s} {len(xy):4d} | {xy.mean():8.2f} {np.percentile(xy, 95):7.2f} {xy.max():7.2f}      | {max(e['z']):6.1f} | {max(e['size']):8.1f} | {yaw}")
    if missing_names:
        print("not found, by object:", dict(missing_names))
    if wrong:
        print("found but more than 15 mm off (seed, object, mm):", wrong)
    print(f"worst xy error {worst:.1f} mm  ->  1.5 cm target {'MET' if worst < 15 and not missing else 'NOT met'}  (detector: {args.detector})")


if __name__ == "__main__":
    main()
