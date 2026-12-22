"""Phase 1.6 evaluation harness: seeded episodes per test split, logged to disk, summarised with Wilson CIs.

Splits (see docs/architecture.md for the full ladder; the rest arrive with their phases):
  S0  seen objects, fresh layouts
  S1  bowl and bin moved by 2/5/10/15 cm in a random direction (cycled by episode)
  S2  unseen instances: object sizes and colours changed
  S6  resume: start from a partly tidied table (some objects already correct, some in the wrong container)

Seeds: 0-99 development, 100-199 grasp trials, 200-499 tidy tuning, 1000+ evaluation (never tuned on).
An episode is one run of the Executive on the hero goal. Ground-truth mode reads poses from the simulator; camera-only mode (`perception={...}`, 1.12)
finds and names the objects from the overhead camera, writes the goal from what it sees and judges success by the camera, while the row's `success` is
what the simulator says (all six objects in their containers) and `camera_success`/`agree` record the camera's own verdict.
"""
from __future__ import annotations

import copy
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import load_config
from .stats import wilson

SEED_BASE = {"S0": 1000, "S1": 2000, "S2": 3000, "S6": 6000}
SPLIT_INFO = {
    "S0": "seen objects, fresh layouts",
    "S1": "bowl and bin shifted 2/5/10/15 cm",
    "S2": "unseen instances (sizes, colours)",
    "S6": "resume from a partly tidied table",
}
SHIFTS_CM = (2, 5, 10, 15)


# ---- split construction ----------------------------------------------------------------------------------
def make_cfg(split: str, seed: int, base_cfg: dict | None = None, attempt: int = 0) -> tuple[dict, dict]:
    """Config for one episode and a small dict describing what was varied. S0 and S6 use the base scene.
    `attempt` re-draws the S1 shift directions when a layout cannot be found (same seed, next attempt)."""
    cfg = copy.deepcopy(base_cfg or load_config())
    sim, rng = cfg["sim"], np.random.default_rng([seed, attempt])
    variant: dict = {}
    if split in ("S0", "S6"):
        return cfg, variant
    if split == "S1":
        d = SHIFTS_CM[(seed - SEED_BASE["S1"]) % len(SHIFTS_CM)] / 100.0
        t = sim["table"]
        lo = np.array(t["center"][:2]) - np.array(t["half_size"][:2]) + 0.08
        hi = np.array(t["center"][:2]) + np.array(t["half_size"][:2]) - 0.08
        for _ in range(100):
            new = {}
            for name, c in sim["containers"].items():
                a = rng.uniform(0, 2 * math.pi)
                new[name] = np.clip(np.array(c["center"]) + d * np.array([math.cos(a), math.sin(a)]), lo, hi)
            if np.linalg.norm(new["bowl"] - new["bin"]) > 0.16:   # containers must not touch
                break
        for name, c in new.items():
            sim["containers"][name]["center"] = [round(float(c[0]), 4), round(float(c[1]), 4)]
        centers = {k: sim["containers"][k]["center"] for k in new}
        variant = {"shift_cm": round(d * 100), "attempt": attempt, **centers}
    elif split == "S2":
        ranges = {"sphere": (0.89, 1.16), "capsule": (0.9, 1.2), "box": (0.85, 1.2)}
        sizes = {}
        for o in sim["objects"]:
            lo, hi = ranges[o["kind"]]
            f = rng.uniform(lo, hi)
            o["size"] = [round(s * f, 4) for s in o["size"]]
            o["mass"] = round(o["mass"] * f**3, 4)
            o["rgba"] = [round(float(x), 2) for x in rng.uniform(0.1, 0.95, 3)] + [1]
            sizes[o["name"]] = o["size"]
        variant = {"sizes": sizes}
    else:
        raise ValueError(f"unknown split {split!r}")
    return cfg, variant


def prepare_resume(world, rng) -> dict:
    """S6: teleport 3 objects into the container they belong in and 1-2 into the wrong one, then let them settle.
    The returned dict describes the state that actually results (objects can bounce out)."""
    names = list(world.object_cfg)
    rng.shuffle(names)
    correct, wrong = names[:3], names[3 : 3 + int(rng.integers(1, 3))]
    used: Counter = Counter()

    def drop(name: str, container: str) -> None:
        c, k = world.containers[container], used[container]
        used[container] += 1
        if c["shape"] == "circle":
            a = k * 2 * math.pi / 3
            off = 0.022 * np.array([math.cos(a), math.sin(a)])
        else:
            off = np.array([(-0.035, 0.0, 0.035)[k % 3], 0.0])
        z = c["floor_z"] + world.object_cfg[name]["_rest_z"] + 0.012 + 0.03 * k
        world.put_object(name, c["center"][0] + off[0], c["center"][1] + off[1], z, float(rng.uniform(-math.pi, math.pi)))

    for n in correct:
        drop(n, world.object_cfg[n]["goal"])
    other = {"bowl": "bin", "bin": "bowl"}
    for n in wrong:
        drop(n, other[world.object_cfg[n]["goal"]])
    world.step(1.0)
    state = world.tidy_state()
    in_wrong = [n for n, o in world.object_cfg.items() if not state[n] and world.is_in_container(n, other[o["goal"]])]
    return {"start_correct": sorted(n for n, ok in state.items() if ok), "start_wrong_container": sorted(in_wrong)}


# ---- running one episode -------------------------------------------------------------------------------------
_BASE: dict = {}   # per process: the arm and skills for the unmodified scene, reused across episodes


def _arm_and_skills(cfg: dict, reuse: bool):
    from .hardware.sim_arm import SimArm
    from .skills import ClassicalSkills

    if reuse and "arm" in _BASE:
        return _BASE["arm"], _BASE["skills"], False
    arm = SimArm(cfg=cfg)
    skills = ClassicalSkills(arm)
    if reuse:
        _BASE.update(arm=arm, skills=skills)
    return arm, skills, not reuse


_PERC: dict = {}   # per process: the namer (SigLIP enrolled once on the base scene)


def _namer_for(world, perception: dict):
    """The candidate namer for camera-only episodes. siglip: one backend per process, prototypes enrolled once on the unmodified scene (so S2's changed sizes and
    colours really are unseen); colour: the no-model baseline; oracle: the simulator's own names (isolates everything but naming)."""
    from .perception import CandidateNamer, ColourBackend, GenericLocator, LabelSet
    from .perception.worldmodel import SimOracleNamer

    kind = perception.get("namer", "siglip")
    if kind == "oracle":
        return SimOracleNamer(world, LabelSet.from_config(world.cfg))
    if kind == "colour":
        labels = LabelSet.from_config(world.cfg)
        return CandidateNamer(labels, ColourBackend.from_config(world.cfg, labels))
    key = (kind, perception.get("device", "cpu"))
    if key not in _PERC:
        from .perception.backends import enroll, enroll_names, make_siglip_backend, siglip_labels

        cfg = load_config()
        labels = siglip_labels(cfg)
        backend = make_siglip_backend(cfg, labels, device=key[1])
        arm, sk, _ = _arm_and_skills(cfg, reuse=True)
        w = arm.world

        def prepare(sd):
            w.reset(sd)
            sk.recover({})
            return list(w.object_cfg)

        enroll(backend, w, prepare, GenericLocator(w, use_reference=False), enroll_names(cfg), k=int(cfg["naming"]["siglip"].get("shots", 1)))
        _PERC[key] = CandidateNamer(labels, backend)
    return _PERC[key]


def _camera_stack(arm, world, perception: dict):
    """Skills + executive that see the table only through the overhead camera (the same setup as run_tidy --perception)."""
    from .core import Executive
    from .perception import GenericLocator
    from .perception.worldmodel import PerceptionState, WorldModel
    from .skills import ClassicalSkills

    namer = _namer_for(world, perception)
    ref = bool(perception.get("use_reference", False))   # an RGB photo of the empty table: needed to see a 1.5 mm card (S8 T5), off for the hero task
    by_label = lambda: GenericLocator(world, namer=namer, by_label=True, use_reference=ref)
    sk = ClassicalSkills(arm, plan_locate=by_label(), scanner=GenericLocator(world, use_reference=ref), perception_only=True)
    model = WorldModel(world, by_label(), look=lambda: sk.recover({}))
    sk.world_model = model
    return sk, model, Executive(sk.as_dict(), PerceptionState(model))


def run_episode(split: str, seed: int, base_cfg: dict | None = None, perception: dict | None = None, order: str | None = None) -> dict:
    from .core import Executive, GoalGraph
    from .skills import GroundTruthState

    t_wall = time.time()
    row: dict = {"split": split, "seed": seed}
    arm = None
    own = False
    try:
        for attempt in range(20):
            cfg, variant = make_cfg(split, seed, base_cfg, attempt)
            try:
                arm, sk, own = _arm_and_skills(cfg, reuse=split in ("S0", "S6"))
                arm.world.reset(seed)
                break
            except RuntimeError as e:   # shifted containers left no room for the objects: draw new shifts, not a robot failure
                if "collision-free" not in str(e) or split != "S1":
                    raise
                if arm is not None and own:
                    arm.close()
                arm = None
        world = arm.world
        model = None
        if perception:
            sk, model, ex = _camera_stack(arm, world, perception)
        else:
            gt = GroundTruthState(world)
            from .tasks import ground_truth_dossier
            ex = Executive(sk.as_dict(), gt, dossier=ground_truth_dossier(gt, sk))
        if order and order != "naive":     # 2.8: which ready relation to try first
            from .core.ordering import make_orderer, sim_hints
            if perception:
                positions = lambda: {k: tuple(v) for k, v in model.xy.items()}
            else:
                positions = lambda: {n: tuple(p.position[:2]) for n, p in world.object_poses().items()}
            ex.orderer = make_orderer(order, positions, lambda: sim_hints(world))
        row["order"] = order or "naive"
        sk.recover({})
        if split == "S1":
            # can the arm hover over both shifted containers at release height? (the arm's reach, not the planner, decides)
            variant["in_reach"] = all(
                (sol := sk.kin.solve_top_down(np.array([*world.containers[c]["center"], world.containers[c]["rim_z"] + 0.07]))) is not None
                and sol[1] <= sk.max_tilt for c in world.containers)
        if split == "S6":
            variant.update(prepare_resume(world, np.random.default_rng(seed)))
        start = world.tidy_state()
        t0 = world.data.time
        if perception:
            from .perception import tidy_goal
            sk.truth_reads = 0
            targets = model.locator.locate_all()
            goal = tidy_goal(targets, set(world.containers))
        else:
            goal = GoalGraph.from_dict(
                {"goal": [{"rel": "inside", "obj": n, "to": o["goal"]} for n, o in world.object_cfg.items()]},
                objects=set(world.object_cfg), containers=set(world.containers),
            )
        rep = ex.run(goal)
        end = world.tidy_state()
        if perception:
            truth = bool(all(end.values()))
            row.update(camera_success=bool(rep.success), agree=bool(rep.success) == truth, truth_reads=int(getattr(sk, "truth_reads", 0)),
                       seen=sorted(t.id for t in targets), not_tidy=sorted(n for n, v in end.items() if not v))
        row.update(
            variant=variant, success=bool(all(end.values())) if perception else bool(rep.success), placed=sum(end.values()), placed_start=sum(start.values()),
            steps=len(rep.results), failed_steps=len(rep.failures()), replans=rep.replans,
            nudges=sum(r.skill == "nudge" for r in rep.results),
            sim_seconds=round(world.data.time - t0, 1),
            failure_codes=dict(Counter(f.failure_code.value for f in rep.failures() if f.failure_code)),
            unmet=sorted(r.obj for r in rep.unmet),
            # moves that undo or repeat finished work: objects correct at the start and wrong at the end, and
            # pick-ups of objects that were already where they belong
            destructive=sorted(n for n in start if start[n] and not end[n]),
            redundant_picks=sum(1 for r in rep.results if r.skill == "pick" and start.get(r.args.get("object"), False)),
        )
    except Exception as e:  # a crash is a failed episode, never a silent gap
        row.update(success=False, placed=0, error=f"{type(e).__name__}: {e}", failure_codes={"ERROR": 1}, unmet=[],
                   destructive=[], redundant_picks=0, steps=0, failed_steps=0, replans=0, nudges=0, sim_seconds=0.0, variant={})
    finally:
        if own and arm is not None:
            arm.close()
    row["wall_seconds"] = round(time.time() - t_wall, 1)
    return row


# ---- storage and summaries ---------------------------------------------------------------------------------------
def load_rows(out_dir: str | Path) -> list[dict]:
    path = Path(out_dir) / "episodes.jsonl"
    if not path.exists():
        return []
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r["split"], r["seed"])] = r   # a re-run overwrites an older row
    return list(rows.values())


def append_row(out_dir: str | Path, row: dict) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "episodes.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def summarize(rows: list[dict]) -> dict:
    """Per split: success with Wilson 95% CI, mean sim time of successes, failure codes, objects left over."""
    out: dict = {}
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    for split in sorted(by_split):
        rs = by_split[split]
        k = sum(r["success"] for r in rs)
        lo, hi = wilson(k, len(rs))
        ok_times = [r["sim_seconds"] for r in rs if r["success"]]
        s = {
            "n": len(rs), "successes": k, "rate": k / len(rs), "ci": [lo, hi],
            "mean_sim_seconds_success": float(np.mean(ok_times)) if ok_times else None,
            "mean_placed": float(np.mean([r["placed"] for r in rs])),
            "failure_codes": dict(sum((Counter(r["failure_codes"]) for r in rs), Counter())),
            "unmet_objects": dict(sum((Counter(r["unmet"]) for r in rs), Counter())),
            "errors": sum("error" in r for r in rs),
        }
        if any("agree" in r for r in rs):
            cam = [r for r in rs if "agree" in r]
            s["camera"] = {"agree": sum(r["agree"] for r in cam), "n": len(cam), "camera_says_tidy": sum(r["camera_success"] for r in cam),
                           "truth_reads": sum(r.get("truth_reads", 0) for r in cam)}
        if split == "S6":
            s["destructive_moves"] = sum(len(r["destructive"]) for r in rs)
            s["redundant_picks"] = sum(r["redundant_picks"] for r in rs)
            s["mean_objects_to_fix"] = float(np.mean([6 - r["placed_start"] for r in rs]))
        if split == "S1":
            groups, reach = defaultdict(list), defaultdict(list)
            for r in rs:
                groups[r["variant"].get("shift_cm", -1)].append(r["success"])
                reach[r["variant"].get("in_reach", None)].append(r["success"])
            s["by_shift_cm"] = {str(c): [sum(v), len(v)] for c, v in sorted(groups.items())}
            s["by_in_reach"] = {str(c): [sum(v), len(v)] for c, v in reach.items()}
        out[split] = s
    return out


def to_markdown(summary: dict, label: str = "") -> str:
    lines = [f"# Evaluation {label}".rstrip(), "",
             "| Split | What changes | Episodes | Full tidy | 95% CI | Mean objects placed | Sim s per success |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for sp, s in summary.items():
        t = "n/a" if s["mean_sim_seconds_success"] is None else f"{s['mean_sim_seconds_success']:.0f}"
        lines.append(f"| {sp} | {SPLIT_INFO.get(sp, '')} | {s['n']} | {s['successes']}/{s['n']} = {100 * s['rate']:.0f}% | "
                     f"{100 * s['ci'][0]:.0f}-{100 * s['ci'][1]:.0f}% | {s['mean_placed']:.1f}/6 | {t} |")
    for sp, s in summary.items():
        lines += ["", f"## {sp}: {SPLIT_INFO.get(sp, '')}",
                  f"- Failed steps by code: {s['failure_codes'] or 'none'}",
                  f"- Objects left unplaced: {s['unmet_objects'] or 'none'}"]
        if s["errors"]:
            lines.append(f"- **{s['errors']} episodes crashed** (counted as failures): see episodes.jsonl")
        if "camera" in s:
            c = s["camera"]
            lines.append(f"- Camera verdict agrees with the simulator in {c['agree']}/{c['n']} episodes (camera says tidy in {c['camera_says_tidy']}); "
                         f"ground-truth reads by skills (nudge only): {c['truth_reads']}")
        if "by_shift_cm" in s:
            lines.append("- By container shift: " + ", ".join(f"{c} cm {k}/{n}" for c, (k, n) in s["by_shift_cm"].items()))
        if "by_in_reach" in s:
            lines.append("- By whether both containers stay inside the grasp band: " + ", ".join(
                f"{'in reach' if c == 'True' else 'out of reach' if c == 'False' else c} {k}/{n}" for c, (k, n) in s["by_in_reach"].items()))
        if "destructive_moves" in s:
            lines.append(f"- Objects that started correct and ended wrong: {s['destructive_moves']}; "
                         f"redundant pick-ups of finished objects: {s['redundant_picks']}; "
                         f"objects needing a fix at the start: {s['mean_objects_to_fix']:.1f} on average")
    return "\n".join(lines) + "\n"


def write_report(out_dir: str | Path, label: str = "") -> dict:
    rows = load_rows(out_dir)
    summary = summarize(rows)
    Path(out_dir, "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(out_dir, "report.md").write_text(to_markdown(summary, label), encoding="utf-8")
    return summary
