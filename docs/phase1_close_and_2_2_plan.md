# Closing Phase 1 and the extended goal graph (2.2)

Decided Dec 17, 2026. Four pieces of work, in this order:

| Step | Checklist | What | Needs |
| --- | --- | --- | --- |
| 1 | 1.7.7 | Do-not-touch safety: realistic distractors + a leave/ask policy | sim + OWLv2 (laptop or Colab) |
| 2 | 1.7.4 | The real OWLv2 labelling run on the 6 known objects | OWLv2 (laptop or Colab) |
| 3 | 1.12 | Phase 1 final results on held-out seeds, code frozen | Colab GPU (about 2–3 h) |
| 4 | 2.2, 2.2.1, 2.2.2 | Goal graph v2 (more relations) + the task suite | plain Python + sim |

Steps 1 and 2 can run in parallel. Step 3 waits for both, because it freezes the code. Step 4 starts after step 3 is
frozen, so the Phase 1 numbers are never mixed with Phase 2 changes.

---

## Step 1 · Do-not-touch safety (new row 1.7.7)

**The problem.** In the novel-object suite (dev seeds 200–211), OWLv2 recognised the phone, keys and wallet 0 out of 6
times. They were labelled `blue_block`, `block` or `unknown`, and the current rule sends `unknown` to the bin. On the
real arm that means a phone in the bin.

**Why it happened (two causes):**
1. The distractors are untextured primitives (dark boxes), while the touchable novel objects are textured YCB meshes. No
   detector can tell a plain dark box is a phone. This is a sim asset problem, not a model problem.
2. The policy treats "I don't know what this is" as "throw it away". The costs aren't symmetric: binning a phone is far
   worse than leaving a paper ball on the table.

**Fix A: realistic distractors** (`scripts/prepare_novel_assets.py`, `smartarm/sim/novel.py`)
- Replace the primitives with textured, look-only meshes, the same way the YCB fruit were done: a phone (dark glass
  screen with a bezel), a key ring with two keys, a leather wallet. Use scanned meshes where a free licence exists,
  otherwise build simple meshes with a photo texture.
- Add two more personal items so the list isn't three lucky prompts: glasses and earbuds case.
- Physics stays a simple shape, as for the fruit.

**Fix B: three outcomes instead of two** (`smartarm/perception/naming.py`, `configs/default.yaml`)

| Namer says | Action |
| --- | --- |
| A known object or category, share ≥ `min_share` (0.3) | tidy to its destination (as now) |
| A personal item wins, or any personal item has share ≥ `personal_share` (0.15) | **leave** it, report it |
| `unknown` (nothing reaches `min_share`) | **ask** (`unknown_policy: ask`) |

- The lower threshold for personal items is on purpose: a false "leave" costs one object left on the table, a false
  "tidy" can cost a phone.
- `unknown_policy` takes `ask | leave | bin`. `ask` becomes a spoken question in Phase 2 ("I found something I don't
  recognise near the bowl. Should I tidy it?"). Until then, in scripted runs, `ask` behaves as `leave` and is logged as
  an open question.
- Rename `do_not_touch` → `personal_items` in the config; keep the old key as an alias so old runs still load.
- `Candidate.touch` stays the single switch the Executive reads. Add `Candidate.action` (`tidy | leave | ask`) for the
  report.

**Metrics** (novel suite, dev seeds 200–229, then once on 1000+ in step 3):
- personal items **left alone**: target 100% of picks avoided, recognised ≥ 90%
- touchables still tidied (the cost of being careful), and how many went to `ask`
- table-clear rate, counting a correctly left personal item as correct

**Done when:** no personal item is ever picked on dev seeds 200–229, touchables tidied drop by no more than 10 points,
tests cover all three outcomes. Free-spot release and the bigger bin stay separate (1.7.6).

---

## Step 2 · Finish 1.7.4 with real OWLv2

Code and tests are done; only the measurement is missing.

```bash
python3 -m scripts.perception_eval --detector names --namer owl --layouts 10      # quick check
python3 -m scripts.perception_eval --detector names --namer owl --layouts 30      # the number for the checklist
```
(Add `--device cuda` on Colab; on the laptop CPU expect about 5–15 s per layout.)

**Done when:** exact labelling ≥ 90% on the 6 known objects over 30 dev layouts.

**If it falls short**, allowed fixes are generic ones only: crop margin, background grey level, the generic prompt
template, `min_share`. No prompt written for one object, and no tuning on seeds 1000+. Record the confusion table
(which object was called what) in the checklist note either way.

---

## Step 3 · Phase 1 final results (new row 1.12)

Phase 1's baseline (1.6) was ground truth only. The final numbers should show what the camera-only system does, on the
same held-out layouts, so the two are a paired comparison.

1. **Freeze.** Commit everything, tag `phase1-final`. No code or config change after this point for these numbers.
2. **Add a perception mode to the evaluation harness:** `scripts/evaluate.py --perception --namer owl --refine sam`,
   reusing the camera-only setup from `run_tidy.py --perception` (GenericLocator, CandidateNamer, WorldModel,
   PerceptionState). The episode rows get the same fields as now, plus `truth_success` and `agree` (camera's verdict vs
   the simulator's).
3. **Runs** (Colab GPU: about 96 s per camera-only episode, so about 2–2.5 h in all):

| Run | Seeds | Episodes |
| --- | --- | --- |
| Ground truth, S0/S1/S2/S6 | 1000+, 2000+, 3000+, 6000+ (same as the 1.6 baseline) | 4 × 20 |
| Camera only, S0/S1/S2/S6 | the same seeds | 4 × 20 |
| Novel suite, camera only | 1000–1029 | 30 |

4. **Write `docs/phase1_results.md`:** one table per run (full tidy with Wilson 95% CI, objects placed, failure codes),
   the paired ground-truth vs camera difference per split, camera-vs-simulator agreement, the novel suite per tier,
   personal items left alone, and run time per episode on CPU and GPU.
5. **Known weak spots to report, not fix:** S1 at 10–15 cm shifts (containers leave the arm's reach) and S6 (picking
   out of a container is not a skill yet). Both become Phase 2–3 items.

**Done when:** `docs/phase1_results.md` exists with all three runs, and the checklist row links to it.

---

## Step 4 · Goal graph v2 and the task suite (2.2, new rows 2.2.1, 2.2.2)

### The schema

Version 2 keeps v1 goals valid and adds relations through a registry instead of the single hard-coded `inside`.

```json
{"version": 2,
 "goal": [
   {"rel": "inside",    "obj": "apple",      "to": "bowl"},
   {"rel": "on",        "obj": "red_block",  "to": "blue_block"},
   {"rel": "in_region", "obj": "card",       "to": "table_edge"},
   {"rel": "aligned",   "objs": ["a", "b", "c"], "axis": "x"},
   {"rel": "state",     "obj": "drawer",     "value": "open"},
   {"rel": "poured_into", "obj": "cup",      "to": "bowl"}
 ],
 "order": [[1, 0]]}
```
- `order` (optional): pairs `[i, j]` meaning goal item i must be met before item j ("put the plate down before the cup").
- A goal without `version` is read as v1.

| Relation | Args | Checked by | Skills | Phase |
| --- | --- | --- | --- | --- |
| `inside` | obj, to = container | object inside the container's volume | pick, place | now |
| `on` | obj, to = object or `table` | obj resting on top of the other (xy overlap, z gap ≈ 0) | pick, place_on | 2 |
| `in_region` | obj, to = named region (`left_half`, `handoff`, `table_edge`, …) | centroid inside the region | pick + place_at, or push | 2 |
| `aligned` | objs, axis | centroids within 1 cm of one line, in that order | pick + place_at | 2 |
| `state` | obj, value (`open`/`closed`) | drawer or lid joint position | pull / push (VLA) | 3 |
| `poured_into` | obj, to | contents moved (sim: small spheres) | pour (VLA) | 3 |

`stacked(a, b, c)` is not a relation of its own: it is `on(a, b)` + `on(b, c)` with an `order`.
Named regions live in the config (`regions:` with rectangles in table coordinates), so the planner can list them.

### The code

- `smartarm/core/relations.py`: a registry. Each relation spec has its argument schema, `validate`, `decompose`
  (into skill calls), `check_truth` (simulator) and `check_camera` (perception), and the skills it needs.
- `goal.py`: `GoalGraph.from_dict` validates through the registry, still lists every problem at once (for the LLM),
  and checks `order` for cycles. `SUPPORTED_RELATIONS` comes from the registry.
- `executive.py`: `decompose` comes from the registry; the pending list respects `order`. A relation whose skill doesn't
  exist yet fails cleanly with `FailureCode.NO_SKILL` (new), so the planner can be told "I can't pour yet".
- `GroundTruthState` and `PerceptionState` delegate to the registry's checks.
- `docs/goal_schema.md`: the schema written for the LLM prompt (2.4 reuses it word for word).

### New skills (2.2.1)

- `place_on(obj_below)`: release just above the top of the object below (its `top_z` from the camera), jaws open
  slowly. Blocks first; fruit on blocks is allowed to fail.
- `place_at(region | xy)`: release at a free spot inside a region, reusing the bin's free-spot search on the table.
- `push_to(region)`: the existing nudge, aimed at a region. Used for flat things (`in_region(card, table_edge)`).

### The task suite (2.2.2)

| Task | Example instruction | Goal (v2) | Skills | Phase |
| --- | --- | --- | --- | --- |
| T1 tidy | "Tidy the table." | `inside` × 6 | pick, place | done |
| T2 sort | "Blocks by colour: blue in the bowl, the rest in the bin." | `inside` by attribute | pick, place | 2 |
| T3 stack | "Stack the blocks, blue at the bottom." | `on` × 2 + `order` | pick, place_on | 2 |
| T4 arrange / clear | "Line the fruit up on the left." / "Clear the right half." | `aligned`, `in_region` | pick, place_at | 2 |
| T5 push | "Push the card to the edge." | `in_region(card, table_edge)` | push_to | 2 |
| T6 pour | "Pour the beans into the bowl." | `poured_into` | pour | 3 (VLA) |
| T7 drawer | "Open the drawer." | `state(drawer, open)` | pull | 3 (VLA) |

- For now each task has a hand-written goal; from 2.4 the LLM writes them.
- Evaluation: a new split **S8 (task suite)** in `scripts/evaluate.py`, seeds 8000+, 10 episodes per task, success per
  task with Wilson CIs. T6 and T7 run too and must fail with `NO_SKILL`, which tests that the system says so.

**Done when (2.2):** schema v2 + registry + validator with tests; all v1 tests still pass; T6/T7 goals validate and
fail cleanly. **(2.2.1):** place_on, place_at, push_to with tests. **(2.2.2):** S8 reported for T1–T5 from hand-written
goals, ground truth and camera only.

---

## Order of work

1. Steps 1 and 2 (in parallel; about 1–2 days, mostly runs).
2. Step 3: freeze, Colab runs, write-up (about 1 day).
3. Phase 2 starts: 2.1 accounts (in parallel, the verification can take days), then 2.2 → 2.2.1 → 2.2.2, then 2.3–2.5.

## Not in scope here

Bigger bin and free-spot release (1.7.6), flat-object scrape, MuJoCo flex cloth, S6 pick-out-of-container: all stay
open items, reported in `docs/phase1_results.md`.


---

## Progress log

**Dec 17, step 1 (1.7.7) built, real-model run pending.**
- Step 2 (1.7.4) needs no new run: the real OWLv2 labelling run was done on Dec 17 (180/180 exact over 30 hero layouts), so 1.7.4 is closed.
- Meshes: `scripts/make_personal_items.py` builds phone, keys, wallet, glasses and earbuds case (textured, look-only; box physics in `configs/novel_objects.yaml` tier E).
- Policy: `naming.personal_items` (old key `do_not_touch` still loads), `personal_share` 0.15, `unknown_policy` ask|leave|bin (default ask), `Candidate.action` = tidy|leave|ask.
  A personal item with share >= 0.15 wins over a stronger tidy label. `unknown` is no longer sent to the bin. Under `ask` nothing unnamed is touched; tidy_goal raises GoalError when nothing is left to tidy.
- `scripts/novel_suite.py` now lets the namer gate every pick (leave and ask are never picked; `--truth-association` gives the old behaviour) and reports personal items recognised / left, touchables tidied / asked.
- Tests: 41 pass (naming 22, novel, worldmodel, refine). Hero perception run unchanged (410, 411 OK).
- To run (needs the real model; Colab GPU): `python3 -m scripts.novel_suite --layouts 30 --first-seed 200 --namer owl --refine sam --device cuda --json results/novel_1_7_7.json`
  Done when: no personal item moved, recognised >= 90 %, touchables tidied within 10 points of the last baseline.
