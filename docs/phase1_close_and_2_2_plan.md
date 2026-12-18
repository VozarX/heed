# Closing Phase 1 and the extended goal graph (2.2)

Decided Dec 17, 2026. Four pieces of work, in this order:

| Step | Checklist | What | Needs |
| --- | --- | --- | --- |
| 1 | 1.7.7 | Personal-item safety: allowlist + LEAVE, CLIP crop classifier, geometry gate (revised Dec 18) | sim + CLIP (laptop CPU) |
| 2 | 1.7.4 | The real OWLv2 labelling run on the 6 known objects | OWLv2 (laptop or Colab) |
| 3 | 1.12 | Phase 1 final results on held-out seeds, code frozen | Colab GPU (about 2–3 h) |
| 4 | 2.2, 2.2.1, 2.2.2 | Goal graph v2 (more relations) + the task suite | plain Python + sim |

Steps 1 and 2 can run in parallel. Step 3 waits for both, because it freezes the code. Step 4 starts after step 3 is
frozen, so the Phase 1 numbers are never mixed with Phase 2 changes.

---

## Step 1 · Personal-item safety (row 1.7.7), revised Dec 18

**What changed.** The first design (recognise personal items, then leave them) can't work. On the real OWLv2 run the true
name of a personal item got a share of only 0.06–0.18 (only the phone was recognised, at 0.18), and every threshold traded
safety against tidying (share ≥ 0.5 reached 0 personal items tidied only by fitting two samples, and cost about 30 points
of tidying). A list of things *not* to touch is only as safe as its weakest recognition. So the rule is turned around:
**tidy only what is confidently on the list of things to tidy; leave everything else.**

Background: Dec 18 research report (KnowNo, APOLLO, TidyBot, ORBIT/CLIP few-shot results). TidyBot measured CLIP on
close-up crops with a short label list at 95.5% top-1, against 45.9% for OWL-ViT; on real photos of keys, wallets and
similar items, 5 example images per object raised CLIP from about 59% to 88%.

**A. Allowlist + LEAVE** (`smartarm/perception/naming.py`, `configs/default.yaml`)
- Each candidate ends in one state: `BOWL`, `BIN`, `LEAVE` (Phase 2 adds `ASK`).
- `BOWL` / `BIN` need all of: the top label is on the tidy list, share ≥ τ, margin over the runner-up ≥ m, and the
  geometry gate (C) passes.
- `BIN` is irreversible, so it needs a stricter τ_bin > τ_bowl. Optional: a staging spot on the table for borderline
  objects, which a person can undo.
- Everything else, `unknown` and personal-item labels included, is `LEAVE`. A personal-item label is now just one more
  reason to leave, not the safety mechanism.
- Config: `naming.tau_bowl`, `naming.tau_bin`, `naming.margin`, `naming.unknown_policy: leave` (until Phase 2).

**B. CLIP/SigLIP crop classifier instead of OWLv2 for naming** (`smartarm/perception/naming.py`, new backend)
- New `ClipBackend.score_crops(crops, queries)` behind the existing `CropBackend` interface (open_clip or transformers;
  CPU is fine at about 50–100 ms per crop).
- Shorter, coarser label list (categories + the known objects + a generic "an object" label), so near-duplicates like
  the three block colours stop splitting the share.
- Compare CLIP, SigLIP and OWLv2 on the same dev crops (seeds 200–229, all tiers) in one table: tidy-list accuracy,
  personal items labelled tidy, block-family confusions.

**C. Geometry gate** (`smartarm/perception/naming.py`)
- A label is only accepted if the candidate's measured size, height and flatness (from the depth cluster) are plausible
  for it: a block is a ~3 cm cube, fruit is round and 4–8 cm, a card is flat. Otherwise re-rank among the labels that
  fit, or `LEAVE`. This is what catches confident wrong labels (wallet → purple_block, cloth → blue_block at 0.77–0.91),
  which an allowlist alone cannot.
- Ranges come from the config's object and category definitions, not from the test objects, and get loosened on real
  hardware.

**D. Few-shot adapter on frozen CLIP (optional, mechanism test only)**
- Prototypes (mean embedding of ~5 crops per class) or a linear probe on CLIP embeddings; trains in seconds on CPU.
- In sim this tests the *mechanism*: fit on some variants (colours, textures, shapes) and evaluate on variants it never
  saw. Training on the sim's procedural items would only teach it those meshes, so the sim accuracy number is not a
  claim about real wallets.
- On real hardware this becomes the user-taught feature: ~5 photos of the user's own keys, wallet and glasses.

**Dropped:** more personal-item meshes and thresholds on the personal-item share. Only real camera images will say
whether real keys are recognised.

**Evaluation**
- Split personal items and distractors into a tuning set and a held-out set before choosing τ_bowl, τ_bin, m or the
  geometry ranges. Held-out includes new shapes and colours (a wallet coloured like a block, a glasses case the colour
  of the cloth). Freeze the values, then run the held-out set once.
- Primary metric: personal items picked, as k/n with a 95% upper bound (0 of n means below about 3/n; claiming below 3%
  needs about 100 held-out instances). Bin errors reported apart from bowl errors.
- Secondary: tidy rate on tidy-able objects, LEAVE rate on tidy-able objects (the price of caution), and a confusion
  table of true class × BOWL / BIN / LEAVE.
- Plot personal-pick rate against tidy rate over the threshold sweep; choose the operating point by a rule stated in
  advance (most tidying with 0 personal picks on the tuning set), then report held-out.
- Expect the tidy rate to drop below 88/90: present it as the cost of safety with a weak recogniser, which Phase 2's ASK
  path recovers.

**Done when:** no object outside the confident allowlist goes to the bin; personal items picked = 0 on the held-out set
(reported with its upper bound); the tidy-rate cost and LEAVE rate are reported; tests cover BOWL, BIN and LEAVE, the
geometry gate and the CLIP backend.

**Later**
- Phase 2: `ASK` state with a spoken question; a DeepSeek-vision yes/no check ("would a person want this kept?") called
  only for objects headed for the bin or left, never as permission to bin.
- Real hardware: user-taught prototypes of the actual personal items; calibrated (conformal) thresholds fitted on Orbbec
  images; optional "keep zone" on the table that is never picked from.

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

**Dec 18, step 1 redesigned.** The recognise-then-leave policy failed on the real run (personal-item shares 0.06–0.18;
every threshold traded safety for tidying). Step 1 above now uses an allowlist with LEAVE as the default, a CLIP/SigLIP
crop classifier, a geometry gate, and held-out evaluation. The meshes and `personal_items` config from Dec 17 stay
(they still count as one reason to leave).

## 1.7.7 redesign, step A (Dec 18)
Offline replay of the first real run (120 objects, dev seeds 200-229): no score threshold separates personal items from touchables
(share >= 0.5: 0 personal tidied but 60/90 touchables tidied instead of 88; the two dangerous cases sit at 0.35 and 0.50, while real markers score 0.47-0.92).
Built: tidy rule in `smartarm/perception/naming.py` (`tau_bowl`, `tau_bin`, `margin`, geometry gate from `size_priors_from_config`; a label with no known members fails closed;
reasons logged in `Candidate.why`: below_tau | margin | geometry | no_prior), starting values in `configs/default.yaml` (0.35 / 0.45 / 0.10), `pick_layout(mode="personal")`
(2 personal items per layout), `scripts/dump_crops.py`. Known gap seen in the first dump: glasses seen from above are 118 x 10 mm, which fits the marker prior,
so the geometry gate alone will not stop glasses -> marker; that case has to be caught by a better classifier (CLIP/SigLIP) or the height prior. Fragments of thin
items appear as `extra` candidates (seen in the first run at seeds 215 and 227).
Next: backend comparison script (OWLv2 vs CLIP vs SigLIP on the dumped crops), then tune tau/margin/gate on dev seeds only.
