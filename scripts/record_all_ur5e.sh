#!/bin/bash
# Row 3.2b: the whole UR5e demo set in one go (run it overnight), resumable: if it stops, run the same command again and it continues.
#   bash scripts/record_all_ur5e.sh                  # from the project folder, normal environment (not lr_venv), WSL
#   WORKERS=6 bash scripts/record_all_ur5e.sh        # default: min(CPU cores, 4); one process per worker
#   SMOKE=1 bash scripts/record_all_ur5e.sh          # two episodes per process into datasets/ur5e_smoke_*, to check that it runs
#
# What it records (UR5e scene, ground-truth scripted skills, 30 fps, overhead + wrist cameras, 7-dim state and action):
#   objects  the six hero objects + the 17 shape-suite TRAIN objects (pencil, coin, card, marble, ... mug); the suite's held-out objects are never recorded
#   task     the Executive's step text: "pick up the pencil", "put it in the bin"; one episode per skill call
#   seeds    2000-2799 train, 2800-2899 validation (the demo range); default containers and wide containers
#   fields   outcome, failure code, duration, step, verdict, takeover, tier on every episode and segment (only successful episodes are saved)
# Expect roughly 600 pick + 350 place episodes. Time depends on the machine: in the cloud sandbox a pick took 45-80 s and a place ~100 s per process with 2-4 running,
# so budget 8-12 hours on 4 cores; if you stop it early (Ctrl-C), re-run to continue, or merge what exists (see below).
# Process k writes datasets/ur5e_pick_p<k> and datasets/ur5e_place_p<k>; logs_ur5e_p<k>.log. At the end the folders are merged into
# datasets/ur5e_pick_v1 and datasets/ur5e_place_v1 (a merge never overwrites: delete or rename the output folder first if you re-merge).
# Then, in lr_venv:  python -m scripts.to_lerobot_v3 --src datasets/ur5e_pick_v1 --out datasets/ur5e_pick_v1_v3   (same for place)
cd "$(dirname "$0")/.." || exit 1
W=${WORKERS:-$(n=$(nproc); [ "$n" -gt 4 ] && echo 4 || echo "$n")}
P=ur5e
[ -n "$SMOKE" ] && P=ur5e_smoke
n() { echo $(( $1 / W )); }            # episodes per process for a range of $1 seeds
[ -n "$SMOKE" ] && n() { echo 1; }
echo "workers: $W  prefix: $P"
for k in $(seq 0 $((W-1))); do
  (
    run() { xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.record_skills --arm ur5e --objects mixed --prompts step --stride "$W" "$@"; }
    # interleaved, so that stopping early still leaves both skills: default containers, wide containers, then validation (32+32 pick seeds, 20+20 place seeds)
    run --skill pick  --out datasets/${P}_pick_p$k  --first-seed $((2000+k)) --episodes $(n 300) --containers default
    run --skill place --out datasets/${P}_place_p$k --first-seed $((2000+k)) --episodes $(n 240) --containers default
    run --skill pick  --out datasets/${P}_pick_p$k  --first-seed $((2400+k)) --episodes $(n 300) --containers wide
    run --skill place --out datasets/${P}_place_p$k --first-seed $((2400+k)) --episodes $(n 240) --containers wide
    run --skill pick  --out datasets/${P}_pick_p$k  --first-seed $((2800+k)) --episodes $(n 32)  --containers default
    run --skill place --out datasets/${P}_place_p$k --first-seed $((2800+k)) --episodes $(n 20)  --containers default
    run --skill pick  --out datasets/${P}_pick_p$k  --first-seed $((2840+k)) --episodes $(n 32)  --containers wide
    run --skill place --out datasets/${P}_place_p$k --first-seed $((2840+k)) --episodes $(n 20)  --containers wide
    run --skill pick  --out datasets/${P}_pick_p$k  --first-seed $((2700+k)) --episodes $(n 100) --containers wide     # extra wide seeds: some layouts do not fit
  ) >> logs_${P}_p$k.log 2>&1 &
done
wait
for s in pick place; do
  if [ -e datasets/${P}_${s}_v1 ]; then echo "datasets/${P}_${s}_v1 exists: not merged"; continue; fi
  python3 -m scripts.merge_datasets --out datasets/${P}_${s}_v1 datasets/${P}_${s}_p* || echo "merge of $s failed"
done
echo "done"; tail -n 3 logs_${P}_p*.log
