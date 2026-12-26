#!/bin/bash
# Row 3.2b top-up: more demos for the objects that have few (marble, coin, ...), recorded in one go and merged with ur5e_pick_v1 / ur5e_place_v1 into v2,
# so that SmolVLA is trained once on everything.   bash scripts/record_weak_ur5e.sh      (project folder, normal environment, WSL)
#   QUICK=1 bash scripts/record_weak_ur5e.sh      one episode per object and skill, into datasets/ur5e_*_xsmoke_*, to check that it runs
# Resumable (run it again after a stop). Quotas are EXTRA saved episodes per object (total over all workers); edit or override:
#   PICK="marble:30 coin:20 card:10 sticky_pad:10 cherry:8"   PLACE="marble:15 coin:10 candle:10 card:8 sticky_pad:8"   WORKERS=4
# Seeds: only train seeds 2000-2799. Seeds that are already in v1 (the same seed and container preset) are skipped (--avoid), so the merge cannot meet a duplicate.
# A quota is split between the default and the wide containers. A pick that fails is not saved and the next seed is tried; the loop stops at the quota or at the end of the
# seed range, so an object the scripted expert rarely picks (marble) may end below its quota: the log says how many were saved.
# Time (a guess from the first recording, ~85 s per pick and ~100 s per place attempt with 4 workers): about 2.5 h.
# At the end: datasets/ur5e_pick_v2 and datasets/ur5e_place_v2 = v1 + the new episodes (validation stays the same: it is seeds 2800+). Then convert in lr_venv:
#   python -m scripts.to_lerobot_v3 --src datasets/ur5e_pick_v2 --out datasets/ur5e_pick_v2_v3     (same for place)
cd "$(dirname "$0")/.." || exit 1
W=${WORKERS:-$(n=$(nproc); [ "$n" -gt 4 ] && echo 4 || echo "$n")}
PICK=${PICK:-"marble:30 coin:20 card:10 sticky_pad:10 cherry:8"}
PLACE=${PLACE:-"marble:15 coin:10 candle:10 card:8 sticky_pad:8"}
P=ur5e; [ -n "$QUICK" ] && P=ur5e_xsmoke
[ -n "$QUICK" ] && { PICK="card:1"; PLACE="card:1"; }
echo "workers: $W  pick: $PICK  place: $PLACE"
for k in $(seq 0 $((W-1))); do
  (
    run() { xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.record_skills --arm ur5e --objects mixed --prompts step \
            --stride "$W" --first-seed $((2000+k)) --episodes $((800 / W)) "$@"; }
    each() {      # each <skill> "<obj:quota> ..."
      for oq in $2; do
        o=${oq%%:*}; q=${oq##*:}
        qw=$(( (q + W - 1) / W ))                                   # per worker
        [ -n "$QUICK" ] && qw=1
        d=$(( (qw + 1) / 2 )); wd=$(( qw - d )); [ "$wd" -lt 1 ] && [ -z "$QUICK" ] && wd=0
        run --skill $1 --targets $o --quota $d --containers default --out datasets/${P}_${1}_x_p$k --avoid datasets/ur5e_${1}_v1
        [ "$wd" -gt 0 ] && run --skill $1 --targets $o --quota $wd --containers wide --out datasets/${P}_${1}_x_p$k --avoid datasets/ur5e_${1}_v1
      done
    }
    each pick "$PICK"
    each place "$PLACE"
  ) >> logs_${P}_x_p$k.log 2>&1 &
done
wait
for s in pick place; do
  if [ -n "$QUICK" ]; then echo "quick run: no merge"; break; fi
  if [ -e datasets/ur5e_${s}_v2 ]; then echo "datasets/ur5e_${s}_v2 exists: not merged"; continue; fi
  python3 -m scripts.merge_datasets --out datasets/ur5e_${s}_v2 datasets/ur5e_${s}_v1 datasets/ur5e_${s}_x_p* || echo "merge of $s failed"
done
echo "done"; grep -h "episodes saved" logs_${P}_x_p*.log | tail -n 40
