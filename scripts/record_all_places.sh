#!/bin/bash
# 3.2 stage 3b: the place set (about 300 train + 24 validation), 4 processes in parallel, resumable. Same seeds as the picks: other scenes are not needed.
#   bash scripts/record_all_places.sh
# Process k writes datasets/place_p<k>; logs_place_p<k>.log
cd "$(dirname "$0")/.." || exit 1
for k in 0 1 2 3; do
  (
    run() { xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.record_skills --skill place --out datasets/place_p$k --stride 4 "$@"; }
    run --first-seed $((2000+k)) --episodes 38 --containers default
    run --first-seed $((2400+k)) --episodes 38 --containers wide
    run --first-seed $((2700+k)) --episodes 10 --containers wide
    run --first-seed $((2800+k)) --episodes 3  --containers default
    run --first-seed $((2820+k)) --episodes 3  --containers wide
  ) >> logs_place_p$k.log 2>&1 &
done
wait
echo "done"; tail -n 2 logs_place_p*.log
