#!/bin/bash
# 3.2 stage 3: the full pick set, 4 processes in parallel (one per CPU core), resumable (re-run the same command to continue).
#   bash scripts/record_all_picks.sh            # from the project folder, in the normal environment (not lr_venv)
# Process k writes datasets/pick_p<k>. Train: 75 default-container episodes (seeds 2000-2299) + 75 wide (2400-2699) per process = 600 in all.
# (+25 per process on seeds 2700-2799 for wide, to make up for layouts that do not fit.) Validation: 6 + 6 per process (seeds 2800-2899) = 48 in all. Logs: logs_pick_p<k>.log
cd "$(dirname "$0")/.." || exit 1
for k in 0 1 2 3; do
  (
    run() { xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.record_skills --skill pick --out datasets/pick_p$k --stride 4 "$@"; }
    run --first-seed $((2000+k)) --episodes 75 --containers default
    run --first-seed $((2400+k)) --episodes 75 --containers wide
    run --first-seed $((2700+k)) --episodes 25 --containers wide     # extra wide seeds: some 6-object wide layouts do not fit
    run --first-seed $((2800+k)) --episodes 6  --containers default
    run --first-seed $((2820+k)) --episodes 6  --containers wide
  ) >> logs_pick_p$k.log 2>&1 &
done
wait
echo "done"; tail -n 2 logs_pick_p*.log
