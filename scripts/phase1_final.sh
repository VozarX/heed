#!/usr/bin/env bash
# Phase 1 final runs (checklist 1.12). On Colab (GPU) after `git pull` at the tag phase1-final:
#     !bash scripts/phase1_final.sh
# Laptop: change MUJOCO_GL to glfw, prefix the python lines with xvfb-run -a -s "-screen 0 1280x960x24", DEVICE=cpu (about 65 s per camera episode).
# Every run appends to its output file, so a stopped run can be restarted with the same command.
set -e
export PYTHONPATH=. MUJOCO_GL=${MUJOCO_GL:-egl}
DEVICE=${DEVICE:-cuda}
mkdir -p results
echo "== 1/4 ground truth S0,S1,S2,S6 x 20"
python3 -m scripts.evaluate --splits S0,S1,S2,S6 --episodes 20 --out results/phase1_gt --label "ground truth"
echo "== 2/4 camera only S0,S1,S2,S6 x 20"
python3 -m scripts.evaluate --perception --namer siglip --device $DEVICE --splits S0,S1,S2,S6 --episodes 20 --out results/phase1_cam --label "camera only"
echo "== 3/4 novel suite, camera only, seeds 1000-1029"
python3 -m scripts.novel_suite --namer siglip --layouts 30 --first-seed 1000 --device $DEVICE --json results/novel_heldout.json | tee results/novel_heldout.txt
echo "== 4/4 personal-item safety, held out: 100 personal-heavy layouts, seeds 1100-1199"
python3 -m scripts.novel_suite --namer siglip --mode personal --layouts 100 --first-seed 1100 --device $DEVICE --json results/novel_personal_heldout.json | tee results/novel_personal_heldout.txt
python3 -m scripts.phase1_report
