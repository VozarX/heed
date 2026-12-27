#!/bin/bash
# Row 3.3: train SmolVLA on the v3 pick set on a rented GPU. Resumable: run the same command again after a disconnect.
#   cd /workspace && unzip -o heed_pick_v3.zip && bash scripts/run_train_pick_v3.sh
# Checkpoints at 5000, 10000, 15000 and final in $OUT (look at ckpt_5000 in the sim before letting it run on). Needs ~12 GB free.
cd "$(dirname "$0")/.." || exit 1
OUT=${OUT:-$PWD/runs/pick_v3}
python -c "import lerobot" 2>/dev/null || pip install -q "lerobot[smolvla]==0.4.4" av
mkdir -p "$OUT"
python scripts/train_smolvla.py --root data/ur5e_pick_v3_trim_lr --out "$OUT" --steps 20000 --batch 64 --state-noise 0.05 \
    --val-every 1000 --export-every 5000 "$@" 2>&1 | tee -a "$OUT/train.log"
