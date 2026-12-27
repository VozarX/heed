#!/bin/bash
# Row 3.3: cut the pauses out of the v3 pick set, convert it to LeRobot v3.0, check it and pack it with the training script.
#   bash scripts/trim_and_pack.sh        # from the project folder in WSL; LR_PY=... if lr_venv is elsewhere
cd "$(dirname "$0")/.." || exit 1
LR=${LR_PY:-$HOME/lr_venv/bin/python}
T=datasets/ur5e_pick_v3_trim
set -e
[ -e "$T" ] || "$LR" scripts/trim_idle.py --src datasets/ur5e_pick_v3 --out "$T"
[ -f "$T/meta/info.json" ] || { echo "$T is incomplete (an earlier run stopped): remove it and run again"; exit 1; }
[ -e "${T}_lr" ] || "$LR" scripts/to_lerobot_v3.py --src "$T" --out "${T}_lr"
"$LR" scripts/lerobot_check.py --root "${T}_lr" --smolvla
"$LR" - <<'EOF'
import os, zipfile
os.makedirs("output/train_v3", exist_ok=True)
with zipfile.ZipFile("output/train_v3/heed_pick_v3.zip", "w", zipfile.ZIP_STORED) as z:
    z.write("scripts/train_smolvla.py"); z.write("scripts/run_train_pick_v3.sh")
    for r, _, fs in os.walk("datasets/ur5e_pick_v3_trim_lr"):
        for f in fs:
            p = os.path.join(r, f); z.write(p, "data/" + os.path.relpath(p, "datasets"))
print("packed output/train_v3/heed_pick_v3.zip", round(os.path.getsize("output/train_v3/heed_pick_v3.zip") / 1e6), "MB")
EOF
