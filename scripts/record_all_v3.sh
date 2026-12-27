#!/bin/bash
# Row 3.2c: the v3 UR5e demo set in one overnight run (~11-12 h on 4 cores). Resumable: if it stops, run the same command again and it continues.
#   bash scripts/record_all_v3.sh                   # from the project folder, normal environment (not lr_venv), WSL
#   SMOKE=1 bash scripts/record_all_v3.sh           # one episode per step per process into datasets/ur5e3_smoke_*, ~10 min: run this first
#   WORKERS=3 bash scripts/record_all_v3.sh         # default: min(CPU cores, 4)
#
# What changed from v1/v2 (record_all_ur5e.sh):
#   - every episode uses the current wrist camera (9 cm, from configs/arms/ur5e.yaml), so pick and place data finally match
#   - --mark on BOTH skills: third camera observation.images.target = one tinted overhead still per episode
#       pick  "pick up the marked object"      (the target object tinted)
#       place "put it in the marked container" (the destination container tinted: where the object must end up)
#     the plain step text ("pick up the marble", "put it in the bowl") is kept in each episode's `step` field
#   - --crop: overhead (and the target still) cropped to the work area, 448x336, about 2x the pixels per metre of the old 320x240
#   - unused objects are parked under the table (they used to show in the overhead's top-left corner)
#   - the thin-object top-ups are part of the run: pick +84 (marble 32, coin 20, card 12, sticky_pad 12, cherry 8),
#     place +56 (marble 16, coin 12, candle 12, card 8, sticky_pad 8), on default-container seeds 2300-2399 that the main run does not use
#     (then wide-container seeds 2300-2399 if marble & co. missed too often to fill the quota)
#   - recovery demos: workers 1 and 3 (odd processes = every other seed, so half of each object, preset and the validation split) record
#     with --nudge 0.12 on picks and 0.06 on places (the arm is pushed off its path, the action stays the clean target); workers 0 and 2 stay clean. Top-ups are clean.
#     Each episode's `nudge` field says which, so clean-only vs mixed training is a filter away.
#   - every pick starts from its own pose: home + up to 0.15 rad per joint (--start-jitter, fixed by the seed, stored as `start_offset`)
# Order: all picks first (merged and converted to v3 in the background while places record), then places. If the night runs short,
# the pick set is complete and usable on its own; stop with Ctrl-C and re-run later to finish the places.
# Output: datasets/ur5e_pick_v3, datasets/ur5e_place_v3 (v2.1) and datasets/ur5e_pick_v3_lr, datasets/ur5e_place_v3_lr (LeRobot v3.0, for training).
# Logs: logs_ur5e3_p<k>.log per worker, logs_ur5e3_convert_<skill>.log; a summary at the end.
cd "$(dirname "$0")/.." || exit 1
W=${WORKERS:-$(n=$(nproc); [ "$n" -gt 4 ] && echo 4 || echo "$n")}
P=ur5e3
[ -n "$SMOKE" ] && P=ur5e3_smoke
LR=${LR_PY:-$HOME/lr_venv/bin/python}
n() { echo $(( ($1 + W - 1) / W )); }  # seeds per process for a range of $1 seeds
q() { echo $(( $1 / W )); }            # top-up quota per process
[ -n "$SMOKE" ] && { n() { echo 1; }; q() { echo 1; }; }
[ -x "$LR" ] || echo "warning: $LR not found: recording works, conversion will be skipped (set LR_PY=/path/to/lr_venv/bin/python)"
echo "workers: $W  prefix: $P  start: $(date)"

NUDGE_STD=${NUDGE_STD:-0.12}        # picks: nudges stop once the gripper closes, so they cover the approach only
PLACE_NUDGE=${PLACE_NUDGE:-0.06}    # places: the gripper is closed throughout, so nudges never switch off; at 0.12 the arm was off its path 70% of the time
JITTER=${JITTER:-0.15}
nudge_of() { [ $(( $1 % 2 )) -eq 1 ] && echo "--nudge ${2:-$NUDGE_STD}"; }   # odd workers record recovery demos; nudge_of <worker> [std]

saved() {  # saved <folder>: episodes already in a recorder folder
  python3 -c "import sys,pathlib;f=pathlib.Path(sys.argv[1],'meta','episodes.jsonl');print(len(f.read_text().splitlines()) if f.exists() else 0)" "$1"; }
topup() {  # topup <skill> <folder> <quota> <targets> [extra args]: default-container seeds 2300-2399 first, then wide seeds 2300-2399
           # (both unused by the main run) if thin objects missed too often; the quota counts per container preset, so pass 2 gets what is left
  local s=$1 out=$2 quota=$3 tg=$4; shift 4
  run --skill $s --out $out --first-seed $((2300+k)) --episodes $(n 100) --containers default --quota $quota --targets $tg "$@"
  local left=$(( quota - $(saved $out) ))
  [ $left -gt 0 ] && run --skill $s --out $out --first-seed $((2300+k)) --episodes $(n 100) --containers wide --quota $left --targets $tg "$@"
  return 0
}

run() { xvfb-run -a -s "-screen 0 1280x960x24" env MUJOCO_GL=glfw python3 -m scripts.record_skills \
          --arm ur5e --objects mixed --prompts step --mark --crop --stride "$W" "$@"; }

merge() {  # merge <skill>: main + top-up folders into datasets/ur5e_<skill>_v3 (or the smoke name)
  local s=$1 out=datasets/${P}_${1}_v3
  [ -n "$SMOKE" ] || out=datasets/ur5e_${1}_v3
  if [ -e "$out" ]; then echo "$out exists: not merged"; return 0; fi
  local dirs=()                       # only folders that saved at least one episode (a run that saved none writes no info.json)
  for d in datasets/${P}_${s}_p* datasets/${P}_${s}x_p*; do [ -f "$d/meta/info.json" ] && dirs+=("$d"); done
  [ ${#dirs[@]} -gt 0 ] || { echo "nothing to merge for $s"; return 1; }
  python3 -m scripts.merge_datasets --out "$out" "${dirs[@]}" || { echo "merge of $s failed"; return 1; }
}
convert() {  # convert <skill>: v2.1 -> LeRobot v3.0 + check, in lr_venv
  local s=$1 src=datasets/ur5e_${1}_v3
  [ -n "$SMOKE" ] && src=datasets/${P}_${1}_v3
  [ -x "$LR" ] || return 0
  [ -e "${src}_lr" ] && { echo "${src}_lr exists: not converted"; return 0; }
  { nice -n 10 "$LR" scripts/to_lerobot_v3.py --src "$src" --out "${src}_lr" && "$LR" scripts/lerobot_check.py --root "${src}_lr" --smolvla; } \
    > logs_${P}_convert_$s.log 2>&1 && echo "$s converted: ${src}_lr" || echo "$s conversion failed: see logs_${P}_convert_$s.log"
}

# ---- picks: 764 seeds (default 2000-2299, wide 2400-2799, validation 2800-2831 / 2840-2871) + 84 top-ups
for k in $(seq 0 $((W-1))); do
  (
    run --skill pick --out datasets/${P}_pick_p$k  --start-jitter $JITTER $(nudge_of $k) --first-seed $((2000+k)) --episodes $(n 300) --containers default
    run --skill pick --out datasets/${P}_pick_p$k  --start-jitter $JITTER $(nudge_of $k) --first-seed $((2400+k)) --episodes $(n 400) --containers wide     # 2700-2799 too: some wide layouts do not fit
    run --skill pick --out datasets/${P}_pick_p$k  --start-jitter $JITTER $(nudge_of $k) --first-seed $((2800+k)) --episodes $(n 32)  --containers default
    run --skill pick --out datasets/${P}_pick_p$k  --start-jitter $JITTER $(nudge_of $k) --first-seed $((2840+k)) --episodes $(n 32)  --containers wide
    # top-ups, in their own folders (the quota counts what the folder already holds); 21 per process = marble 8, coin 5, card 3, sticky_pad 3, cherry 2
    topup pick datasets/${P}_pickx_p$k $(q 84) \
        marble,coin,card,marble,sticky_pad,coin,marble,cherry,card,marble,coin,sticky_pad,marble,card,coin,marble,sticky_pad,cherry,marble,coin,marble \
        --start-jitter $JITTER
  ) >> logs_${P}_p$k.log 2>&1 &
done
wait
echo "picks done: $(date)"
merge pick && convert pick &          # in the background while the places record
CONV=$!

# ---- places: 520 seeds (default 2000-2239, wide 2400-2639, validation 2800-2819 / 2840-2859) + 56 top-ups
for k in $(seq 0 $((W-1))); do
  (
    run --skill place --out datasets/${P}_place_p$k  $(nudge_of $k $PLACE_NUDGE) --first-seed $((2000+k)) --episodes $(n 240) --containers default
    run --skill place --out datasets/${P}_place_p$k  $(nudge_of $k $PLACE_NUDGE) --first-seed $((2400+k)) --episodes $(n 240) --containers wide
    run --skill place --out datasets/${P}_place_p$k  $(nudge_of $k $PLACE_NUDGE) --first-seed $((2800+k)) --episodes $(n 20)  --containers default
    run --skill place --out datasets/${P}_place_p$k  $(nudge_of $k $PLACE_NUDGE) --first-seed $((2840+k)) --episodes $(n 20)  --containers wide
    # 14 per process = marble 4, coin 3, candle 3, card 2, sticky_pad 2
    topup place datasets/${P}_placex_p$k $(q 56) marble,coin,candle,card,marble,sticky_pad,coin,candle,marble,card,coin,candle,marble,sticky_pad
  ) >> logs_${P}_p$k.log 2>&1 &
done
wait
echo "places done: $(date)"
wait $CONV 2>/dev/null   # (already reaped if the plain wait above outlasted it)
merge place && convert place

# ---- summary
echo "==== summary $(date)"
python3 - "$P" "$SMOKE" <<'EOF'
import json, sys, collections
from pathlib import Path
p, smoke = sys.argv[1], sys.argv[2]
for s in ("pick", "place"):
    root = Path(f"datasets/{p}_{s}_v3" if smoke else f"datasets/ur5e_{s}_v3")
    f = root / "meta" / "episodes.jsonl"
    if not f.exists():
        print(s, ": no merged dataset"); continue
    eps = [json.loads(l) for l in f.read_text().splitlines()]
    info = json.loads((root / "meta" / "info.json").read_text())
    split = collections.Counter(e.get("split") for e in eps)
    tgt = collections.Counter(e.get("target") for e in eps if e.get("split") == "train")
    print(f"{s}: {len(eps)} episodes ({dict(split)}), {info['total_frames']} frames, tasks {sorted({t for e in eps for t in e['tasks']})}")
    print("  cameras", {k: v["shape"] for k, v in info["features"].items() if v["dtype"] == "video"})
    print(f"  nudged {sum(1 for e in eps if (e.get('nudge') or 0) > 0)} / clean {sum(1 for e in eps if not (e.get('nudge') or 0))}")
    print("  train per target", dict(sorted(tgt.items(), key=lambda t: t[1])))
    print("  lerobot v3:", "yes" if Path(str(root) + "_lr").exists() else "no")
EOF
tail -n 2 logs_${P}_p*.log
