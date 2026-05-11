#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/data/jy/GLIP"
cd "$ROOT"

declare -a SHIFTS=(
  "monu2consep:0:ourseval"
  "consep2monu:1:ours2eval"
  "consep2liz:2:ours3eval"
  "monu2liz:3:ours4eval"
  "pannuke2monu:4:ours5eval"
  "consep2pan:5:ours6eval"
  "monu2ccrcc:6:ours7eval"
  "consep2ccrcc:7:ours8eval"
)

for item in "${SHIFTS[@]}"; do
  IFS=":" read -r SHIFT GPU SCREEN_NAME <<< "$item"
  screen -S "$SCREEN_NAME" -X stuff $'\003'
  sleep 1
  screen -S "$SCREEN_NAME" -X stuff $'cd /home/data/jy/GLIP\r'
  sleep 1
  screen -S "$SCREEN_NAME" -X stuff $'bash /home/data/jy/GLIP/domain_shifts/run_ours_shift.sh '"$SHIFT"' '"$GPU"$'\r'
  echo "[LAUNCHED] screen=$SCREEN_NAME shift=$SHIFT gpu=$GPU"
done
