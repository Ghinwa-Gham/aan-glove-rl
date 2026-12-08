#!/usr/bin/env bash
# Therapy-run evaluation (30 sessions, eval seeds 100-104) of every constrained-SAC agent and the AAN baseline
# on the 4 training types and the 2 held-out types. Writes results/eval/lagr/<exp>_<seed>_<type>.csv
#   bash scripts/eval_lagrangian.sh
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
MAX_PAR=${MAX_PAR:-2}
TYPES="fast slow plateau fatigue spastic reflex"
mkdir -p results/eval/lagr
{
  for t in $TYPES; do echo "aan $t results/eval/lagr/aan_base_$t.csv"; done
  for ckpt in results/lagr*/seed*/final.zip; do
    exp=$(basename "$(dirname "$(dirname "$ckpt")")"); seed=$(basename "$(dirname "$ckpt")")
    for t in $TYPES; do echo "$ckpt $t results/eval/lagr/${exp}_${seed}_${t}.csv"; done
  done
} | while read -r pol t out; do [ -f "$out" ] || echo "$pol $t $out"; done \
  | xargs -P "$MAX_PAR" -L 1 sh -c 'OMP_NUM_THREADS=1 '"$PY"' scripts/evaluate.py --policy "$0" --type "$1" --sessions 30 --seeds 100-104 --out "$2" > /dev/null 2>&1 || echo "FAILED $0 $1"'
echo "eval done: $(ls results/eval/lagr/*.csv | wc -l | tr -d ' ') CSV files"
