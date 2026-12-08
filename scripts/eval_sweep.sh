#!/usr/bin/env bash
# Evaluate every checkpoint of an experiment prefix on every patient type (therapy runs, 30 sessions, seeds 100-104).
#   bash scripts/eval_sweep.sh sacA      # all results/sacA_*/seed*/final.zip
#   bash scripts/eval_sweep.sh sacB
# Writes results/eval/sweep/<exp>_s<seed>_<type>.csv; runs up to MAX_PAR evaluations in parallel.
set -u
cd "$(dirname "$0")/.."
PREFIX=${1:?give an experiment prefix, e.g. sacA}
MAX_PAR=${MAX_PAR:-6}
TYPES=${TYPES:-"fast slow plateau fatigue spastic reflex"}
mkdir -p results/eval/sweep
for ckpt in results/${PREFIX}_*/seed*/final.zip; do
  exp=$(basename "$(dirname "$(dirname "$ckpt")")")
  seed=$(basename "$(dirname "$ckpt")")
  for t in $TYPES; do
    out="results/eval/sweep/${exp}_${seed}_${t}.csv"
    [ -f "$out" ] && continue
    echo "$ckpt $t $out"
  done
done | xargs -P "$MAX_PAR" -L 1 sh -c 'OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python scripts/evaluate.py --policy "$0" --type "$1" --sessions 30 --seeds 100-104 --out "$2" > /dev/null 2>&1 || echo "FAILED $0 $1"'
echo "eval done: $(ls results/eval/sweep/${PREFIX}_*.csv 2>/dev/null | wc -l | tr -d ' ') CSV files"
