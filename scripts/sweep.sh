#!/usr/bin/env bash
# Run a SAC sweep with at most 4 parallel runs (2 threads each), CPU only.
#   bash scripts/sweep.sh lambda              # SAC-A: lambda in {0, 0.02, 0.05, 0.1, 0.2} x seeds 0-4 (25 runs)
#   bash scripts/sweep.sh beta <lambda_star>  # SAC-B: beta in {5, 20, 50} x seeds 0-4 at lambda* (15 runs)
# Logs: results/logs/<exp>_s<seed>.log. Check progress with: pgrep -f agents/train_sac.py | wc -l
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MAX_PAR=${MAX_PAR:-4}
mkdir -p results/logs

launch() {   # args: log name, then train_sac.py arguments
  local log=$1; shift
  # macOS pgrep has no -c, so count matching PIDs with wc
  while [ "$(pgrep -f 'agents/train_sac.py' | wc -l | tr -d ' ')" -ge "$MAX_PAR" ]; do sleep 30; done
  OMP_NUM_THREADS=2 nohup $PY agents/train_sac.py "$@" > "results/logs/$log.log" 2>&1 &
  echo "started $log"
  sleep 2
}

case "${1:-}" in
  lambda)
    for L in 0 0.02 0.05 0.1 0.2; do for S in 0 1 2 3 4; do
      launch "sacA_l${L}_s${S}" --reward A --lam "$L" --seed "$S"
    done; done ;;
  beta)
    LSTAR=${2:?give lambda*}
    for B in 5 20 50; do for S in 0 1 2 3 4; do
      launch "sacB_l${LSTAR}_b${B}_s${S}" --reward B --lam "$LSTAR" --beta "$B" --seed "$S"
    done; done ;;
  p2)   # Part 2: stiffness randomization at lambda 0.2 and 0.05
    for S in 0 1 2 3 4; do
      launch "p2_krand_l0.2_s${S}"  --reward A --lam 0.2  --k-range 0.25 1.0 --seed "$S"
      launch "p2_krand_l0.05_s${S}" --reward A --lam 0.05 --k-range 0.25 1.0 --seed "$S"
    done ;;
  p2fix)   # Part 2 reward fix: success bonus 10 (training only) at lambda 0.2, with and without stiffness randomization
    for S in 0 1 2 3 4; do
      launch "p2_rs10_krand_s${S}" --reward A --lam 0.2 --r-succ 10 --k-range 0.25 1.0 --seed "$S"
      launch "p2_rs10_s${S}"       --reward A --lam 0.2 --r-succ 10 --seed "$S"
    done ;;
  *) echo "usage: bash scripts/sweep.sh lambda | beta <lambda_star> | p2 | p2fix"; exit 1 ;;
esac
wait
echo "sweep done: $(ls results/*/seed*/final.zip 2>/dev/null | wc -l) final.zip files in results/"
