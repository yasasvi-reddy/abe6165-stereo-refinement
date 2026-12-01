#!/bin/bash
# Sequential M5 runs on MPS, one log per run in logs/. Usage (keeps the Mac awake):
#   caffeinate -ims bash scripts/run_m5.sh lrcheck   # B seed 0 at lr 1e-3 and 3e-4
#   caffeinate -ims bash scripts/run_m5.sh main      # A/B/C x seeds 0,1,2 with the frozen lr
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
run() {  # args: log-name, then train.py args
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name" >> logs/m5_progress.log
  .venv/bin/python scripts/train.py "$@" > "logs/$name.log" 2>&1
  echo "$(date '+%H:%M:%S') done  $name: $(grep 'best epoch' logs/$name.log)" >> logs/m5_progress.log
}
if [ "$1" = "lrcheck" ]; then
  run B_seed0_lr1e-3 --variant B --seed 0 --lr 1e-3 --tag _lr1e-3
  run B_seed0_lr3e-4 --variant B --seed 0 --lr 3e-4 --tag _lr3e-4
elif [ "$1" = "main" ]; then
  for seed in 0 1 2; do          # seed-major order: balanced partial results if interrupted
    for v in A B C; do
      run "${v}_seed${seed}" --variant "$v" --seed "$seed"
    done
  done
fi
echo "$(date '+%H:%M:%S') phase $1 finished" >> logs/m5_progress.log
