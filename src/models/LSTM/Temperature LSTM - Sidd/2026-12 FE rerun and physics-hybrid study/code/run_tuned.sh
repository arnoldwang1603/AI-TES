#!/bin/bash
# tuned settings (best of the validation sweep: hidden 128, lr 0.003, 8640 steps): LSTM-only at every N, 3-cell hybrid at N=30 and 245; 5 seeds
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 USE_AVG=nodes USE_CACHE=use_cache_full HID=128 LR=0.003 STEPS=8640 TAG=_tuned USE_OUT=use_runs_tuned USE_SAVEPRED=1
mkdir -p logs_paper use_runs_tuned
{
for s in 1 2 3 4 5; do for n in 15 30 60 120 245; do echo "python3 usecase.py run temp none $n $s > logs_paper/tuned_none_${n}_$s.log 2>&1"; done
  for n in 30 245; do echo "python3 usecase.py run temp rough $n $s > logs_paper/tuned_rough_${n}_$s.log 2>&1"; done; done
} | nice xargs -P 35 -I{} bash -c '{}'
touch use_runs_tuned/DONE
