#!/bin/bash
# paper-grade batch on the corrected (thopt,full) data: 5 seeds, per-case predictions saved, tuning sweep for the no-physics baseline, normalization comparison
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 USE_AVG=nodes USE_CACHE=use_cache_full
mkdir -p logs_paper use_runs_paper use_runs_tune norm_runs_full
{
for hid in 64 128 256; do for lr in 0.003 0.001; do for st in 2880 8640; do
  echo "USE_OUT=use_runs_tune HID=$hid LR=$lr STEPS=$st TAG=_h${hid}_lr${lr}_st${st} python3 usecase.py run temp none 245 1 > logs_paper/tune_h${hid}_lr${lr}_st${st}.log 2>&1"
done; done; done
for s in 1 2 3 4 5; do
  for p in none lumped rough nosteel full; do echo "USE_OUT=use_runs_paper USE_SAVEPRED=1 python3 usecase.py run temp $p 0 $s > logs_paper/temp_${p}_0_$s.log 2>&1"; done
  for n in 15 30 60 120; do for p in none rough full; do echo "USE_OUT=use_runs_paper USE_SAVEPRED=1 python3 usecase.py run temp $p $n $s > logs_paper/temp_${p}_${n}_$s.log 2>&1"; done; done
  for p in none rough full; do echo "USE_OUT=use_runs_paper USE_SAVEPRED=1 python3 usecase.py run extrap $p 0 $s > logs_paper/extrap_${p}_0_$s.log 2>&1"; done
done
for s in 1 2 3 4 5; do for v in abs diff_in ratio_in ratio_K diff_T0 swing_T0 swing_in diff_in_cel steel; do
  echo "NORM_CACHE=use_cache_full NORM_OUT=norm_runs_full TEST=1 EP=180 python3 norm_exp.py $v $s > logs_paper/norm_${v}_$s.log 2>&1"; done; done
} | nice xargs -P 44 -I{} bash -c '{}'
touch use_runs_paper/DONE
