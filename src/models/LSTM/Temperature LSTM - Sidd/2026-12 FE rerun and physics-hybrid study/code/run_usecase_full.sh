#!/bin/bash
# the temperature-database use-case study against the thopt,full targets; 16 single-thread jobs at a time
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 USE_OUT=use_runs_full USE_CACHE=use_cache_full USE_AVG=nodes; mkdir -p logs_full use_runs_full
{
for s in 1 2 3; do
  for p in none lumped rough nosteel full; do echo "temp $p 0 $s"; done
  for n in 15 30 60 120; do for p in none rough full; do echo "temp $p $n $s"; done; done
  for p in none rough full; do echo "extrap $p 0 $s"; done
done
} | nice xargs -P 16 -L 1 bash -c 'python3 usecase.py run "$0" "$1" "$2" "$3" > logs_full/"$0"_"$1"_"$2"_"$3".log 2>&1'
python3 usecase.py summary > logs_full/summary.txt 2>&1; touch use_runs_full/DONE
