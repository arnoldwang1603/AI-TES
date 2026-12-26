#!/bin/bash
# Overnight normalization experiments.  usage:  bash run_norm_tonight.sh [parallel_jobs]     (default 8)
# 13 variants x 3 seeds x 180 epochs, about 11 minutes each on one CPU thread -> roughly 1.5 hours with 8 jobs.
# Results: norm_runs/*.json   Summary:  python summarize_norm.py
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 EP=${EP:-180}
JOBS=${1:-8}; SEEDS=${SEEDS:-"1 2 3"}
VARIANTS=${VARIANTS:-"abs diff_in ratio_in ratio_K diff_T0 swing_T0 swing_in phys_orig film_h5000 film_h8640 film_h12000 diff_in_cel film_h8640_cel"}
mkdir -p norm_runs logs_norm
for v in $VARIANTS; do for s in $SEEDS; do echo "$v $s"; done; done | \
  xargs -P "$JOBS" -L 1 bash -c 'python3 norm_exp.py "$0" "$1" > logs_norm/"$0"_s"$1".log 2>&1'
touch norm_runs/ALL_DONE
echo finished
