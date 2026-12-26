#!/bin/bash
# Regenerate all cases one at a time (one license seat). Resumable. To stop after the current case: touch ~/sidd_aites/fe_full/STOP
export ANSYSLMD_LICENSE_FILE=1055@license-ansys.eng.uci.edu AWP_ROOT252=/home/cymaker/aaron/ansys_inc/v252
unset LD_LIBRARY_PATH AWP_ROOT AWP_ROOT242
cd ~/sidd_aites/fe_full || exit 1
mkdir -p results failed
fails=0
for dir in jobs/*/; do
  n=$(basename "$dir")
  [ -f results/$n.csv ] && continue
  [ -f STOP ] && { echo "stopped on request"; break; }
  cd "$dir"; s=$(date +%s)
  timeout 900 $AWP_ROOT252/ansys/bin/ansys252 -b -np 2 -j case -dir "$PWD" -i run.inp -o run.out < /dev/null > console.log 2>&1
  rc=$?; cd ../..
  if [ $rc = 0 ] && [ "$(wc -l < "$dir/fe.csv" 2>/dev/null)" = 1440 ]; then
    cp "$dir/fe.csv" results/$n.csv; fails=0
    find "$dir" -mindepth 1 ! -name run.inp -delete        # our own solver scratch
    echo "$(date '+%F %T') $n ok $(( $(date +%s)-s )) s"
  else
    fails=$((fails+1)); cp "$dir/run.out" failed/$n.out 2>/dev/null
    find "$dir" -mindepth 1 ! -name run.inp -delete
    echo "$(date '+%F %T') $n FAILED rc=$rc"
    [ $fails -ge 5 ] && { echo "5 failures in a row, giving up"; break; }
    sleep 300                                              # e.g. no free license seat
  fi
done
echo "finished: $(ls results/*.csv 2>/dev/null | wc -l) results"
