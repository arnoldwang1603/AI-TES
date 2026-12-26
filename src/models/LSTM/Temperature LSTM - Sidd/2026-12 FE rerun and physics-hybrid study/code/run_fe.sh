#!/bin/bash
# usage: run_fe.sh name [name ...]   (run inside ~/sidd_aites/fe; one solve at a time -> one license seat)
export ANSYSLMD_LICENSE_FILE=1055@license-ansys.eng.uci.edu AWP_ROOT252=/home/cymaker/aaron/ansys_inc/v252
unset LD_LIBRARY_PATH AWP_ROOT AWP_ROOT242
cd ~/sidd_aites/fe
for n in "$@"; do
  cd "$n"; s=$(date +%s)
  timeout 900 $AWP_ROOT252/ansys/bin/ansys252 -b -np 2 -j case -dir "$PWD" -i run.inp -o run.out < /dev/null > console.log 2>&1
  rc=$?
  echo "$n exit $rc $(( $(date +%s)-s )) s snaps=$(wc -l < snaps.csv 2>/dev/null)"
  # drop our own bulky solver scratch files; keep deck, log and CSV outputs
  [ $rc = 0 ] && [ -s snaps.csv ] && rm -f case*.rth case*.DSP case*.gst case*.esav case*.full case*.db case*.emat case*.mntr case*.ldhi case*.r0??
  cd ..
done
