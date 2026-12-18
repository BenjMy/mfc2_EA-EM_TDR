#!/bin/bash
# usage: run.sh <mirror letter> <step>   steps: cal (two calibrate runs) | map1 | map2
cd /home/claude/mfc2_EA-EM_TDR
N=$1; J=/tmp/exp2/$N.json; case $N in A) S=mfc2_real_synthetic_mirror_rampA;; B) S=mfc2_real_synthetic_mirror_rampB;; C) S=mfc2_real_synthetic_mirror_lensC;; esac
R=/tmp/exp2/$N/runs
case $2 in
 cal)
  timeout 140 ./run_one_scenario.sh -s $S -c $J --mode 2d --stage calibrate --ws-localized-bandwidth-sweep 10 20 30 50 80 120 > /tmp/exp2/${N}_calsweep.log 2>&1; echo "sweep exit $?"
  timeout 140 ./run_one_scenario.sh -s $S -c $J --mode 2d --stage calibrate --ws-localized-bandwidth 25 > /tmp/exp2/${N}_cal25.log 2>&1; echo "c25 exit $?"
  grep "c=  \|Recommended bandwidth" /tmp/exp2/${N}_calsweep.log | cut -c1-110;;
 map1) C=$(ls -d $R/*calibrate | head -1); timeout 285 ./run_one_scenario.sh -s $S -c $J --mode 2d --stage map --calibration $C > /tmp/exp2/${N}_map1.log 2>&1; echo "map1 exit $?";;
 map2) C=$(ls -d $R/*calibrate | tail -1); timeout 150 ./run_one_scenario.sh -s $S -c $J --mode 2d --stage map --calibration $C > /tmp/exp2/${N}_map2.log 2>&1; echo "map2 exit $?";;
esac
ls -d $R/*map 2>/dev/null | sed 's#.*/##'
