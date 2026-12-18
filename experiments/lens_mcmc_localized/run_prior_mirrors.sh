#!/bin/bash
# usage: run2.sh <L|A|B|C> <cal|map>   -- same scenarios as before, with --layer0-prior tdr (Step 1 cache reused)
cd /home/claude/mfc2_EA-EM_TDR
case $1 in
 L) S=mfc2_real_synthetic_mirror_d0p225_wslens; J=/tmp/mc.json; R=/tmp/mc/runs;;
 A) S=mfc2_real_synthetic_mirror_rampA; J=/tmp/exp2/A.json; R=/tmp/exp2/A/runs;;
 B) S=mfc2_real_synthetic_mirror_rampB; J=/tmp/exp2/B.json; R=/tmp/exp2/B/runs;;
 C) S=mfc2_real_synthetic_mirror_lensC; J=/tmp/exp2/C.json; R=/tmp/exp2/C/runs;;
esac
case $2 in
 cal) timeout 200 ./run_one_scenario.sh -s $S -c $J --mode 2d --stage calibrate --layer0-prior tdr --ws-localized-bandwidth-sweep 10 20 30 50 80 120 > /tmp/exp2/$1_l0cal.log 2>&1; echo "cal exit $?"
      D=$(ls -dt $R/*calibrate | head -1); echo "calibrate dir: $D"; echo $D > /tmp/exp2/$1_l0caldir
      grep "LAYER0 PRIOR\|Recommended bandwidth\|c=  " /tmp/exp2/$1_l0cal.log | cut -c1-200;;
 map) D=$(cat /tmp/exp2/$1_l0caldir); timeout 200 ./run_one_scenario.sh -s $S -c $J --mode 2d --stage map --layer0-prior tdr --calibration $D > /tmp/exp2/$1_l0map.log 2>&1; echo "map exit $?"
      M=$(ls -dt $R/*map | head -1); echo "map dir: $M"; echo $M > /tmp/exp2/$1_l0mapdir; grep "LAYER0 PRIOR\|kernel-localized Waxman" /tmp/exp2/$1_l0map.log | cut -c1-200; ls $M/output_model | grep -c npy;;
esac
