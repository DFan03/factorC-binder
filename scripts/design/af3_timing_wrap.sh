#!/bin/bash
# Pause our own Chai-1 loop, time AF3 on the 2 test designs, resume Chai-1.
R=<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun/refold
pkill -STOP -f "[c]hai_fold.py"
bash <DATA_ROOT>/protein-design/scripts/design/time_af3.sh $R/af3test_out > $R/af3time.txt 2>&1
pkill -CONT -f "[c]hai_fold.py"
