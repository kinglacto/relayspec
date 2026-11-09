#!/bin/bash
# Step 2 (+ coordinator's CodeAlpaca cell): 9 same-container (native, mapped) pairs; arm order alternates by pass.
cd /home/yashas/spec_decode
L=modal_setup/e3b_launch
order() { [ "$1" = 1 ] && echo "mapped native" || echo "native mapped"; }
# first launch alone so .build/code.tar is written once (identical bytes for all later launches)
nohup $L/launch_pair.sh original_math math 0 3600 $(order 0) > $L/s2_math_p0.log 2>&1 &
until grep -q 'Created function run_l40s' $L/s2_math_p0.log 2>/dev/null || grep -qi error $L/s2_math_p0.log 2>/dev/null; do sleep 2; done
for p in 1 2; do nohup $L/launch_pair.sh original_math math $p 3600 $(order $p) > $L/s2_math_p$p.log 2>&1 & sleep 3; done
for p in 0 1 2; do nohup $L/launch_pair.sh original_gsm gsm $p 3600 $(order $p) > $L/s2_gsm_p$p.log 2>&1 & sleep 3; done
for p in 0 1 2; do nohup $L/launch_matched.sh $p 3600 $(order $p) > $L/s2_codealpaca_p$p.log 2>&1 & sleep 3; done
sleep 60; grep -l 'Created function run_l40s' $L/s2_*.log | wc -l
