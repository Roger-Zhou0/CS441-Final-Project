#!/bin/bash
# Full data collection (run from project root). Resumable: re-running skips finished workloads.
set -e
PY=.venv/bin/python
pmset -g batt > data/raw/power_state.txt; date >> data/raw/power_state.txt
for k in reduce transpose matmul softmax; do
  for s in train test_in test_stride test_ood; do
    [ -f data/workloads_${k}_${s}.csv ] || continue
    $PY scripts/run_bench.py $k $s --reps 7 --min-ms 1.5
  done
done
# independent second measurement of all test workloads (noise floor / oracle stability)
for k in reduce transpose matmul softmax; do
  for s in test_in test_stride test_ood; do
    [ -f data/workloads_${k}_${s}.csv ] || continue
    $PY scripts/run_bench.py $k $s --reps 7 --min-ms 1.5 --tag _rerun
  done
done
date >> data/raw/power_state.txt
echo ALL_DONE
