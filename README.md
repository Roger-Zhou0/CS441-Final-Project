# CS 441 Final Project: GPU kernel auto-tuning

This project predicts GPU kernel runtime and recommends launch settings for a new input shape. The training and test measurements come from four Metal kernels on an Apple M4 Pro.

## Data

The [data directory](data/) contains the configuration lists, input shapes, and raw timings. The workload files identify the training and held-out splits. Each row of a raw timing CSV contains `wid,cid,rep,time_us,k,ok` (workload ID, configuration ID, repetition, time in microseconds, dispatches per sample, and verification status). The .done files identify completed workloads. Files ending in _rerun.csv contain independent repeat measurements of the test workloads.

## Run the tuner

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/autotune.py softmax 3000 77 --top 3
```

The tuner uses the trained models in [models](models/). To measure the recommendations on an Apple-silicon Mac, compile the benchmark harness and run the tuner with `--measure`.

```sh
clang -O2 -fobjc-arc harness/harness.m -framework Metal -framework Foundation -o harness/harness
.venv/bin/python scripts/autotune.py softmax 3000 77 --top 3 --measure
```

## Reproduce the results

Run these commands from the repository root using the included measurements.

```sh
.venv/bin/python scripts/experiment.py
.venv/bin/python scripts/data_stats.py
.venv/bin/python scripts/figures.py
```

The experiment writes tables and figures to `results/`. The workload generator and collection driver are `scripts/gen_space.py` and `scripts/collect_all.sh`. The collection driver resumes from completed workloads.
