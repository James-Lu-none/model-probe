#!/usr/bin/env bash
# Full pipeline. Resumable: model_run skips programs with existing checkpoints.
# Usage: bash run_all.sh [run_dir] [--device cuda --dtype bfloat16 --threads 8]
set -euo pipefail
cd "$(dirname "$0")"
RUN=${1:-runs/run02}
if [ "$#" -gt 0 ]; then shift; fi
PY=${PILOT_PYTHON:-.venv/bin/python}
"$PY" src/experiment.py "$RUN" "$@"
exec 9>"$RUN/.pipeline.lock"
flock -n 9 || { echo "Another pipeline is active in $RUN" >&2; exit 1; }
$PY -m pytest -q tests
[ -f "$RUN/oracle_audit.json" ] || $PY src/build_data.py --run "$RUN"
[ -f "$RUN/environment.json" ] || $PY src/env_info.py "$RUN"
[ -f "$RUN/smoke_report.json" ] || $PY src/smoke.py --run "$RUN"
# ---- stage 3: train/dev only ----
$PY src/model_run.py --run "$RUN" --split dev
$PY src/model_run.py --run "$RUN" --split train
$PY src/collect.py --run "$RUN" --split dev
$PY src/collect.py --run "$RUN" --split train
$PY src/behavior_metrics.py "$RUN" dev
[ -f "$RUN/locked_config.yaml" ] || $PY src/probes.py --run "$RUN" --mode dev
# ---- stage 4: test opened only after locked_config.yaml exists ----
test -f "$RUN/locked_config.yaml"
$PY src/model_run.py --run "$RUN" --split test
$PY src/collect.py --run "$RUN" --split test
$PY src/behavior_metrics.py "$RUN" test
$PY src/probes.py --run "$RUN" --mode test
$PY src/report.py "$RUN"
