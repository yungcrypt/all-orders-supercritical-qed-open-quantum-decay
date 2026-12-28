#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${BOLTZMANN_PYTHON:-$HOME/.cache/boltzmann_venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cmd="${1:---test}"
case "$cmd" in
  --test)
    "$PY" -m unittest discover -s "$ROOT/tests" -p "test_*.py" -v
    ;;
  --all)
    "$PY" "$ROOT/experiments/01_all_orders_qed_diving_and_cancellation.py"
    "$PY" "$ROOT/experiments/02_open_quantum_fano_keldysh_vacuum_decay.py"
    "$PY" "$ROOT/experiments/03_multi_facility_exclusion_map.py"
    "$PY" "$ROOT/experiments/04_convergence_and_referee_audits.py"
    "$PY" "$ROOT/scripts/generate_paper11_figures.py"
    "$PY" -m unittest discover -s "$ROOT/tests" -p "test_*.py" -v
    ;;
  --figures)
    "$PY" "$ROOT/scripts/generate_paper11_figures.py"
    ;;
  *)
    "$PY" "$@"
    ;;
esac
