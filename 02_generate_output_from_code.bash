#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ -t 1 ]]; then
    _green=$'\033[32m' _bold=$'\033[1m' _red=$'\033[31m' _reset=$'\033[0m'
else
    _green="" _bold="" _red="" _reset=""
fi

log()  { echo "${_green}:: $*${_reset}"; }
raise()  { echo "${_red}:: [ERROR] $*${_reset}" >&2;}

PYTHON_PATH="$(command -v python 2>/dev/null || true)"
EXPECTED_SUFFIX=".conda_env/bin/python"

if [[ "$PYTHON_PATH" == "/opt/env/${EXPECTED_SUFFIX}" ]]; then
    log "Running inside container."
elif [[ "$PYTHON_PATH" == "${SCRIPT_DIR}/${EXPECTED_SUFFIX}" ]]; then
    log "Running with local conda env."
else
    raise "Wrong Python active: '${PYTHON_PATH:-none found}'."
    raise "  Run: source 01_activate_env.bash"
    exit 1
fi

log "Setting environment variables for reproducability ..."
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_CBWR=COMPATIBLE
export MPLBACKEND=Agg

log "Running Mass-spring-damper experiments..."
cd "${SCRIPT_DIR}/code/msd_chain"
for exp in run_*.py
do
    log "Running ${exp}"
    python ./"${exp}"
    echo ""
done
cd "${SCRIPT_DIR}"

log "Running Navier-Stokes experiments..."
cd "${SCRIPT_DIR}/code/navier_stokes"
for exp in run_*.py
do
    log "Running ${exp}"
    python ./"${exp}"
    echo ""
done
cd "${SCRIPT_DIR}"

log "All experiments finished."
