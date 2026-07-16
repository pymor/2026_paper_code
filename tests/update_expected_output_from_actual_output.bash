#!/usr/bin/env bash

set -euo pipefail

MAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPECTED_RESULTS_DIR="tests/expected_output"
ACTUAL_RESULTS_BASE_DIR="tests"
ACTUAL_RESULTS_DIR="actual_output"

if [[ -t 1 ]]; then
    _green=$'\033[32m' _bold=$'\033[1m' _red=$'\033[31m' _reset=$'\033[0m'
else
    _green="" _bold="" _red="" _reset=""
fi

log()  { echo "${_green}:: $*${_reset}"; }
step() { echo "${_bold}:: $*${_reset}"; }

log "Updating ${EXPECTED_RESULTS_DIR} to match ${ACTUAL_RESULTS_BASE_DIR}/${ACTUAL_RESULTS_DIR} ..."

for f in $(cd "${MAIN_DIR}/${ACTUAL_RESULTS_BASE_DIR}" && \
        find "${ACTUAL_RESULTS_DIR}/" \( -name '*.dat' -o -name '*.tex' -o -name '*limits.txt' \) \
        ! -name '*speedups.dat')
do
    dest="${EXPECTED_RESULTS_DIR}/${f#"${ACTUAL_RESULTS_DIR}/"}"
    mkdir -p "$(dirname "${MAIN_DIR}/${dest}")"
    step "${ACTUAL_RESULTS_BASE_DIR}/$f -> $dest"
    cp "${MAIN_DIR}/${ACTUAL_RESULTS_BASE_DIR}/${f}" "${MAIN_DIR}/${dest}"
done

log "All results copied."
