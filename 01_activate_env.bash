#!/usr/bin/env bash
# Activate the conda environment for the current shell.
#
# Usage:  source 01_activate_env.bash
#
# This script MUST be sourced, not executed, so that the activated
# environment persists in the caller's shell.

if [[ -t 1 ]]; then
    _green=$'\033[32m' _yellow=$'\033[33m' _red=$'\033[31m'
    _bold=$'\033[1m' _reset=$'\033[0m'
else
    _green="" _yellow="" _red="" _bold="" _reset=""
fi

log()  { echo "${_green}:: $*${_reset}"; }
raise()  { echo "${_red}:: [ERROR] $*${_reset}" >&2;}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    raise "This script must be sourced, not executed."
    raise "  Use:  source ${0}"
    exit 1
fi

log "Activating local conda env ..."

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_MINIFORGE_DIR="${_SCRIPT_DIR}/.miniforge3"
_ENV_DIR="${_SCRIPT_DIR}/.conda_env"

if [[ ! -x "${_MINIFORGE_DIR}/bin/conda" || ! -d "$_ENV_DIR" ]]; then
    raise "Missing conda environment."
    raise "  Run: bash 00_setup.bash"
    return 1
fi

eval "$("${_MINIFORGE_DIR}/bin/conda" shell.bash hook)"
conda activate "${_ENV_DIR}"

unset _SCRIPT_DIR _MINIFORGE_DIR _ENV_DIR _reset _bold _red _yellow
