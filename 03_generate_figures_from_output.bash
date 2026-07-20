#!/usr/bin/env bash
# shellcheck disable=SC2016

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ -t 1 ]]; then
    _green=$'\033[32m' _bold=$'\033[1m' _red=$'\033[31m' _reset=$'\033[0m'
else
    _green="" _bold="" _red="" _reset=""
fi

log()   { echo "${_green}:: $*${_reset}"; }
raise() { echo "${_red}:: [ERROR] $*${_reset}" >&2; }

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

if ! command -v latexmk >/dev/null 2>&1; then
    raise "latexmk not found on PATH."
    exit 1
fi

FIGURES_DIR="${SCRIPT_DIR}/figures"
cd "${FIGURES_DIR}"

if [[ "${QUICKTEST:-0}" == "1" ]]; then
    log "QUICKTEST=1 detected: figures will use the QUICKTEST output."
fi

# Collect the default figure targets. This mirrors @default_files in
# .latexmkrc: all fig_*.tex plus architecture_diagram.tex.
log "Collecting figure targets..."
shopt -s nullglob
TARGETS=(fig_*.tex)
TARGETS+=(tab_*.tex)
TARGETS+=(architecture_diagram.tex)
shopt -u nullglob

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    raise "No figure targets (fig_*.tex) found in ${FIGURES_DIR}."
    exit 1
fi

log "Found ${#TARGETS[@]} figure target(s). Building..."

# Column width for aligned status lines.
_width=0
for tex in "${TARGETS[@]}"; do
    (( ${#tex} > _width )) && _width=${#tex}
done

_failed=()
for tex in "${TARGETS[@]}"; do
    pdf="${tex%.tex}.pdf"
    _logfile="$(mktemp)"
    rm -f "${pdf}"
    if latexmk "${tex}" >"${_logfile}" 2>&1; then
        printf '  %-*s -> %s%s%s\n' \
            "${_width}" "${tex}" "${_green}" "${pdf}  [OK]" "${_reset}"
    else
        printf '  %-*s -> %s%s%s\n' \
            "${_width}" "${tex}" "${_red}" "FAILED (log below)" "${_reset}"
        cat "${_logfile}" >&2
        _failed+=("${tex}")
    fi
    rm -f "${_logfile}"
done

if [[ ${#_failed[@]} -ne 0 ]]; then
    raise "${#_failed[@]} figure(s) failed to build: ${_failed[*]}"
    exit 1
fi

log "All ${#TARGETS[@]} figures built successfully."

# -- Generate figures/NOTES.md with provenance metadata -------------------

log "Generating figures/NOTES.md ..."

NOTES="${FIGURES_DIR}/NOTES.md"

# Reuse the project's metadata generator (code/ is on sys.path via .pth file).
# Emit each "# Key: value" line as a Markdown list item "- **Key**: `value`".
METADATA="$(cd "${SCRIPT_DIR}" && python -c '
from tools.metadata import get_metadata
for line in get_metadata().splitlines():
    key, _, value = line.lstrip("# ").partition(": ")
    print(f"- **{key}**: `{value}`")
')"

{
    echo "# Figures"
    echo ""
    echo "The PDF files in this directory (and this file) were generated"
    echo "in the following environment"
    echo ""
    echo "${METADATA}"
    echo ""
    echo "by running:"
    echo ""
    echo '```bash'
    echo "git clone https://github.com/pymor/2026_paper_code"
    echo "cd 2026_paper_code"
    echo "git checkout <SHA_FROM_ABOVE>"
    echo "bash 03_generate_figures_from_output.bash"
    echo '```'
} > "${NOTES}"

log "Done."
