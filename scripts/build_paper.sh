#!/usr/bin/env bash
# Build the paper: (optionally regenerate figures/tables from results/), then compile with Tectonic.
#   scripts/build_paper.sh            # compile only -> paper/build/main.pdf
#   FIGURES=1 scripts/build_paper.sh  # first run analysis/make_figures.py
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
TECTONIC=${TECTONIC:-tectonic}
if [[ "${FIGURES:-0}" == 1 ]]; then
  "$PY" analysis/make_figures.py
fi
mkdir -p paper/build
cd paper
"$TECTONIC" -X compile main.tex --outdir build --keep-logs
echo "Wrote paper/build/main.pdf"
