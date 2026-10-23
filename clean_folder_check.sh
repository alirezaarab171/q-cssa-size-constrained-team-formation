#!/usr/bin/env bash
# End-to-end check from a CLEAN folder: extract a packaged project into a new empty directory, run the whole chain
# with the quick QAOA budget (K = 5, 2 starts, 30 evaluations) and the full test suite.
#   usage: bash clean_folder_check.sh path/to/package.zip [python] [default|separate] [log file]
#     default  : results go to the output folder of the packaged config.yaml
#                (public package: outputs_demo/, computed from the SYNTHETIC demo data)
#     separate : results go to <tmp>/outputs_quick (used for the private package, whose outputs/ already holds
#                the study results; compare_reproduction.py then compares the exact/classical results)
set -euo pipefail
ZIP="$1"
PY="${2:-python3}"
MODE="${3:-default}"
LOG="${4:-$(pwd)/clean_folder_check.log}"
WORK="$(mktemp -d)"
echo "clean folder: $WORK   package: $(basename "$ZIP")   mode: $MODE" | tee "$LOG"
unzip -q "$ZIP" -d "$WORK"
PROJ="$(dirname "$(find "$WORK" -name run_all.py | head -1)")"
cd "$WORK"                                 # deliberately NOT the project folder (paths must not depend on cwd)
OUTARG=()
if [ "$MODE" = "separate" ]; then OUTARG=(--out "$WORK/outputs_quick"); fi
"$PY" "$PROJ/run_all.py" --quick "${OUTARG[@]}" \
      --steps smoke audit networks qubo exact classical qaoa summary recompute circuits validate figures paperfigs report \
      2>&1 | tee -a "$LOG"
# in separate mode the tests read the outputs of THIS run (outputs_quick), not the config output folder
if [ "$MODE" = "separate" ]; then export QUBO_QAOA_OUTPUT_DIR="$WORK/outputs_quick"; fi
"$PY" "$PROJ/run_tests_report.py" 2>&1 | tee -a "$LOG" | tail -5
echo "WORK=$WORK" | tee -a "$LOG"
echo "CLEAN-FOLDER CHECK FINISHED OK" | tee -a "$LOG"
