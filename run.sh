#!/usr/bin/env bash
# Runs the whole pipeline: ./run.sh [--from N] [--config path]
#   --from N    start at stage N (1-7); earlier outputs are reused
# Stage 7 is the evaluation against the hand labels in labels/.
set -euo pipefail
cd "$(dirname "$0")"

FROM=1
CONFIG=config.yaml
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    *) echo "unknown argument: $1"; exit 1 ;;
  esac
done

PY=${PYTHON:-.venv/bin/python}
export PYTHONPATH=src
if [[ -z "${JAVA_HOME:-}" && -d /opt/homebrew/opt/openjdk@17 ]]; then
  export JAVA_HOME=/opt/homebrew/opt/openjdk@17
fi

run() { echo "=== stage $1: $2"; shift 2; "$PY" -m "$@" --config "$CONFIG"; }

[[ $FROM -le 1 ]] && run 1 "crawl metadata"          occ.stage1_metadata
[[ $FROM -le 2 ]] && run 2 "download NYC contents"   occ.stage2_download
[[ $FROM -le 3 ]] && run 3 "profile columns (Spark)" occ.stage3_profile
[[ $FROM -le 4 ]] && run 4 "annotate types (LLM)"    occ.stage4_types
[[ $FROM -le 5 ]] && run 5 "find joinable pairs"     occ.stage5_joins
[[ $FROM -le 6 ]] && run 6 "analyze and plot"        occ.stage6_analyze
[[ $FROM -le 7 ]] && run 7 "evaluate vs labels"      occ.evaluate
echo "done: tables in results/, figures in results/figures/"
