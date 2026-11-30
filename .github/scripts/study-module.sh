#!/usr/bin/env bash
# Prints the module of the walk-forward study for the inputs TICKER and OVERRIDES:
# a study named in the overrides runs its module; otherwise panels (*-PANEL)
# run the cross-section study, other tickers the walk-forward evaluation, and
# with target_days above 1 in the overrides their weekly variants.
set -euo pipefail
# a study named in the overrides, e.g. {"study": "embedding_control"}, runs its own module
study=$(jq -r '.study // empty' <<< "${OVERRIDES:-{\}}")
if [ -n "$study" ]; then
  if ! [[ "$study" =~ ^[a-z_]+$ ]]; then echo "invalid study '$study'" >&2; exit 1; fi
  echo "patterndecoder.$study"
  exit 0
fi
if jq -e '(.target_days // 1) > 1' <<< "${OVERRIDES:-{\}}" > /dev/null; then
  weekly=true
else
  weekly=false
fi
if [[ "$TICKER" == *-PANEL ]]; then
  if $weekly; then echo patterndecoder.weekly_cross_section; else echo patterndecoder.cross_section; fi
elif $weekly; then
  echo patterndecoder.weekly
else
  echo patterndecoder.robustness
fi
