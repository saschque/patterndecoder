#!/usr/bin/env bash
# Prints the module of the walk-forward study for the inputs TICKER and OVERRIDES:
# panels (*-PANEL) run the cross-section study, other tickers the walk-forward
# evaluation; with target_days above 1 in the overrides, the weekly variants.
set -euo pipefail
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
