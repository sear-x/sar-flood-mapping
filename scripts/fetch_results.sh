#!/usr/bin/env bash
# Pull the small files of every finished run from a Colab session into results/<run>/.
# Weights (model.pt) and masks (preds.npz) go to runs/<run>/ instead, which git ignores.
#
#   bash scripts/fetch_results.sh sar
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash on Windows would otherwise rewrite /content paths

SESSION="${1:?usage: fetch_results.sh <colab-session>}"
RUNS=$(echo '!ls /content/runs' | colab exec -s "$SESSION" --timeout 120 | grep '__seed' || true)
for run in $RUNS; do
  mkdir -p "results/$run" "runs/$run"
  for f in metrics.json config.yaml per_chip.csv history.csv; do
    colab download -s "$SESSION" "/content/runs/$run/$f" "results/$run/$f" >/dev/null 2>&1 || true
  done
  for f in model.pt preds.npz; do
    [ -f "runs/$run/$f" ] || colab download -s "$SESSION" "/content/runs/$run/$f" "runs/$run/$f" >/dev/null 2>&1 || true
  done
  echo "fetched $run"
done
